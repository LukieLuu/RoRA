import math

import torch
import torch.nn.functional as F

_SPATIAL_ADJACENCY_CACHE = {}


def _minmax(x: torch.Tensor) -> torch.Tensor:
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min + 1e-7)


def _spatial_adjacency(num_tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    side = int(round(math.sqrt(num_tokens)))
    spatial_adj = torch.zeros((num_tokens, num_tokens), device=device, dtype=dtype)
    if side * side != num_tokens:
        return spatial_adj

    for idx in range(num_tokens):
        row, col = divmod(idx, side)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < side and 0 <= nc < side:
                    spatial_adj[idx, nr * side + nc] = 1
    return spatial_adj


def clear_spatial_adjacency_cache():
    _SPATIAL_ADJACENCY_CACHE.clear()


def _spatial_adjacency_vectorized(num_tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    side = int(round(math.sqrt(num_tokens)))
    spatial_adj = torch.zeros((num_tokens, num_tokens), device=device, dtype=dtype)
    if side * side != num_tokens:
        return spatial_adj

    ids = torch.arange(num_tokens, device=device)
    rows = torch.div(ids, side, rounding_mode="floor")
    cols = ids.remainder(side)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = rows + dr
            nc = cols + dc
            valid = (nr >= 0) & (nr < side) & (nc >= 0) & (nc < side)
            src = ids[valid]
            dst = nr[valid] * side + nc[valid]
            spatial_adj[src, dst.long()] = 1
    return spatial_adj


def _spatial_adjacency_cached(num_tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(num_tokens), str(device), str(dtype))
    cached = _SPATIAL_ADJACENCY_CACHE.get(key)
    if cached is not None:
        return cached
    spatial_adj = _spatial_adjacency_vectorized(num_tokens, device=device, dtype=dtype)
    _SPATIAL_ADJACENCY_CACHE[key] = spatial_adj
    return spatial_adj


def select_semantic_core(
    tokens,
    attention_scores,
    sim_matrix,
    core_count,
    l1_weight,
    div_weight,
):
    l1_norms = torch.norm(tokens, p=1, dim=1)
    similarity_sums = sim_matrix.sum(dim=1)

    norm_l1 = _minmax(l1_norms)
    norm_attn = _minmax(attention_scores)
    norm_div = 1.0 - _minmax(similarity_sums)

    attn_weight = 1.0 - l1_weight - div_weight
    composite_scores = l1_weight * norm_l1 + attn_weight * norm_attn + div_weight * norm_div

    _, top_indices = torch.topk(composite_scores, core_count)
    return top_indices.tolist(), composite_scores


def _core_count(R: int, N: int, core_ratio) -> int:
    ratio = 0.7 if core_ratio is None else float(core_ratio)
    if ratio <= 0.0:
        return 0
    core_count = int(R * ratio)
    if core_count <= 0:
        core_count = 1
    return min(core_count, R, N)


def select_diverse_tokens_with_core(
    tokens,
    R,
    image_attention_score,
    similarity_threshold=0.8,
    core_ratio=0.7,
    spatial_weight=0.5,
    l1_weight=0,
    div_weight=0,
):
    N = tokens.size(0)
    if R >= N:
        return torch.arange(N, device=tokens.device, dtype=torch.long)
    if R <= 0:
        return torch.empty(0, device=tokens.device, dtype=torch.long)

    device = tokens.device
    norm_tokens = F.normalize(tokens.float(), p=2, dim=1)
    sim_matrix = torch.mm(norm_tokens, norm_tokens.t()).to(tokens.dtype)
    spatial_adj = _spatial_adjacency(N, device=device, dtype=sim_matrix.dtype)

    sim_matrix = (1 - spatial_weight) * sim_matrix + spatial_weight * spatial_adj
    adj_matrix = sim_matrix > similarity_threshold
    adj_matrix.fill_diagonal_(False)

    core_count = _core_count(R, N, core_ratio)
    core_list, composite_scores = select_semantic_core(
        tokens, image_attention_score, sim_matrix, core_count, l1_weight, div_weight
    )
    core_tensor = torch.tensor(core_list, device=device, dtype=torch.long)

    selected_indices = torch.zeros(R, dtype=torch.long, device=device)
    selected_mask = torch.zeros(N, dtype=torch.bool, device=device)
    selected_indices[:core_count] = core_tensor
    selected_mask[core_tensor] = True

    candidate_scores = composite_scores.clone()
    min_val = torch.finfo(candidate_scores.dtype).min
    candidate_scores[core_tensor] = min_val
    if len(core_tensor) > 0:
        core_neighbors_mask = torch.any(adj_matrix[core_tensor], dim=0)
        candidate_scores[core_neighbors_mask] = min_val

    current_selection_count = core_count
    while current_selection_count < R:
        node = torch.argmax(candidate_scores)
        if candidate_scores[node] <= min_val + 1:
            break

        selected_indices[current_selection_count] = node
        selected_mask[node] = True
        current_selection_count += 1

        candidate_scores[node] = min_val
        candidate_scores[adj_matrix[node]] = min_val

    if current_selection_count < R:
        remaining_scores = composite_scores.clone()
        remaining_scores[selected_mask] = -float("inf")
        num_needed = R - current_selection_count
        _, top_indices = torch.topk(remaining_scores, num_needed)
        selected_indices[current_selection_count:] = top_indices

    return selected_indices


def select_diverse_tokens_with_core_fast(
    tokens,
    R,
    image_attention_score,
    similarity_threshold=0.8,
    core_ratio=0.7,
    spatial_weight=0.5,
    l1_weight=0,
    div_weight=0,
):
    N = tokens.size(0)
    if R >= N:
        return torch.arange(N, device=tokens.device, dtype=torch.long)
    if R <= 0:
        return torch.empty(0, device=tokens.device, dtype=torch.long)

    device = tokens.device
    norm_tokens = F.normalize(tokens.float(), p=2, dim=1)
    sim_matrix = torch.mm(norm_tokens, norm_tokens.t()).to(tokens.dtype)
    spatial_adj = _spatial_adjacency_cached(N, device=device, dtype=sim_matrix.dtype)

    sim_matrix = (1 - spatial_weight) * sim_matrix + spatial_weight * spatial_adj
    adj_matrix = sim_matrix > similarity_threshold
    adj_matrix.fill_diagonal_(False)

    core_count = _core_count(R, N, core_ratio)
    core_list, composite_scores = select_semantic_core(
        tokens, image_attention_score, sim_matrix, core_count, l1_weight, div_weight
    )
    core_tensor = torch.tensor(core_list, device=device, dtype=torch.long)

    selected_indices = torch.zeros(R, dtype=torch.long, device=device)
    selected_mask = torch.zeros(N, dtype=torch.bool, device=device)
    selected_indices[:core_count] = core_tensor
    selected_mask[core_tensor] = True

    candidate_scores = composite_scores.clone()
    min_val = torch.finfo(candidate_scores.dtype).min
    candidate_scores[core_tensor] = min_val
    if len(core_tensor) > 0:
        core_neighbors_mask = torch.any(adj_matrix[core_tensor], dim=0)
        candidate_scores[core_neighbors_mask] = min_val

    current_selection_count = core_count
    while current_selection_count < R:
        node = torch.argmax(candidate_scores)
        if candidate_scores[node] <= min_val + 1:
            break

        selected_indices[current_selection_count] = node
        selected_mask[node] = True
        current_selection_count += 1

        candidate_scores[node] = min_val
        candidate_scores[adj_matrix[node]] = min_val

    if current_selection_count < R:
        remaining_scores = composite_scores.clone()
        remaining_scores[selected_mask] = -float("inf")
        num_needed = R - current_selection_count
        _, top_indices = torch.topk(remaining_scores, num_needed)
        selected_indices[current_selection_count:] = top_indices

    return selected_indices
