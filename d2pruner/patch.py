import torch
import math
import time
from typing import Type, Dict, Any, Tuple, Callable
import math
from typing import List, Optional, Tuple, Union
import random
import warnings
from einops import rearrange
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from .utils import isinstance_str, init_generator
from .speed_cache import load_d2_prior_score
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
import os
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaModel, Cache, DynamicCache
try:
    from transformers.models.llama.modeling_llama import _prepare_4d_causal_attention_mask, _prepare_4d_causal_attention_mask_for_sdpa
except ImportError:
    from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask, _prepare_4d_causal_attention_mask_for_sdpa
from transformers.models.llama import LlamaConfig
from transformers.modeling_outputs import BaseModelOutputWithPast
save_base_count =0
_RELOBJ_PRIOR_CACHE = {}
try:
    import numpy as np
except Exception:  # pragma: no cover - numpy is an optional speed path dependency
    np = None

_TABLE4_PATCH_PROFILE = {}


def _table4_profile_active(args) -> bool:
    return bool(args.get("table4_profile_enabled", False))


def _table4_profile_key(args) -> str:
    if args.get("use_relative_attn", False):
        return "relative_prefill_ms"
    if args.get("use_graph_attn", False):
        if args.get("use_d3", False):
            return "d3_prefill_ms"
        if args.get("use_d2_fast", False):
            return "d2_fast_prefill_ms"
        return "d2_prefill_ms"
    if args.get("use_dart", False):
        return "dart_prefill_ms"
    return "fastv_prefill_ms"


def _table4_profile_sync(device) -> None:
    if torch.cuda.is_available() and getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize(device)


def _table4_profile_start(args, key: str, device):
    if not _table4_profile_active(args):
        return None
    _table4_profile_sync(device)
    return time.perf_counter()


def _table4_profile_stop(args, key: str, device, start_time) -> None:
    if start_time is None:
        return
    _table4_profile_sync(device)
    _TABLE4_PATCH_PROFILE.setdefault(key, []).append((time.perf_counter() - start_time) * 1000.0)


def get_table4_patch_profile():
    return {key: list(values) for key, values in _TABLE4_PATCH_PROFILE.items()}


def _resolve_prior_path(args, layer_index):
    prior_path = args.get("d2_prior_path")
    if prior_path:
        return prior_path.format(layer=layer_index)
    return f"/path/to/avg_attn/layer_{layer_index}.pt"


def _resolve_current_image_token_length(args, model_obj, seq_length: int) -> int:
    configured = int(args.get("fast_v_image_token_length", 576) or 576)
    lengths = getattr(model_obj, "_d2pruner_last_image_token_lengths", None)
    if lengths:
        try:
            current = int(lengths[0])
            sys_length = int(args.get("fast_v_sys_length", 35) or 35)
            if current > 0 and sys_length + current <= int(seq_length):
                return current
        except Exception:
            pass
    return configured


def _resolve_attention_rank(args, image_token_length: int, ratio: float) -> int:
    keep_k = int(args.get("fast_v_keep_k", 0) or 0)
    if keep_k > 0:
        return max(0, min(int(image_token_length), keep_k))
    return max(0, min(int(image_token_length), int(round(int(image_token_length) * float(ratio)))))


def _save_prune_debug(args, score: torch.Tensor, selected_index: torch.Tensor, sys_length: int) -> None:
    if not args.get("save_pt", False):
        return
    save_path = args.get("save_path", "")
    if not save_path:
        raise ValueError("save_path must be set when save_pt=True")
    os.makedirs(save_path, exist_ok=True)
    save_count = int(args.get("_save_count", 0) or 0)
    torch.save(score.detach().cpu(), os.path.join(save_path, f"attn_{save_count:06d}.pt"))
    torch.save((selected_index - int(sys_length)).detach().cpu(), os.path.join(save_path, f"index_{save_count:06d}.pt"))
    args["_save_count"] = save_count + 1


def _relobj_minmax(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    x = x.float().flatten()
    if x.numel() == 0:
        return x
    return (x - x.min()) / (x.max() - x.min() + eps)


def _relobj_arg_float(args, name: str, default: float) -> float:
    value = args.get(name, None)
    if value is None:
        return float(default)
    return float(value)


def _relobj_d3_pivot_count(args, r: int, n: int) -> int:
    if "d3_pivot_ratio" in args and args.get("d3_pivot_ratio") is not None:
        pivot_ratio = float(args.get("d3_pivot_ratio"))
    else:
        pivot_ratio = _relobj_arg_float(args, "pivot_ratio", 0.7)
    if pivot_ratio <= 0.0:
        return 0
    num_pivots = int(r * pivot_ratio)
    if num_pivots <= 0:
        num_pivots = 1
    return min(num_pivots, r, n)


def _relobj_zscore(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    x = x.float().flatten()
    if x.numel() == 0:
        return x
    return (x - x.mean()) / (x.std(unbiased=False) + eps)


def _relobj_load_prior_vector(args, name: str, n: int, device: torch.device) -> Optional[torch.Tensor]:
    prior_dir = args.get("relobj_prior_dir")
    if not prior_dir:
        return None
    path = os.path.join(prior_dir, "tensors", name)
    key = (path, str(device), int(n))
    cached = _RELOBJ_PRIOR_CACHE.get(key)
    if cached is not None:
        return cached
    if not os.path.exists(path):
        raise FileNotFoundError(f"RelObj prior tensor not found: {path}")
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, dict):
        tensors = [v for v in value.values() if torch.is_tensor(v)]
        if not tensors:
            raise ValueError(f"No tensor found in RelObj prior tensor: {path}")
        value = tensors[0]
    if not torch.is_tensor(value):
        raise TypeError(f"Unsupported RelObj prior object type: {type(value)}")
    value = value.float().flatten()[: int(n)].to(device=device)
    if int(value.numel()) != int(n):
        raise ValueError(f"RelObj prior length mismatch: {path} has {value.numel()}, need {n}")
    _RELOBJ_PRIOR_CACHE[key] = value
    return value


def _relobj_apply_obj_prior(args, image_attention_score: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    lambda_obj = float(args.get("relobj_obj_lambda", 0.0) or 0.0)
    if lambda_obj == 0.0:
        return image_attention_score
    p_obj = _relobj_load_prior_vector(args, "P_obj_ratio_z.pt", n, device=device)
    if p_obj is None:
        return image_attention_score
    return _relobj_zscore(image_attention_score) + lambda_obj * p_obj.float().flatten()


def _relobj_local_contrast(tokens: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    n = int(tokens.shape[0])
    side = int(round(math.sqrt(n)))
    if side * side != n:
        return torch.zeros(n, device=tokens.device, dtype=torch.float32)
    x = F.normalize(tokens.float(), p=2, dim=1, eps=eps).view(side, side, -1)
    out = torch.zeros(side, side, device=tokens.device, dtype=torch.float32)
    cnt = torch.zeros(side, side, device=tokens.device, dtype=torch.float32)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r0 = max(0, -dr)
            r1 = min(side, side - dr)
            c0 = max(0, -dc)
            c1 = min(side, side - dc)
            a = x[r0:r1, c0:c1]
            b = x[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            out[r0:r1, c0:c1] += 1.0 - (a * b).sum(dim=-1)
            cnt[r0:r1, c0:c1] += 1.0
    return (out / cnt.clamp_min(1.0)).flatten()


def _relobj_cluster_mask_from_score(
    score: torch.Tensor,
    anchor_count: int,
    radius: int,
) -> torch.Tensor:
    return _relobj_cluster_mask_from_score_vectorized(score, anchor_count=anchor_count, radius=radius)


def _relobj_cluster_mask_from_score_vectorized(
    score: torch.Tensor,
    anchor_count: int,
    radius: int,
) -> torch.Tensor:
    n = int(score.numel())
    device = score.device
    mask = torch.zeros(n, device=device, dtype=torch.bool)
    if n <= 0:
        return mask

    anchor_count = max(0, min(int(anchor_count), n))
    if anchor_count <= 0:
        return mask

    side = int(round(math.sqrt(n)))
    anchors = torch.topk(score.float().flatten(), k=anchor_count, largest=True, sorted=False).indices
    if side * side != n:
        mask[anchors] = True
        return mask

    radius = max(0, int(radius))
    anchor_grid = torch.zeros((1, 1, side, side), device=device, dtype=torch.float32)
    anchor_grid.flatten()[anchors] = 1.0
    pooled = F.max_pool2d(anchor_grid, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return pooled.flatten().bool()


def _relobj_d3_adjacency(
    features: torch.Tensor,
    similarity_threshold: float,
    spatial_weight: float,
) -> torch.Tensor:
    n = int(features.shape[0])
    device = features.device
    norm_tokens = F.normalize(features.float(), p=2, dim=1)
    sim_matrix = torch.mm(norm_tokens, norm_tokens.t())

    spatial_weight = float(spatial_weight)
    if spatial_weight != 0.0:
        side = int(round(math.sqrt(n)))
        spatial_adj = torch.zeros((n, n), device=device, dtype=sim_matrix.dtype)
        if side * side == n:
            for idx in range(n):
                row, col = divmod(idx, side)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if 0 <= nr < side and 0 <= nc < side:
                            spatial_adj[idx, nr * side + nc] = 1.0
        sim_matrix = (1.0 - spatial_weight) * sim_matrix + spatial_weight * spatial_adj

    adj_matrix = sim_matrix > float(similarity_threshold)
    adj_matrix.fill_diagonal_(False)
    return adj_matrix


def _relobj_d3_adjacency_rows(
    norm_tokens: torch.Tensor,
    rows: torch.Tensor,
    similarity_threshold: float,
    spatial_weight: float,
) -> torch.Tensor:
    n = int(norm_tokens.shape[0])
    device = norm_tokens.device
    rows = rows.long().flatten()
    if int(rows.numel()) == 0:
        return torch.zeros((0, n), device=device, dtype=torch.bool)

    sim_rows = torch.mm(norm_tokens.index_select(0, rows), norm_tokens.t())
    spatial_weight = float(spatial_weight)
    if spatial_weight != 0.0:
        side = int(round(math.sqrt(n)))
        spatial_rows = torch.zeros_like(sim_rows)
        if side * side == n:
            for out_idx, idx in enumerate(rows.tolist()):
                row, col = divmod(int(idx), side)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if 0 <= nr < side and 0 <= nc < side:
                            spatial_rows[out_idx, nr * side + nc] = 1.0
        sim_rows = (1.0 - spatial_weight) * sim_rows + spatial_weight * spatial_rows

    adj_rows = sim_rows > float(similarity_threshold)
    adj_rows[torch.arange(rows.numel(), device=device), rows] = False
    return adj_rows


def _relobj_d3_pack_adjacency_bits(adj_cpu: torch.Tensor) -> Optional[List[int]]:
    if np is None:
        return None
    arr = adj_cpu.numpy().astype(np.uint8, copy=False)
    packed = np.packbits(arr, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def _relobj_d3_select_indices_numpy_graph_mask(
    args,
    features: torch.Tensor,
    graph_score: torch.Tensor,
    r: int,
    eps: float = 1e-7,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    if os.environ.get("D3_DISABLE_FAST_GRAPH_MASK", "") == "1":
        return None
    if np is None or not bool(args.get("d3_use_graph_mask", False)):
        return None
    spatial_weight = float(args.get("spatial_weight", 0.0) or 0.0)
    if spatial_weight != 0.0:
        return None

    n = int(features.shape[0])
    device = features.device
    base_score = _relobj_minmax(graph_score.float().flatten(), eps=eps)

    if r >= n:
        full = torch.arange(n, device=device, dtype=torch.long)
        cluster = torch.ones(n, device=device, dtype=torch.bool)
        return full, cluster, base_score, min(r, n)
    if r <= 0:
        empty = torch.empty(0, device=device, dtype=torch.long)
        cluster = torch.zeros(n, device=device, dtype=torch.bool)
        return empty, cluster, base_score, 0

    num_pivots = _relobj_d3_pivot_count(args, r, n)
    pivot_index = torch.topk(base_score, k=num_pivots, largest=True, sorted=False).indices.long()

    anchor_count = int(args.get("d3_cluster_anchor_count", 24) or 24)
    radius = int(args.get("d3_cluster_radius", 2) or 2)
    cluster_mask = _relobj_cluster_mask_from_score(base_score, anchor_count=anchor_count, radius=radius)

    cluster_weight = float(args.get("d3_cluster_weight", 0.05) or 0.0)
    inside_value = float(args.get("d3_cluster_inside_value", 0.25) or 0.25)
    outside_value = float(args.get("d3_cluster_outside_value", 1.0) or 1.0)
    cluster_term = torch.where(
        cluster_mask,
        torch.full_like(base_score, inside_value),
        torch.full_like(base_score, outside_value),
    )
    tail_score = _relobj_minmax(base_score + cluster_weight * cluster_term, eps=eps)

    selected = torch.empty(r, device=device, dtype=torch.long)
    selected[:num_pivots] = pivot_index

    current = num_pivots
    similarity_threshold = float(args.get("similarity_threshold", 0.8) or 0.8)
    norm_tokens = F.normalize(features.float(), p=2, dim=1)
    adj = torch.mm(norm_tokens, norm_tokens.t()) > similarity_threshold
    adj.fill_diagonal_(False)
    adj_np = adj.cpu().numpy()

    tail_cpu = tail_score.detach().cpu().numpy()
    pivot_cpu = np.asarray(pivot_index.detach().cpu().numpy(), dtype=np.int64)
    masked = np.zeros(n, dtype=np.bool_)
    if int(pivot_cpu.size) > 0:
        masked[pivot_cpu] = True
        masked |= adj_np[pivot_cpu].any(axis=0)

    order = np.lexsort((np.arange(n, dtype=np.int64), -tail_cpu))
    added: List[int] = []
    for node in order.tolist():
        if current >= r:
            break
        if masked[node]:
            continue
        added.append(int(node))
        masked[node] = True
        masked |= adj_np[node]
        current += 1

    if added:
        selected[num_pivots:current] = torch.tensor(added, device=device, dtype=torch.long)

    if current < r:
        selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
        selected_mask[selected[:current]] = True
        remaining = tail_score.clone()
        remaining[selected_mask] = -float("inf")
        need = r - current
        selected[current:] = torch.topk(remaining, k=need, largest=True, sorted=False).indices.long()

    return selected, cluster_mask, tail_score, num_pivots


def _relobj_d3_select_indices_fast_graph_mask(
    args,
    features: torch.Tensor,
    graph_score: torch.Tensor,
    r: int,
    eps: float = 1e-7,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    numpy_result = _relobj_d3_select_indices_numpy_graph_mask(args, features, graph_score, r, eps=eps)
    if numpy_result is not None:
        return numpy_result

    if os.environ.get("D3_DISABLE_FAST_GRAPH_MASK", "") == "1":
        return None
    if np is None or not bool(args.get("d3_use_graph_mask", False)):
        return None
    spatial_weight = float(args.get("spatial_weight", 0.0) or 0.0)
    if spatial_weight != 0.0:
        return None

    n = int(features.shape[0])
    device = features.device
    base_score = _relobj_minmax(graph_score.float().flatten(), eps=eps)

    if r >= n:
        full = torch.arange(n, device=device, dtype=torch.long)
        cluster = torch.ones(n, device=device, dtype=torch.bool)
        return full, cluster, base_score, min(r, n)
    if r <= 0:
        empty = torch.empty(0, device=device, dtype=torch.long)
        cluster = torch.zeros(n, device=device, dtype=torch.bool)
        return empty, cluster, base_score, 0

    num_pivots = _relobj_d3_pivot_count(args, r, n)
    pivot_index = torch.topk(base_score, k=num_pivots, largest=True, sorted=False).indices.long()

    anchor_count = int(args.get("d3_cluster_anchor_count", 24) or 24)
    radius = int(args.get("d3_cluster_radius", 2) or 2)
    cluster_mask = _relobj_cluster_mask_from_score(base_score, anchor_count=anchor_count, radius=radius)

    cluster_weight = float(args.get("d3_cluster_weight", 0.05) or 0.0)
    inside_value = float(args.get("d3_cluster_inside_value", 0.25) or 0.25)
    outside_value = float(args.get("d3_cluster_outside_value", 1.0) or 1.0)
    cluster_term = torch.where(
        cluster_mask,
        torch.full_like(base_score, inside_value),
        torch.full_like(base_score, outside_value),
    )
    tail_score = _relobj_minmax(base_score + cluster_weight * cluster_term, eps=eps)

    selected = torch.empty(r, device=device, dtype=torch.long)
    selected[:num_pivots] = pivot_index
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    selected_mask[pivot_index] = True

    current = num_pivots
    similarity_threshold = float(args.get("similarity_threshold", 0.8) or 0.8)
    norm_tokens = F.normalize(features.float(), p=2, dim=1)
    adj = torch.mm(norm_tokens, norm_tokens.t()) > similarity_threshold
    adj.fill_diagonal_(False)
    adj_bits = _relobj_d3_pack_adjacency_bits(adj.cpu())
    if adj_bits is None:
        return None

    tail_cpu = tail_score.detach().cpu().numpy()
    pivot_cpu = [int(x) for x in pivot_index.detach().cpu().tolist()]
    masked_bits = 0
    for idx in pivot_cpu:
        masked_bits |= (1 << idx) | adj_bits[idx]

    added: List[int] = []
    order = sorted(range(n), key=lambda idx: (-float(tail_cpu[idx]), idx))
    for node in order:
        if current >= r:
            break
        bit = 1 << node
        if masked_bits & bit:
            continue
        added.append(node)
        masked_bits |= bit | adj_bits[node]
        current += 1

    if added:
        added_t = torch.tensor(added, device=device, dtype=torch.long)
        selected[num_pivots:current] = added_t
        selected_mask[added_t] = True

    if current < r:
        remaining = tail_score.clone()
        remaining[selected_mask] = -float("inf")
        need = r - current
        selected[current:] = torch.topk(remaining, k=need, largest=True, sorted=False).indices.long()

    return selected, cluster_mask, tail_score, num_pivots


def _relobj_d3_select_indices(
    args,
    features: torch.Tensor,
    graph_score: torch.Tensor,
    r: int,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    fast_result = _relobj_d3_select_indices_fast_graph_mask(args, features, graph_score, r, eps=eps)
    if fast_result is not None:
        return fast_result

    n = int(features.shape[0])
    device = features.device
    base_score = _relobj_minmax(graph_score.float().flatten(), eps=eps)

    if r >= n:
        full = torch.arange(n, device=device, dtype=torch.long)
        cluster = torch.ones(n, device=device, dtype=torch.bool)
        return full, cluster, base_score, min(r, n)
    if r <= 0:
        empty = torch.empty(0, device=device, dtype=torch.long)
        cluster = torch.zeros(n, device=device, dtype=torch.bool)
        return empty, cluster, base_score, 0

    num_pivots = _relobj_d3_pivot_count(args, r, n)
    pivot_index = torch.topk(base_score, k=num_pivots, largest=True, sorted=False).indices.long()

    anchor_count = int(args.get("d3_cluster_anchor_count", 24) or 24)
    radius = int(args.get("d3_cluster_radius", 2) or 2)
    cluster_mask = _relobj_cluster_mask_from_score(base_score, anchor_count=anchor_count, radius=radius)

    cluster_weight = float(args.get("d3_cluster_weight", 0.05) or 0.0)
    inside_value = float(args.get("d3_cluster_inside_value", 0.25) or 0.25)
    outside_value = float(args.get("d3_cluster_outside_value", 1.0) or 1.0)
    cluster_term = torch.where(
        cluster_mask,
        torch.full_like(base_score, inside_value),
        torch.full_like(base_score, outside_value),
    )
    tail_score = _relobj_minmax(base_score + cluster_weight * cluster_term, eps=eps)

    selected = torch.empty(r, device=device, dtype=torch.long)
    selected[:num_pivots] = pivot_index
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    selected_mask[pivot_index] = True

    current = num_pivots
    candidate_scores = tail_score.clone()
    min_val = torch.finfo(candidate_scores.dtype).min
    candidate_scores[pivot_index] = min_val

    if bool(args.get("d3_use_graph_mask", False)):
        similarity_threshold = float(args.get("similarity_threshold", 0.8) or 0.8)
        spatial_weight = float(args.get("spatial_weight", 0.0) or 0.0)
        norm_tokens = F.normalize(features.float(), p=2, dim=1)
        if int(pivot_index.numel()) > 0:
            adj_rows = _relobj_d3_adjacency_rows(
                norm_tokens,
                pivot_index,
                similarity_threshold=similarity_threshold,
                spatial_weight=spatial_weight,
            )
            candidate_scores[torch.any(adj_rows, dim=0)] = min_val
        while current < r:
            node = torch.argmax(candidate_scores)
            if candidate_scores[node] <= min_val + 1:
                break
            selected[current] = node
            selected_mask[node] = True
            current += 1
            candidate_scores[node] = min_val
            adj_rows = _relobj_d3_adjacency_rows(
                norm_tokens,
                node.reshape(1),
                similarity_threshold=similarity_threshold,
                spatial_weight=spatial_weight,
            )
            candidate_scores[adj_rows[0]] = min_val

    if current < r:
        remaining = tail_score.clone()
        remaining[selected_mask] = -float("inf")
        need = r - current
        selected[current:] = torch.topk(remaining, k=need, largest=True, sorted=False).indices.long()

    return selected, cluster_mask, tail_score, num_pivots


def _d3_should_request_layer_attention(args, layer_idx: int, seq_length: int) -> bool:
    if not bool(args.get("use_d3", False)):
        return True
    if int(seq_length) <= 1:
        return False
    prune_layer = int(args.get("fast_v_agg_layer", 0) or 0)
    return prune_layer > 0 and int(layer_idx) == prune_layer - 1


def _relobj_decoder_tag_select(
    args,
    features: torch.Tensor,
    raw_attention_score: torch.Tensor,
    core_indices: torch.Tensor,
    tag_count: int,
    cluster_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    n = int(features.shape[0])
    tag_count = max(0, min(int(tag_count), n - int(core_indices.numel())))
    if tag_count <= 0:
        return torch.empty(0, device=features.device, dtype=torch.long)
    profile = str(args.get("relobj_tag_profile", "v1") or "v1").lower()
    if profile == "ocrstrong":
        obj_attn, obj_norm, obj_local = 0.65, 0.23, 0.12
        glob_attn, glob_norm = 0.78, 0.22
        score_global, score_object, score_local = 0.75, 0.25, 0.05
    else:
        obj_attn, obj_norm, obj_local = 0.60, 0.25, 0.15
        glob_attn, glob_norm = 0.75, 0.25
        score_global, score_object, score_local = 0.70, 0.30, 0.10
    attn = _relobj_minmax(raw_attention_score.float().clamp_min(0.0), eps=eps)
    norm = _relobj_minmax(torch.norm(features.float(), p=2, dim=1), eps=eps)
    local = _relobj_minmax(_relobj_local_contrast(features.float(), eps=eps), eps=eps)
    obj = _relobj_minmax(obj_attn * attn + obj_norm * norm + obj_local * local, eps=eps)
    glob = _relobj_minmax(glob_attn * attn + glob_norm * norm, eps=eps)
    tag_score = _relobj_minmax(score_global * glob + score_object * obj + score_local * local, eps=eps)
    tag_cluster_gate = float(args.get("relobj_tag_cluster_gate", 0.0) or 0.0)
    if tag_cluster_gate != 0.0 and cluster_mask is not None:
        tag_score = _relobj_minmax(
            tag_score + tag_cluster_gate * cluster_mask.to(device=features.device, dtype=torch.float32).flatten()[:n],
            eps=eps,
        )
    mask = torch.ones(n, device=features.device, dtype=torch.bool)
    if int(core_indices.numel()) > 0:
        mask[core_indices.long().clamp(0, n - 1)] = False
    return torch.topk(tag_score.masked_fill(~mask, -float("inf")), k=tag_count, largest=True, sorted=False).indices.long()


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
    
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    if position_ids is not None and cos.dim() == 2:
        cos = cos[position_ids]
        sin = sin[position_ids]
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
    
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
    
def make_layer_fn(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    class MyLlamaDecoderLayer(block_class):
        _parent = block_class
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            **kwargs,
        ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
            args=self._D2Pruner_info["args"]
            if "padding_mask" in kwargs:
                warnings.warn(
                    "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
                )
            # print('output_attentions',output_attentions)
            residual = hidden_states
    
            hidden_states = self.input_layernorm(hidden_states)
            x_states = hidden_states
            # Self Attention
            if args["wopos_attnweights"]:
                hidden_states, self_attn_weights, present_key_value,wopos_attn_weights = self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs,
                )
            else:
                attn_outputs = self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs,
                )
                if bool(args.get("use_d3", False)) and len(attn_outputs) == 3:
                    hidden_states, self_attn_weights, present_key_value = attn_outputs
                    query_states = key_states = value_states = None
                else:
                    hidden_states, self_attn_weights, present_key_value, query_states, key_states, value_states = attn_outputs
            hidden_states = residual + hidden_states
    
            # Fully Connected
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
    
            outputs = (hidden_states,)
    
            if output_attentions:
                outputs += (self_attn_weights,)
    
            if use_cache:
                outputs += (present_key_value,)
            if args["wopos_attnweights"]:
                return outputs,wopos_attn_weights 
            if bool(args.get("use_d3", False)):
                return outputs
            outputs += (x_states, query_states, key_states, value_states)
            return outputs
    return MyLlamaDecoderLayer
    
def make_attn_fn(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    class MyLlamaAttention(block_class):
        _parent = block_class
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
            args=self._D2Pruner_info["args"]
            if "padding_mask" in kwargs:
                warnings.warn(
                    "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
                )
            position_embeddings = kwargs.get("position_embeddings")
            cache_position = kwargs.get("cache_position")
    
            bsz, q_len, _ = hidden_states.size()
            num_heads = int(getattr(self, "num_heads", getattr(self.config, "num_attention_heads")))
            num_key_value_heads = int(
                getattr(self, "num_key_value_heads", getattr(self.config, "num_key_value_heads", num_heads))
            )
            num_key_value_groups = int(getattr(self, "num_key_value_groups", num_heads // num_key_value_heads))
            head_dim = int(getattr(self, "head_dim", getattr(self.config, "head_dim", self.config.hidden_size // num_heads)))
            hidden_size = int(getattr(self, "hidden_size", getattr(self.config, "hidden_size", num_heads * head_dim)))
            attention_dropout = float(getattr(self, "attention_dropout", getattr(self.config, "attention_dropout", 0.0)))
            pretraining_tp = int(getattr(self.config, "pretraining_tp", 1) or 1)
    
            if pretraining_tp > 1:
                key_value_slicing = (num_key_value_heads * head_dim) // pretraining_tp
                query_slices = self.q_proj.weight.split(
                    (num_heads * head_dim) // pretraining_tp, dim=0
                )
                key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
                value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)
    
                query_states = [F.linear(hidden_states, query_slices[i]) for i in range(pretraining_tp)]
                query_states = torch.cat(query_states, dim=-1)
    
                key_states = [F.linear(hidden_states, key_slices[i]) for i in range(pretraining_tp)]
                key_states = torch.cat(key_states, dim=-1)
    
                value_states = [F.linear(hidden_states, value_slices[i]) for i in range(pretraining_tp)]
                value_states = torch.cat(value_states, dim=-1)
    
            else:
                query_states = self.q_proj(hidden_states)
                key_states = self.k_proj(hidden_states)
                value_states = self.v_proj(hidden_states)
    
            query_states = query_states.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, num_key_value_heads, head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, num_key_value_heads, head_dim).transpose(1, 2)
    
            kv_seq_len = key_states.shape[-2]
            if past_key_value is not None:
                if self.layer_idx is None:
                    raise ValueError(
                        f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                        "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                        "with a layer index."
                    )
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
            
            if position_embeddings is not None:
                cos, sin = position_embeddings
            else:
                cos, sin = self.rotary_emb(value_states, seq_len=position_ids.max().item() + 1)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    
            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
    
            key_states = repeat_kv(key_states, num_key_value_groups)
            value_states = repeat_kv(value_states, num_key_value_groups)
            d3_can_use_sdpa = bool(args.get("use_d3", False)) and not output_attentions and (
                q_len <= 1 or int(self.layer_idx) >= int(args.get("fast_v_agg_layer", 0) or 0)
            )
            if d3_can_use_sdpa:
                attn_weights = None
                sdpa_attention_mask = attention_mask.contiguous() if attention_mask is not None else None
                if sdpa_attention_mask is not None:
                    expected_mask_shape = (bsz, num_heads, q_len, key_states.shape[-2])
                    if tuple(sdpa_attention_mask.shape) != expected_mask_shape:
                        sdpa_attention_mask = sdpa_attention_mask.expand(*expected_mask_shape).contiguous()
                attn_output = F.scaled_dot_product_attention(
                    query_states.contiguous(),
                    key_states.contiguous(),
                    value_states.contiguous(),
                    attn_mask=sdpa_attention_mask,
                    dropout_p=attention_dropout if self.training else 0.0,
                    is_causal=False,
                )
            else:
                attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
        
                if attn_weights.size() != (bsz, num_heads, q_len, kv_seq_len):
                    raise ValueError(
                        f"Attention weights should be of size {(bsz, num_heads, q_len, kv_seq_len)}, but is"
                        f" {attn_weights.size()}"
                    )
        
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
        
                # upcast attention to fp32
                attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
                attn_weights = nn.functional.dropout(attn_weights, p=attention_dropout, training=self.training)
                attn_output = torch.matmul(attn_weights, value_states)
    
            if attn_output.size() != (bsz, num_heads, q_len, head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, num_heads, q_len, head_dim)}, but is"
                    f" {attn_output.size()}"
                )
    
            attn_output = attn_output.transpose(1, 2).contiguous()
    
            attn_output = attn_output.reshape(bsz, q_len, hidden_size)
    
            if pretraining_tp > 1:
                attn_output = attn_output.split(hidden_size // pretraining_tp, dim=2)
                o_proj_slices = self.o_proj.weight.split(hidden_size // pretraining_tp, dim=1)
                attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(pretraining_tp)])
            else:
                attn_output = self.o_proj(attn_output)
    
            if not output_attentions:
                attn_weights = None
            elif bool(args.get("use_d3", False)):
                attn_weights = attn_weights[:, :, -1:, :]
            if args["wopos_attnweights"]:
                return attn_output, attn_weights, past_key_value, wopos_attn_weights
            if bool(args.get("use_d3", False)):
                return attn_output, attn_weights, past_key_value
            else:
                return attn_output, attn_weights, past_key_value, query_states, key_states, value_states 
    return MyLlamaAttention
        
def make_D2Pruner_fn(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    """
    Make a patched class on the fly so we don't have to import any specific modules.
    This patch applies ToMe to the forward function of the block.
    """

    class D2PrunerLlamaModel(block_class):
        _parent = block_class
        def __init__(self, config: LlamaConfig):
            self.last_attention = None
            super().__init__(config)
          
        def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs,
        ) -> Union[Tuple, BaseModelOutputWithPast]:
            
            args=self._D2Pruner_info["args"]
            use_d3 = bool(args.get("use_d3", False))
            if use_d3:
                output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
                output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
            else:
                output_attentions=True
                output_hidden_states=True
            use_cache = use_cache if use_cache is not None else self.config.use_cache
    
            return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    
            # retrieve input_ids and inputs_embeds
            if input_ids is not None and inputs_embeds is not None:
                raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
            elif input_ids is not None:
                batch_size, seq_length = input_ids.shape[:2]
            elif inputs_embeds is not None:
                batch_size, seq_length = inputs_embeds.shape[:2]
            else:
                raise ValueError("You have to specify either input_ids or inputs_embeds")
            # print('@@@batch_size, seq_length',batch_size, seq_length)
            if self.gradient_checkpointing and self.training:
                if use_cache:
                    print(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                    )
                    use_cache = False
    
            past_key_values_length = 0
            if use_cache:
                use_legacy_cache = not isinstance(past_key_values, Cache)
                if use_legacy_cache:
                    past_key_values = DynamicCache.from_legacy_cache(past_key_values)
                past_key_values_length = past_key_values.get_usable_length(seq_length)
    
    
            if position_ids is None:
                device = input_ids.device if input_ids is not None else inputs_embeds.device
                position_ids = torch.arange(
                    past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
                )
                position_ids = position_ids.unsqueeze(0)
    
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
    
            attn_impl = getattr(self.config, "_attn_implementation", None)
            use_flash_attention_2 = bool(getattr(self, "_use_flash_attention_2", False)) or attn_impl == "flash_attention_2"
            use_sdpa = bool(getattr(self, "_use_sdpa", False)) or attn_impl == "sdpa"
            if use_flash_attention_2:
                # 2d mask is passed through the layers
                attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            elif use_sdpa and not output_attentions:
                # output_attentions=True can not be supported when using SDPA, and we fall back on
                # the manual implementation that requires a 4D causal mask in all cases.
                attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                    attention_mask,
                    (batch_size, seq_length),
                    inputs_embeds,
                    past_key_values_length,
                )
            else:
                # 4d mask is passed through the layers
                attention_mask = _prepare_4d_causal_attention_mask(
                    attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
                )
    
            # embed positions
            hidden_states = inputs_embeds
            cache_position_embeddings = bool(args.get("use_d3", False))
            position_embeddings = (
                self.rotary_emb(hidden_states, position_ids)
                if cache_position_embeddings and hasattr(self, "rotary_emb")
                else None
            )
    
            # decoder layers
            all_hidden_states = () if output_hidden_states else None
            all_self_attns = () if output_attentions else None
            next_decoder_cache = None
            for decoder_layer in self.layers:
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                layer_output_attentions = bool(output_attentions) or _d3_should_request_layer_attention(
                    args,
                    decoder_layer.self_attn.layer_idx,
                    seq_length,
                )
                # print('self.gradient_checkpointing,self.training',self.gradient_checkpointing,self.training)
                if self.gradient_checkpointing and self.training:
                    layer_outputs = self._gradient_checkpointing_func(
                            decoder_layer.__call__,
                            hidden_states,
                            attention_mask,
                            position_ids,
                            past_key_values,
                            layer_output_attentions,
                            use_cache,
                        )                       
                else:
                    K = args["fast_v_agg_layer"]
                    ratio = args["fast_v_attention_ratio"]
                    SYS_LENGTH = args["fast_v_sys_length"]
                    IMAGE_TOKEN_LENGTH = _resolve_current_image_token_length(args, self, seq_length)
                    ATTENTION_RANK = _resolve_attention_rank(args, IMAGE_TOKEN_LENGTH, ratio)
                    MAX_NUM_TRUNCTION = ATTENTION_RANK
                    window_size = args.get("window_size", 0)
                    if decoder_layer.self_attn.layer_idx == K and seq_length > 1:
                        device = hidden_states.device
                        table4_profile_key = _table4_profile_key(args)
                        table4_profile_start = _table4_profile_start(args, table4_profile_key, device)
                        #################### OURS(DI) ####################
                        if args['use_relative_attn']:
                            pt_norm_path = _resolve_prior_path(args, K - 1)
                            tensor_norm = torch.load(pt_norm_path, map_location="cpu").to(device)
                            image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]
                            tensor_norm_score=tensor_norm.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]

                            image_attention_score=image_attention_score/(tensor_norm_score+1e-7)
                            top_attention_rank_index = image_attention_score.topk(ATTENTION_RANK).indices + SYS_LENGTH
                        #################### OURS(DI+SD) ####################
                        elif args['use_graph_attn']:
                            pt_norm_path = _resolve_prior_path(args, K - 1)
                            raw_image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]
                            image_attention_score = raw_image_attention_score
                            use_d3 = bool(args.get("use_d3", False))
                            use_d2_fast = bool(args.get("use_d2_fast", False))
                            if use_d3 or use_d2_fast:
                                tensor_norm_score = load_d2_prior_score(pt_norm_path, SYS_LENGTH, IMAGE_TOKEN_LENGTH, device)
                            else:
                                tensor_norm = torch.load(pt_norm_path, map_location="cpu").to(device)
                                tensor_norm_score=tensor_norm.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]

                            image_attention_score=image_attention_score/(tensor_norm_score+1e-7) 
                            features= hidden_states[0,SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH,:]
                            R = ATTENTION_RANK
                            graph_score = _relobj_apply_obj_prior(args, image_attention_score, IMAGE_TOKEN_LENGTH, device)
                            relobj_tag_count = max(0, min(int(args.get("relobj_tag_count", 0) or 0), R))
                            relobj_tag_mode = str(args.get("relobj_tag_mode", "reserve") or "reserve").lower()
                            cluster_mask = None
                            if not use_d3:
                                if use_d2_fast:
                                    from .graph import select_diverse_tokens_with_pivots_fast as select_diverse_tokens_with_pivots
                                else:
                                    from .graph import select_diverse_tokens_with_pivots
                            if relobj_tag_count > 0:
                                if relobj_tag_mode == "tailreplace":
                                    d3_tail_score = None
                                    if use_d3:
                                        base_index, cluster_mask, d3_tail_score, d3_num_pivots = _relobj_d3_select_indices(
                                            args,
                                            features,
                                            graph_score,
                                            R,
                                        )
                                        relobj_tag_count = min(relobj_tag_count, max(0, R - d3_num_pivots))
                                    else:
                                        d3_num_pivots = 0
                                        base_index = select_diverse_tokens_with_pivots(
                                            features,
                                            R,
                                            graph_score,
                                            similarity_threshold=args['similarity_threshold'],
                                            pivot_ratio=args['pivot_ratio'],
                                            spatial_weight=args["spatial_weight"],
                                            l1_weight=0,
                                            div_weight=0,
                                        ).long()
                                    keep_core = max(0, R - relobj_tag_count)
                                    if keep_core > 0:
                                        base_pos = base_index.clamp(0, IMAGE_TOKEN_LENGTH - 1)
                                        base_scores = graph_score[base_pos].clone()
                                        if use_d3 and d3_tail_score is not None:
                                            tail_keep_score = str(args.get("relobj_tail_keep_score", "graph") or "graph").lower()
                                            if tail_keep_score == "d3":
                                                base_scores = d3_tail_score[base_pos].clone()
                                            elif tail_keep_score == "mix":
                                                mix = float(args.get("relobj_tail_keep_mix", 0.5) or 0.5)
                                                mix = max(0.0, min(1.0, mix))
                                                graph_keep = _relobj_minmax(graph_score.float().flatten(), eps=1e-7)[base_pos]
                                                d3_keep = d3_tail_score[base_pos]
                                                base_scores = _relobj_minmax((1.0 - mix) * graph_keep + mix * d3_keep, eps=1e-7)
                                        if use_d3 and d3_num_pivots > 0:
                                            base_scores[:d3_num_pivots] = float("inf")
                                        keep_pos = torch.topk(base_scores, k=keep_core, largest=True, sorted=False).indices
                                        core_index = base_index[keep_pos]
                                    else:
                                        core_index = torch.empty(0, device=features.device, dtype=torch.long)
                                else:
                                    core_R = max(0, R - relobj_tag_count)
                                    if use_d3:
                                        core_index, cluster_mask, _, _ = _relobj_d3_select_indices(
                                            args,
                                            features,
                                            graph_score,
                                            core_R,
                                        )
                                    else:
                                        core_index = select_diverse_tokens_with_pivots(
                                            features,
                                            core_R,
                                            graph_score,
                                            similarity_threshold=args['similarity_threshold'],
                                            pivot_ratio=args['pivot_ratio'],
                                            spatial_weight=args["spatial_weight"],
                                            l1_weight=0,
                                            div_weight=0,
                                        )
                                tag_index = _relobj_decoder_tag_select(
                                    args,
                                    features,
                                    raw_image_attention_score,
                                    core_index,
                                    relobj_tag_count,
                                    cluster_mask=cluster_mask,
                                )
                                top_attention_rank_index = torch.cat([core_index.long(), tag_index.long()], dim=0) + SYS_LENGTH
                            else:
                                if use_d3:
                                    base_index, cluster_mask, _, _ = _relobj_d3_select_indices(
                                        args,
                                        features,
                                        graph_score,
                                        R,
                                    )
                                    top_attention_rank_index = base_index.long() + SYS_LENGTH
                                else:
                                    top_attention_rank_index = select_diverse_tokens_with_pivots(features, R,graph_score, similarity_threshold=args['similarity_threshold'], pivot_ratio=args['pivot_ratio'],spatial_weight=args["spatial_weight"],l1_weight=0,div_weight=0)+ SYS_LENGTH
                            _save_prune_debug(args, graph_score, top_attention_rank_index, SYS_LENGTH)
                        ############# DART
                        elif args['use_dart']:
                            last_layer_state = layer_outputs[0]
                            last_layer_state = self.norm(last_layer_state)
                            any_states = layer_outputs[-2]  # key_states
                            pivot_image_token = 4
                            pivot_text_token = 4
                            device = last_layer_state.device
                            
                            TOKEN_TOPK = math.ceil((MAX_NUM_TRUNCTION if MAX_NUM_TRUNCTION is not None else ATTENTION_RANK ) // (pivot_image_token + pivot_text_token))                                
                            any_states = any_states.permute(0, 2, 1, 3).reshape(any_states.shape[0], any_states.shape[2], -1)
                            k_states_image_token = any_states[0][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH, :] # [576,4096]
                            k_states_query_token = any_states[0][SYS_LENGTH+IMAGE_TOKEN_LENGTH:, :]
                            k_states_image_token_L1_norm = torch.norm(k_states_image_token, p=1, dim=-1)
                            k_states_query_token_L1_norm = torch.norm(k_states_query_token, p=1, dim=-1)  
                            image_indices = (k_states_image_token_L1_norm.topk(pivot_image_token).indices + SYS_LENGTH).tolist() 
                            query_indices = (k_states_query_token_L1_norm.topk(pivot_text_token).indices + SYS_LENGTH + IMAGE_TOKEN_LENGTH).tolist()
                            indices_set = set(image_indices + query_indices) #Pivot token indices
                    
                            valid_indices = set(range(SYS_LENGTH, SYS_LENGTH + IMAGE_TOKEN_LENGTH)) - set(image_indices) # 非pivot的image token
                            valid_indices_list = list(valid_indices) 

                            for item in list(indices_set): # 遍历每个pivot TOKEN，找到最不相似的TOKEN_TOPK 个iamge token
                                valid_vectors = last_layer_state[0][valid_indices_list, :] #（vaild_image_num,c）
                                
                                cos_sim = -torch.nn.functional.cosine_similarity(last_layer_state[0][item, :], valid_vectors, dim=-1)
                                top_k_indices = cos_sim.topk(TOKEN_TOPK).indices # Consine Sim 的值最小 image token
                    
                                top_k_real_indices = [valid_indices_list[i] for i in top_k_indices]
                                indices_set.update(top_k_real_indices) # 将选中的差异最大的image token 加入到indices_set 中
                                valid_indices.difference_update(top_k_real_indices) # 移除选中的image token 
                                valid_indices_list = list(valid_indices)  
                    
                            indices_set.difference_update(query_indices) #移除text pivot token
                    
                            top_attention_rank_index = torch.tensor(list(indices_set), device=device)
                            top_attention_rank_index=top_attention_rank_index[:ATTENTION_RANK]
                            if args.get('save_pt', False):
                                image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]
                                _save_prune_debug(args, image_attention_score, top_attention_rank_index, SYS_LENGTH)
                        ############# FASTV
                        else: 
                            image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH] 
                            
                            top_attention_rank_index = image_attention_score.topk(ATTENTION_RANK).indices + SYS_LENGTH

                        _table4_profile_stop(args, table4_profile_key, device, table4_profile_start)
                        keep_indexs = torch.cat((torch.arange(SYS_LENGTH,device=device), top_attention_rank_index, torch.arange(SYS_LENGTH+IMAGE_TOKEN_LENGTH,seq_length,device=device)))
                        

                        keep_indexs = keep_indexs.sort().values
                        hidden_states = hidden_states[:,keep_indexs,:]

                        if attention_mask is not None:
                            attention_mask = attention_mask[:,:,:hidden_states.shape[1],:hidden_states.shape[1]]
                            if use_d3 and attention_mask.shape[1] == 1:
                                post_prune_heads = int(getattr(decoder_layer.self_attn, "num_heads", attention_mask.shape[1]))
                                attention_mask = attention_mask.expand(
                                    batch_size,
                                    post_prune_heads,
                                    hidden_states.shape[1],
                                    hidden_states.shape[1],
                                ).contiguous()

                        position_ids = keep_indexs.unsqueeze(0)
                        if cache_position is not None and int(cache_position.numel()) == int(seq_length):
                            cache_position = cache_position.index_select(0, keep_indexs)
                        if cache_position_embeddings:
                            position_embeddings = self.rotary_emb(hidden_states, position_ids) if hasattr(self, "rotary_emb") else None

                    if seq_length ==1 and attention_mask is not None:
                        attention_mask = attention_mask[:,:,:hidden_states.shape[1],:hidden_states.shape[1]]    

                    if not cache_position_embeddings:
                        position_embeddings = self.rotary_emb(hidden_states, position_ids) if hasattr(self, "rotary_emb") else None
                    layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_values,
                            output_attentions=layer_output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                        ) 
                    if layer_output_attentions:
                        self.last_attention = layer_outputs[1]
                       
                hidden_states = layer_outputs[0]
    

                    
                if use_cache:
                    next_decoder_cache = layer_outputs[2 if layer_output_attentions else 1]
    
                if output_attentions:
                    all_self_attns += (layer_outputs[1],)
    
            hidden_states = self.norm(hidden_states)
            
            # add hidden states from the last decoder layer
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            
            next_cache = None
            if use_cache:
                next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache
            if not return_dict:
                return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=next_cache,
                hidden_states=all_hidden_states,
                attentions=all_self_attns,
            )        
            
    return D2PrunerLlamaModel


def apply_patch(
        model: torch.nn.Module,
        use_fast_v:bool=True,
        use_dart:bool=False,
        use_graph_attn:bool=False,
        use_relative_attn:bool=False,
        fast_v_attention_ratio:float=0.5,
        fast_v_agg_layer:int =2,
        fast_v_sys_length:int= 35,
        fast_v_image_token_length:int =576,
        fast_v_keep_k:int=0,
        similarity_threshold:float=0.8,
        pivot_ratio:float=0.7,
        spatial_weight:float=0.5,
        d2_prior_path:str=None,
        use_d2_fast:bool=False,
        relobj_prior_dir:str=None,
        relobj_obj_lambda:float=0.0,
        relobj_tag_count:int=0,
        relobj_tag_profile:str="v1",
        relobj_tag_mode:str="reserve",
        relobj_tag_cluster_gate:float=0.0,
        relobj_tail_keep_score:str="graph",
        relobj_tail_keep_mix:float=0.5,
        use_d3:bool=False,
        d3_pivot_ratio:float=0.7,
        d3_cluster_anchor_count:int=24,
        d3_cluster_radius:int=2,
        d3_cluster_weight:float=0.05,
        d3_cluster_inside_value:float=0.25,
        d3_cluster_outside_value:float=1.0,
        d3_use_graph_mask:bool=False,
        window_size:int=0,
        save_pt:bool=False,
        save_path:str="",
        table4_profile_enabled:bool=False,
):
    
    model._D2Pruner_info = {
        "hooks": [],
        "args": {
            "use_fast_v":use_fast_v,
            "use_dart":use_dart,
            "use_graph_attn":use_graph_attn,
            "use_relative_attn":use_relative_attn,
            "fast_v_sys_length":fast_v_sys_length,
            "fast_v_image_token_length": fast_v_image_token_length,
            "fast_v_keep_k": fast_v_keep_k,
            "fast_v_attention_ratio":fast_v_attention_ratio,
            "fast_v_agg_layer":fast_v_agg_layer,
            "similarity_threshold":similarity_threshold,
            "pivot_ratio":pivot_ratio,
            "spatial_weight":spatial_weight,
            "d2_prior_path":d2_prior_path,
            "use_d2_fast":use_d2_fast,
            "relobj_prior_dir":relobj_prior_dir,
            "relobj_obj_lambda":relobj_obj_lambda,
            "relobj_tag_count":relobj_tag_count,
            "relobj_tag_profile":relobj_tag_profile,
            "relobj_tag_mode":relobj_tag_mode,
            "relobj_tag_cluster_gate":relobj_tag_cluster_gate,
            "relobj_tail_keep_score":relobj_tail_keep_score,
            "relobj_tail_keep_mix":relobj_tail_keep_mix,
            "use_d3":use_d3,
            "d3_pivot_ratio":d3_pivot_ratio,
            "d3_cluster_anchor_count":d3_cluster_anchor_count,
            "d3_cluster_radius":d3_cluster_radius,
            "d3_cluster_weight":d3_cluster_weight,
            "d3_cluster_inside_value":d3_cluster_inside_value,
            "d3_cluster_outside_value":d3_cluster_outside_value,
            "d3_use_graph_mask":d3_use_graph_mask,
            "window_size":window_size,
            "save_pt":save_pt,
            "save_path":save_path,
            "table4_profile_enabled":table4_profile_enabled,
            "wopos_attnweights":False,
        }
    }

    for _, module in model.named_modules():
        if isinstance_str(module, "LlavaLlamaModel"):
            module.__class__ = make_D2Pruner_fn(module.__class__)
            module._D2Pruner_info = model._D2Pruner_info
        
        if isinstance_str(module, "LlamaDecoderLayer"):
            module.__class__ = make_layer_fn(module.__class__)
            module._D2Pruner_info = model._D2Pruner_info
        if isinstance_str(module, "LlamaAttention"):
            module.__class__ = make_attn_fn(module.__class__)
            module._D2Pruner_info = model._D2Pruner_info

        
    return model
    
