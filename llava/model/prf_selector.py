from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch


PRF_TAG_ALIASES = {
    "prf_debiasonly_core112_tag16",
    "prf_nodeprior_lam005_core112_tag16",
    "prf_nodeprior_lam010_core112_tag16",
    "prf_nodeprior_lam020_core112_tag16",
    "prf_quotaprior_lam010_core112_tag16",
    "prf_flow_lam010_a05_b025_core112_tag16",
    "prf_full_core112_tag16",
}

_PRF_PRIOR_CACHE: dict[tuple[str, str], dict[str, torch.Tensor]] = {}


def _as_float_tensor(values: Any, device: torch.device | None = None) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=device).flatten()


def _minmax(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = values.float().flatten()
    finite = torch.isfinite(x)
    if not bool(finite.any().item()):
        return torch.zeros_like(x)
    lo = x[finite].min()
    hi = x[finite].max()
    return (x - lo) / (hi - lo).clamp_min(eps)


def _zscore(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = values.float().flatten()
    finite = torch.isfinite(x)
    if not bool(finite.any().item()):
        return torch.zeros_like(x)
    mean = x[finite].mean()
    std = x[finite].std(unbiased=False).clamp_min(eps)
    return torch.where(finite, (x - mean) / std, torch.zeros_like(x))


def _rank_norm(values: torch.Tensor) -> torch.Tensor:
    x = values.float().flatten()
    if int(x.numel()) <= 1:
        return torch.zeros_like(x)
    order = torch.argsort(x, stable=True)
    ranks = torch.empty_like(x)
    ranks[order] = torch.arange(int(x.numel()), device=x.device, dtype=torch.float32)
    return ranks / float(max(1, int(x.numel()) - 1))


def _grid_shape(num_tokens: int) -> tuple[int, int]:
    side = int(round(math.sqrt(float(num_tokens))))
    if side * side == int(num_tokens):
        return side, side
    return 1, int(num_tokens)


def _cell_ids(num_tokens: int, rows: int, cols: int, coarse_grid: int = 4, device: torch.device | None = None) -> torch.Tensor:
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    coarse_grid = max(1, int(coarse_grid))
    rr = torch.arange(rows, device=device).repeat_interleave(cols)[:num_tokens]
    cc = torch.arange(cols, device=device).repeat(rows)[:num_tokens]
    cell_r = torch.clamp((rr * coarse_grid) // rows, 0, coarse_grid - 1)
    cell_c = torch.clamp((cc * coarse_grid) // cols, 0, coarse_grid - 1)
    return (cell_r * coarse_grid + cell_c).long()


def _neighbor_table(rows: int, cols: int, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    num_tokens = rows * cols
    max_neighbors = 8
    idx = torch.zeros((num_tokens, max_neighbors), device=device, dtype=torch.long)
    mask = torch.zeros((num_tokens, max_neighbors), device=device, dtype=torch.bool)
    for r in range(rows):
        for c in range(cols):
            center = r * cols + c
            k = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        idx[center, k] = nr * cols + nc
                        mask[center, k] = True
                        k += 1
    return idx, mask


def _default_prior_dir() -> Path:
    env = os.environ.get("PRF_PRIOR_DIR") or os.environ.get("HOLOV_PRF_PRIOR_DIR")
    if env:
        return Path(env)
    return Path("outputs") / "prf_calibration" / "llava-v1.5-7b" / "latest"


def _resolve_prior_dir(prior_dir: str | os.PathLike[str] | None) -> Path:
    path = Path(prior_dir) if prior_dir else _default_prior_dir()
    if path.name == "latest" and path.is_symlink():
        return path.resolve()
    return path


def load_prf_prior(prior_dir: str | os.PathLike[str] | None, device: torch.device) -> dict[str, torch.Tensor]:
    path = _resolve_prior_dir(prior_dir)
    key = (str(path.resolve() if path.exists() else path), str(device))
    if key in _PRF_PRIOR_CACHE:
        return _PRF_PRIOR_CACHE[key]
    tensors = path / "tensors"
    if not tensors.exists():
        raise FileNotFoundError(f"PRF prior tensors not found: {tensors}")

    def load_one(name: str) -> torch.Tensor:
        item = torch.load(tensors / name, map_location="cpu")
        return _as_float_tensor(item, device=device)

    prior = {
        "B_generic": load_one("B_generic.pt"),
        "B_relation": load_one("B_relation.pt"),
        "R_node_global": load_one("R_node_global.pt"),
        "R_node_paired_mean": load_one("R_node_paired_mean.pt"),
        "F_rel_prior": load_one("F_rel_prior.pt"),
        "R_clean_signed": load_one("R_clean_signed.pt"),
        "R_clean_pos": load_one("R_clean_pos.pt"),
    }
    _PRF_PRIOR_CACHE[key] = prior
    return prior


def compute_debiased_attention(A_img: torch.Tensor, B_generic: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    attn = A_img.float().flatten().clamp_min(0.0)
    attn = attn / attn.sum().clamp_min(eps)
    bias = B_generic.float().flatten().to(attn.device).clamp_min(eps)
    bias = bias / bias.sum().clamp_min(eps)
    return _zscore(torch.log(attn + eps) - torch.log(bias + eps), eps=eps)


def compute_holov_diversity(hidden_states: torch.Tensor, crop_grid: tuple[int, int] = (4, 4), eps: float = 1e-6) -> torch.Tensor:
    token = hidden_states.float()
    n = int(token.shape[0])
    rows, cols = _grid_shape(n)
    cell_id = _cell_ids(n, rows, cols, coarse_grid=int(crop_grid[0]), device=token.device)
    z = token / token.norm(dim=-1, keepdim=True).clamp_min(eps)
    out = torch.zeros(n, device=token.device, dtype=torch.float32)
    for cell in range(int(crop_grid[0]) * int(crop_grid[1])):
        ids = torch.nonzero(cell_id == cell, as_tuple=False).view(-1)
        if int(ids.numel()) <= 1:
            continue
        local = z[ids]
        sim = local @ local.t()
        sim = sim.masked_fill(torch.eye(int(ids.numel()), device=token.device, dtype=torch.bool), 0.0)
        mean = sim.sum(dim=-1) / float(max(1, int(ids.numel()) - 1))
        var = ((sim - mean[:, None]) ** 2).sum(dim=-1) / float(max(1, int(ids.numel()) - 1))
        out[ids] = var
    return _minmax(out, eps=eps)


def _local_detail_score(hidden_states: torch.Tensor, neighbor_idx: torch.Tensor, neighbor_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    token = hidden_states.float()
    z = token / token.norm(dim=-1, keepdim=True).clamp_min(eps)
    neigh = z[neighbor_idx.long()]
    cos = (z[:, None, :] * neigh).sum(dim=-1)
    diff = (1.0 - cos).clamp_min(0.0).masked_fill(~neighbor_mask.bool(), 0.0)
    denom = neighbor_mask.float().sum(dim=-1).clamp_min(1.0)
    return _minmax(diff.sum(dim=-1) / denom, eps=eps)


def build_prf_local_graph(
    hidden_states: torch.Tensor,
    r_clean: torch.Tensor,
    grid_size: int = 24,
    kappa: float = 0.5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(hidden_states.shape[0])
    rows, cols = _grid_shape(n)
    if rows != int(grid_size) or cols != int(grid_size):
        rows, cols = _grid_shape(n)
    neighbor_idx, neighbor_mask = _neighbor_table(rows, cols, device=hidden_states.device)
    token = hidden_states.float()
    z = token / token.norm(dim=-1, keepdim=True).clamp_min(eps)
    neigh = z[neighbor_idx.long()]
    cos = (z[:, None, :] * neigh).sum(dim=-1).clamp_min(0.0)
    r = _zscore(r_clean.to(hidden_states.device).float(), eps=eps)
    rel = torch.exp(float(kappa) * (r[:, None] + r[neighbor_idx.long()]) * 0.5).clamp(max=20.0)
    weights = cos * rel
    weights = weights.masked_fill(~neighbor_mask.bool(), 0.0)
    empty = weights.sum(dim=-1) <= eps
    if bool(empty.any().item()):
        uniform = neighbor_mask.float() / neighbor_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        weights = torch.where(empty[:, None], uniform, weights)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(eps)
    return neighbor_idx.long(), neighbor_mask.bool(), weights.float()


def diffuse_prf_attention(
    m0: torch.Tensor,
    neighbor_idx: torch.Tensor,
    neighbor_mask: torch.Tensor,
    weights: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(m0.numel())
    device = m0.device

    def incoming(mass: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(n, device=device, dtype=torch.float32)
        source = torch.arange(n, device=device).view(-1, 1).expand_as(neighbor_idx)
        del source
        target = neighbor_idx.long().flatten()
        valid = neighbor_mask.bool().flatten()
        contrib = (mass.float().view(-1, 1) * weights.float()).flatten()
        out.scatter_add_(0, target[valid], contrib[valid])
        return out

    m1 = incoming(m0.float())
    m2 = incoming(m1)
    flow = m0.float() + float(alpha) * m1 + float(beta) * m2
    return flow, m1, m2


def _parse_variant(alias: str) -> dict[str, Any]:
    name = str(alias or "prf_flow_lam010_a05_b025_core112_tag16").lower()
    cfg: dict[str, Any] = {
        "method": name,
        "kind": "flow",
        "lambda_prior": 0.10,
        "alpha": 0.5,
        "beta": 0.25,
        "core": 112,
        "tag": 16,
        "q_min": 2,
        "q_max": 12,
        "tau_quota": 1.0,
        "diversity_weight": 0.30,
        "detail_weight": 0.05,
        "dup_weight": 0.05,
        "quota_prior": False,
        "use_flow": True,
        "use_signed_prior": True,
    }
    if name == "prf_debiasonly_core112_tag16":
        cfg.update({"kind": "debiasonly", "lambda_prior": 0.0, "use_flow": False})
    elif name.startswith("prf_nodeprior"):
        cfg.update({"kind": "nodeprior", "use_flow": False})
        if "lam005" in name:
            cfg["lambda_prior"] = 0.05
        elif "lam020" in name:
            cfg["lambda_prior"] = 0.20
        else:
            cfg["lambda_prior"] = 0.10
    elif name == "prf_quotaprior_lam010_core112_tag16":
        cfg.update({"kind": "quotaprior", "use_flow": False, "lambda_prior": 0.10, "quota_prior": True})
    elif name == "prf_full_core112_tag16":
        cfg.update({"kind": "full", "use_flow": True, "quota_prior": True})
    elif name == "prf_flow_lam010_a05_b025_core112_tag16":
        cfg.update({"kind": "flow", "use_flow": True, "quota_prior": False})
    return cfg


def compute_cell_scores(
    core_score: torch.Tensor,
    cell_id: torch.Tensor,
    relation_prior: torch.Tensor | None = None,
    quota_prior: bool = False,
) -> torch.Tensor:
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) else 1
    masses = torch.zeros(num_cells, device=core_score.device, dtype=torch.float32)
    rel = relation_prior.to(core_score.device).float() if relation_prior is not None else torch.zeros_like(core_score.float())
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) == 0:
            continue
        take = min(4, int(ids.numel()))
        top = torch.topk(core_score[ids].float(), k=take).values.mean()
        if quota_prior:
            top = top + 0.10 * _zscore(rel)[ids].mean()
        masses[cell] = top
    return masses


def bound_round_quota(
    cell_scores: torch.Tensor,
    K_core: int = 112,
    q_min: int = 2,
    q_max: int = 12,
    tau: float = 1.0,
) -> torch.Tensor:
    scores = cell_scores.float().flatten()
    num_cells = int(scores.numel())
    K_core = max(0, int(K_core))
    q_min = max(0, int(q_min))
    q_max = max(q_min, int(q_max))
    quota = torch.full((num_cells,), min(q_min, K_core), device=scores.device, dtype=torch.long)
    if num_cells == 0 or K_core <= 0:
        return quota
    base = int(quota.sum().item())
    if base > K_core:
        quota.zero_()
        base = 0
    remaining = K_core - base
    probs = torch.softmax(_zscore(scores) / max(float(tau), 1e-6), dim=0)
    add = torch.floor(probs * float(remaining)).long()
    add = torch.minimum(add, torch.full_like(add, q_max) - quota)
    quota += add
    while int(quota.sum().item()) < K_core:
        eligible = torch.where(quota < q_max, scores, torch.full_like(scores, float("-inf")))
        idx = int(torch.argmax(eligible).item())
        if not math.isfinite(float(eligible[idx].item())):
            break
        quota[idx] += 1
    while int(quota.sum().item()) > K_core:
        eligible = torch.where(quota > q_min, -scores, torch.full_like(scores, float("-inf")))
        idx = int(torch.argmax(eligible).item())
        if not math.isfinite(float(eligible[idx].item())):
            break
        quota[idx] -= 1
    return quota.long()


def quota_select(
    core_scores: torch.Tensor,
    hidden_states: torch.Tensor,
    quotas: torch.Tensor,
    crop_grid: tuple[int, int] = (4, 4),
    mu_dup: float = 0.05,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, float]:
    token = hidden_states.float()
    n = int(token.shape[0])
    rows, cols = _grid_shape(n)
    cell_id = _cell_ids(n, rows, cols, coarse_grid=int(crop_grid[0]), device=token.device)
    z = token / token.norm(dim=-1, keepdim=True).clamp_min(eps)
    selected: list[int] = []
    local_dup_values: list[float] = []
    for cell in range(int(quotas.numel())):
        take = int(quotas[cell].item())
        if take <= 0:
            continue
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) == 0:
            continue
        local_selected: list[int] = []
        candidate = set(int(x) for x in ids.detach().cpu().tolist())
        for _ in range(min(take, len(candidate))):
            best_idx = None
            best_score = -float("inf")
            best_dup = 0.0
            for idx in list(candidate):
                dup = 0.0
                if local_selected:
                    sel = torch.tensor(local_selected, device=token.device, dtype=torch.long)
                    dup = float((z[int(idx)] @ z[sel].t()).max().item())
                score = float(core_scores[int(idx)].item()) - float(mu_dup) * max(0.0, dup)
                if score > best_score:
                    best_score = score
                    best_idx = int(idx)
                    best_dup = max(0.0, dup)
            if best_idx is None:
                break
            local_selected.append(best_idx)
            selected.append(best_idx)
            candidate.remove(best_idx)
            local_dup_values.append(best_dup)
    if not selected:
        return torch.empty(0, device=token.device, dtype=torch.long), 0.0
    out = torch.tensor(selected, device=token.device, dtype=torch.long)
    return torch.unique(out, sorted=True), float(sum(local_dup_values) / max(1, len(local_dup_values)))


def _repair_to_k(selected: torch.Tensor, keep: int, fallback_scores: torch.Tensor) -> torch.Tensor:
    device = fallback_scores.device
    keep = max(0, min(int(keep), int(fallback_scores.numel())))
    selected = torch.as_tensor(selected, device=device, dtype=torch.long).flatten()
    selected = selected[(selected >= 0) & (selected < int(fallback_scores.numel()))]
    selected = torch.unique(selected, sorted=True) if int(selected.numel()) else selected
    if int(selected.numel()) > keep:
        selected = selected[torch.argsort(fallback_scores[selected].float(), descending=True, stable=True)[:keep]]
    if int(selected.numel()) < keep:
        mask = torch.zeros(int(fallback_scores.numel()), device=device, dtype=torch.bool)
        if int(selected.numel()):
            mask[selected.long()] = True
        order = torch.argsort(fallback_scores.float(), descending=True, stable=True)
        fill = []
        for idx in order.detach().cpu().tolist():
            if len(fill) + int(selected.numel()) >= keep:
                break
            if not bool(mask[int(idx)].item()):
                fill.append(int(idx))
        if fill:
            selected = torch.cat([selected.long(), torch.tensor(fill, device=device, dtype=torch.long)])
    return torch.sort(torch.unique(selected.long(), sorted=True)[:keep]).values


def prf_select_indices(
    image_token: torch.Tensor,
    image_attention: torch.Tensor,
    num_patches: int,
    new_image_token_num: int,
    *,
    prior_dir: str | os.PathLike[str] | None = None,
    variant: str = "prf_flow_lam010_a05_b025_core112_tag16",
    tag_supplement_fn: Callable[..., tuple[torch.Tensor, dict[str, Any]]] | None = None,
    return_diagnostics: bool = False,
    esp: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    del num_patches
    started = time.perf_counter()
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(new_image_token_num), n))
    cfg = _parse_variant(variant)
    rows, cols = _grid_shape(n)
    try:
        prior = load_prf_prior(prior_dir, device=device)
        B = prior["B_generic"][:n].to(device=device).float()
        R = (prior["R_clean_signed"] if cfg.get("use_signed_prior", True) else prior["R_clean_pos"])[:n].to(device=device).float()
        if int(B.numel()) != n or int(R.numel()) != n:
            raise ValueError(f"prior length mismatch: B={int(B.numel())} R={int(R.numel())} n={n}")

        D = compute_debiased_attention(image_attention.float(), B, eps=1e-7)
        attn_norm = _minmax(image_attention.float().clamp_min(0.0), eps=esp)
        token = image_token.float()
        norm_score = _minmax(token.norm(dim=-1), eps=esp)
        neighbor_idx, neighbor_mask = _neighbor_table(rows, cols, device=device)
        local_score = _local_detail_score(token, neighbor_idx, neighbor_mask, eps=esp)
        diversity = compute_holov_diversity(token, crop_grid=(4, 4), eps=esp)
        detail_penalty = _minmax(0.55 * attn_norm + 0.25 * norm_score + 0.20 * local_score, eps=esp)

        lam = float(cfg["lambda_prior"])
        if cfg["kind"] == "debiasonly":
            flow = _rank_norm(D)
            m1 = torch.zeros_like(flow)
            m2 = torch.zeros_like(flow)
        elif cfg["use_flow"]:
            m0 = torch.softmax(D + lam * _zscore(R, eps=esp), dim=0)
            graph_idx, graph_mask, graph_w = build_prf_local_graph(token, R, grid_size=rows, kappa=0.5, eps=esp)
            flow_raw, m1, m2 = diffuse_prf_attention(
                m0,
                graph_idx,
                graph_mask,
                graph_w,
                alpha=float(cfg["alpha"]),
                beta=float(cfg["beta"]),
            )
            flow = _rank_norm(flow_raw)
        else:
            flow_raw = torch.softmax(D + lam * _zscore(R, eps=esp), dim=0)
            flow = _rank_norm(flow_raw)
            m1 = torch.zeros_like(flow)
            m2 = torch.zeros_like(flow)

        if cfg["kind"] in {"debiasonly", "quotaprior"}:
            base = _rank_norm(D)
        else:
            base = flow
        core_score = (
            base.float()
            + float(cfg["diversity_weight"]) * diversity.float()
            - float(cfg["detail_weight"]) * detail_penalty.float()
        )
        cell_id = _cell_ids(n, rows, cols, coarse_grid=4, device=device)
        cell_scores = compute_cell_scores(core_score, cell_id, relation_prior=R, quota_prior=bool(cfg["quota_prior"]))
        q_core = bound_round_quota(
            cell_scores,
            K_core=int(cfg["core"]),
            q_min=int(cfg["q_min"]),
            q_max=int(cfg["q_max"]),
            tau=float(cfg["tau_quota"]),
        )
        core, local_dup_mean = quota_select(
            core_score,
            token,
            q_core,
            crop_grid=(4, 4),
            mu_dup=float(cfg["dup_weight"]),
            eps=esp,
        )
        core = _repair_to_k(core, int(cfg["core"]), core_score)
        k_tag = max(0, min(int(cfg["tag"]), keep - int(core.numel())))
        if tag_supplement_fn is None or k_tag <= 0:
            tag = torch.empty(0, device=device, dtype=torch.long)
            tag_meta: dict[str, Any] = {}
        else:
            tag, tag_meta = tag_supplement_fn(image_token, image_attention, keep, rows, cols, core, k_tag, esp=esp)
        final = _repair_to_k(torch.cat([core.long(), tag.long()]), keep, core_score)
        core_set = set(int(x) for x in core.detach().cpu().tolist())
        tag_set = set(int(x) for x in tag.detach().cpu().tolist())
        final_set = set(int(x) for x in final.detach().cpu().tolist())
        counts = torch.bincount(cell_id[final.long()].long(), minlength=16).float() if int(final.numel()) else torch.zeros(16, device=device)
        probs = counts / counts.sum().clamp_min(1.0)
        quota_entropy = float((-(probs * torch.log(probs.clamp_min(1e-8))).sum()).item())
        diag = {
            "selector_mode": "prf_tag",
            "method_name": str(cfg["method"]),
            "variant_kind": str(cfg["kind"]),
            "prior_dir": str(_resolve_prior_dir(prior_dir)),
            "K_total": int(keep),
            "K_core": int(cfg["core"]),
            "K_tag": int(k_tag),
            "core_actual": int(len(core_set & final_set)),
            "tag_actual": int(len(tag_set & final_set)),
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "duplicate_count": int(int(core.numel()) + int(tag.numel()) - len(core_set | tag_set)),
            "tag_overlap_core": int(len(core_set & tag_set)),
            "fallback_reason": "none",
            "fallback_count": 0,
            "active_crops": int((counts > 0).sum().item()),
            "quota_min": int(q_core.min().item()) if int(q_core.numel()) else 0,
            "quota_max": int(q_core.max().item()) if int(q_core.numel()) else 0,
            "quota_entropy": quota_entropy,
            "max_crop_count": int(counts.max().item()) if int(counts.numel()) else 0,
            "selected_debiased_mass": float(D[final.long()].sum().item()),
            "selected_flow_mass": float(flow[final.long()].sum().item()),
            "selected_relation_prior_mass": float(_zscore(R)[final.long()].sum().item()),
            "selected_diversity_mean": float(diversity[final.long()].mean().item()) if int(final.numel()) else 0.0,
            "selected_detail_penalty_mean": float(detail_penalty[final.long()].mean().item()) if int(final.numel()) else 0.0,
            "local_dup_mean": float(local_dup_mean),
            "micro_cluster": _micro_cluster_rate(final, neighbor_idx, neighbor_mask),
            "tag_score_mean": float(tag_meta.get("tag_score", torch.zeros_like(core_score))[tag.long()].mean().item()) if tag_meta and int(tag.numel()) else 0.0,
            "attention_extract_ms": 0.0,
            "debias_ms": 0.0,
            "graph_build_ms": 0.0,
            "diffusion_ms": 0.0,
            "quota_select_ms": 0.0,
            "tag_supplement_ms": 0.0,
            "selector_total_ms": float((time.perf_counter() - started) * 1000.0),
            "selector_ms": float((time.perf_counter() - started) * 1000.0),
            "core_indices": sorted(core_set),
            "tag_indices": sorted(tag_set),
        }
        return (final.long(), diag) if return_diagnostics else final.long()
    except Exception as exc:
        score = image_attention.float().flatten()
        final = torch.argsort(score, descending=True, stable=True)[:keep]
        final = torch.sort(final.long()).values
        diag = {
            "selector_mode": "prf_tag",
            "method_name": str(cfg["method"]),
            "variant_kind": str(cfg["kind"]),
            "prior_dir": str(_resolve_prior_dir(prior_dir)),
            "K_total": int(keep),
            "K_core": 0,
            "K_tag": 0,
            "core_actual": 0,
            "tag_actual": 0,
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "duplicate_count": 0,
            "tag_overlap_core": 0,
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": 1,
            "selector_total_ms": float((time.perf_counter() - started) * 1000.0),
            "selector_ms": float((time.perf_counter() - started) * 1000.0),
        }
        return (final.long(), diag) if return_diagnostics else final.long()


def _micro_cluster_rate(selected: torch.Tensor, neighbor_idx: torch.Tensor, neighbor_mask: torch.Tensor) -> float:
    selected = selected.long().flatten()
    if int(selected.numel()) <= 1:
        return 0.0
    selected_set = set(int(x) for x in selected.detach().cpu().tolist())
    close = 0
    for idx in selected_set:
        neigh = neighbor_idx[int(idx)][neighbor_mask[int(idx)]].detach().cpu().tolist()
        if any(int(n) in selected_set for n in neigh):
            close += 1
    return float(close) / float(max(1, len(selected_set)))


def prf_log(diag: dict[str, Any]) -> None:
    print(
        "[PRF-TAG] "
        "selector_mode=prf_tag "
        f"method_name={diag.get('method_name', 'prf_flow_lam010_a05_b025_core112_tag16')} "
        f"variant_kind={diag.get('variant_kind', 'flow')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_core={int(diag.get('K_core', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"core_actual={int(diag.get('core_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_k={int(diag.get('final_k', diag.get('final_tokens', 0)))} "
        f"active_crops={int(diag.get('active_crops', 0))} "
        f"quota_min={int(diag.get('quota_min', 0))} "
        f"quota_max={int(diag.get('quota_max', 0))} "
        f"micro_cluster={float(diag.get('micro_cluster', 0.0)):.4f} "
        f"local_dup_mean={float(diag.get('local_dup_mean', 0.0)):.4f} "
        f"tag_overlap_core={int(diag.get('tag_overlap_core', 0))} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"selector_total_ms={float(diag.get('selector_total_ms', diag.get('selector_ms', 0.0))):.3f}",
        flush=True,
    )


def write_prf_diag_jsonl(path: str | os.PathLike[str], diag: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(diag, ensure_ascii=True, sort_keys=True) + "\n")
