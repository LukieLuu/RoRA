from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from llava.model.qdh_heatmap import (
    build_local_transition,
    compute_qdebias_heatmap,
    compute_qflow_heatmap,
    cosine,
    entropy,
    load_generic_bias,
    maybe_save_heatmap_artifacts,
    pearson_corr,
    stable_counter,
)


QDH_QFLOW_ALIASES = {
    "qdebias_holocore112_tag16",
    "qflow_holocore112_tag16",
    "qflow_detaildrop_holocore112_tag16",
}


def _minmax(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    x = x.float()
    return (x - x.min()) / (x.max() - x.min() + float(eps))


def _grid_shape(n: int) -> tuple[int, int]:
    side = int(round(float(n) ** 0.5))
    if side * side == int(n):
        return side, side
    return int(n), 1


def _cell_ids(n: int, rows: int, cols: int, root: int = 4, device=None) -> torch.Tensor:
    ids = []
    for idx in range(int(n)):
        r = idx // int(cols)
        c = idx % int(cols)
        rb = min(int(root) - 1, int(r * int(root) / max(1, int(rows))))
        cb = min(int(root) - 1, int(c * int(root) / max(1, int(cols))))
        ids.append(rb * int(root) + cb)
    return torch.tensor(ids, device=device, dtype=torch.long)


def _crop_mean_diversity(hidden: torch.Tensor, cell_id: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Holo-style contextual diversity without a dense global similarity matrix."""
    h = F.normalize(hidden.float(), dim=-1)
    n_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) else 1
    out = torch.zeros(int(h.shape[0]), device=h.device, dtype=torch.float32)
    for c in range(n_cells):
        idx = torch.where(cell_id == c)[0]
        if int(idx.numel()) == 0:
            continue
        mean = F.normalize(h[idx].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        out[idx] = (1.0 - (h[idx] * mean[None, :]).sum(dim=-1)).clamp(min=0.0)
    return _minmax(out, eps=eps)


def _bound_round_quota(cell_scores: torch.Tensor, total: int, q_min: int = 1, q_max: int = 36) -> torch.Tensor:
    scores = torch.clamp(cell_scores.float(), min=0.0)
    n = int(scores.numel())
    total = max(0, int(total))
    if total <= 0:
        return torch.zeros(n, device=scores.device, dtype=torch.long)
    q_min = max(0, int(q_min))
    q_max = max(q_min, int(q_max))
    quota = torch.full((n,), q_min, device=scores.device, dtype=torch.long)
    remaining = total - int(quota.sum().item())
    if remaining < 0:
        quota.zero_()
        remaining = total
    if remaining > 0:
        weights = scores + 1e-7
        weights = weights / weights.sum()
        raw = weights * float(remaining)
        add = torch.floor(raw).long()
        add = torch.minimum(add, torch.full_like(add, q_max) - quota)
        quota += add
        remaining = total - int(quota.sum().item())
        frac_order = torch.argsort(raw - torch.floor(raw), descending=True, stable=True)
        for idx in frac_order.tolist():
            if remaining <= 0:
                break
            if int(quota[idx].item()) >= q_max:
                continue
            quota[idx] += 1
            remaining -= 1
    if int(quota.sum().item()) > total:
        order = torch.argsort(scores, descending=False, stable=True)
        excess = int(quota.sum().item()) - total
        for idx in order.tolist():
            while excess > 0 and int(quota[idx].item()) > 0:
                quota[idx] -= 1
                excess -= 1
            if excess <= 0:
                break
    return quota.long()


def _quota_topk(score: torch.Tensor, cell_id: torch.Tensor, quota: torch.Tensor) -> torch.Tensor:
    chosen = []
    for c in range(int(quota.numel())):
        count = int(quota[c].item())
        if count <= 0:
            continue
        idx = torch.where(cell_id == c)[0]
        if int(idx.numel()) == 0:
            continue
        k = min(count, int(idx.numel()))
        order = torch.argsort(score[idx].float(), descending=True, stable=True)[:k]
        chosen.extend(int(x) for x in idx[order].detach().cpu().tolist())
    return torch.tensor(sorted(set(chosen)), device=score.device, dtype=torch.long)


def _repair_exact_k(selected: torch.Tensor, score: torch.Tensor, keep: int) -> tuple[torch.Tensor, int]:
    keep = int(keep)
    selected = torch.unique(selected.long(), sorted=True)
    fallback_count = 0
    if int(selected.numel()) > keep:
        order = torch.argsort(score[selected].float(), descending=True, stable=True)[:keep]
        selected = torch.sort(selected[order].long()).values
    if int(selected.numel()) < keep:
        used = {int(x) for x in selected.detach().cpu().tolist()}
        add = []
        for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            used.add(idx)
            add.append(idx)
            fallback_count += 1
            if len(used) >= keep:
                break
        if add:
            selected = torch.sort(torch.cat([selected, torch.tensor(add, device=score.device, dtype=torch.long)])).values
    return selected[:keep].long(), fallback_count


def _tag_supplement(tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp):
    if tag_supplement_fn is None or int(k_tag) <= 0:
        return torch.empty(0, device=image_attention.device, dtype=torch.long), {}
    return tag_supplement_fn(image_token, image_attention, keep, rows, cols, core, k_tag, esp=esp)


def _micro_cluster_rate(indices, rows: int = 24, cols: int = 24) -> float:
    values = sorted({int(x) for x in indices})
    if not values:
        return 0.0
    selected = set(values)
    clustered = 0
    for idx in values:
        r, c = divmod(idx, int(cols))
        hit = False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < int(rows) and 0 <= cc < int(cols) and (rr * int(cols) + cc) in selected:
                    hit = True
                    break
            if hit:
                break
        clustered += int(hit)
    return float(clustered) / max(1, len(values))


def qdh_select_indices(
    image_token: torch.Tensor,
    image_attention: torch.Tensor,
    num_patches: int,
    keep: int,
    *,
    generic_bias_path: str | Path | None,
    variant: str = "qflow_holocore112_tag16",
    tag_supplement_fn=None,
    return_diagnostics: bool = False,
    esp: float = 1e-6,
    clip: float = 3.0,
    tau_heat: float = 1.0,
    flow_alpha: float = 0.5,
    flow_beta: float = 0.25,
    flow_self_loop: float = 0.0,
    lambda_heat: float = 1.0,
    detail_eta: float = 0.10,
    heatmap_dir: str | Path | None = None,
    heatmap_limit: int = 0,
):
    del num_patches
    started = time.perf_counter()
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    variant = str(variant or "qflow_holocore112_tag16").lower()
    if variant not in QDH_QFLOW_ALIASES:
        variant = "qflow_holocore112_tag16"
    k_core = min(112, keep)
    k_tag = max(0, min(16, keep - k_core))
    fallback_reason = "none"
    fallback_count = 0

    try:
        if n != 576:
            raise ValueError(f"QDH expects 576 visual tokens, got {n}")
        b_generic = load_generic_bias(generic_bias_path, device=device, eps=esp)
        maps = compute_qdebias_heatmap(image_attention, b_generic, eps=esp, clip=clip)
        rows, cols = _grid_shape(n)
        cell_id = _cell_ids(n, rows, cols, root=4, device=device)
        diversity = _crop_mean_diversity(image_token.float(), cell_id, eps=esp)
        use_flow = variant in {"qflow_holocore112_tag16", "qflow_detaildrop_holocore112_tag16"}
        if use_flow:
            transition = build_local_transition(
                image_token.float(), rows=rows, cols=cols, eps=esp, self_loop=flow_self_loop
            )
            flow_maps = compute_qflow_heatmap(
                maps["D_signed"], transition, tau_heat=tau_heat, alpha=flow_alpha, beta=flow_beta, eps=esp
            )
            heat = flow_maps["F_minmax"]
        else:
            flow_maps = {}
            heat = maps["D_minmax"]
        core_score = diversity + float(lambda_heat) * heat.float()
        tag_score = torch.zeros_like(core_score)
        if variant == "qflow_detaildrop_holocore112_tag16":
            _, tag_meta = _tag_supplement(
                tag_supplement_fn, image_token, image_attention, keep, rows, cols, torch.empty(0, device=device, dtype=torch.long), 1, esp
            )
            tag_score = tag_meta.get("tag_score", torch.zeros_like(core_score)) if isinstance(tag_meta, dict) else torch.zeros_like(core_score)
            if not isinstance(tag_score, torch.Tensor) or int(tag_score.numel()) != n:
                tag_score = torch.zeros_like(core_score)
            core_score = core_score - float(detail_eta) * _minmax(tag_score.to(device=device), eps=esp)
        cell_scores = torch.zeros(16, device=device, dtype=torch.float32)
        for c in range(16):
            idx = torch.where(cell_id == c)[0]
            if int(idx.numel()) > 0:
                cell_scores[c] = core_score[idx].mean()
        quota = _bound_round_quota(cell_scores, k_core, q_min=1, q_max=36)
        core = _quota_topk(core_score, cell_id, quota)
        core, repair_count = _repair_exact_k(core, core_score, k_core)
        fallback_count += int(repair_count)
        if repair_count:
            fallback_reason = "core_repair"
        tag_ids, tag_meta = _tag_supplement(
            tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp
        )
        core_set = {int(x) for x in core.detach().cpu().tolist()}
        tag_values = []
        used = set(core_set)
        for idx in tag_ids.detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_values.append(idx)
            used.add(idx)
            if len(tag_values) >= k_tag:
                break
        if len(tag_values) < k_tag:
            fill_score = tag_meta.get("tag_score", image_attention.float()) if isinstance(tag_meta, dict) else image_attention.float()
            for idx in torch.argsort(fill_score.float(), descending=True, stable=True).detach().cpu().tolist():
                idx = int(idx)
                if idx in used:
                    continue
                used.add(idx)
                tag_values.append(idx)
                fallback_count += 1
                if len(tag_values) >= k_tag:
                    break
            if fallback_reason == "none" and len(tag_values) != k_tag:
                fallback_reason = "tag_repair"
        final_values = sorted(core_set | set(tag_values))
        if len(final_values) < keep:
            for idx in torch.argsort(core_score.float(), descending=True, stable=True).detach().cpu().tolist():
                idx = int(idx)
                if idx in used:
                    continue
                used.add(idx)
                final_values.append(idx)
                fallback_count += 1
                if len(final_values) >= keep:
                    break
            if fallback_reason == "none":
                fallback_reason = "final_repair"
        final = torch.tensor(sorted(final_values[:keep]), device=device, dtype=torch.long)
        final_set = {int(x) for x in final.detach().cpu().tolist()}
        core_actual = len(core_set & final_set)
        tag_actual = len(set(tag_values) & final_set)
        if fallback_reason == "core_repair" and int(core.numel()) == k_core and int(final.numel()) == keep:
            # Core repair only resolves quota rounding and is not a runtime failure.
            fallback_reason = "none"
            fallback_count = 0
        counter = stable_counter()
        maybe_save_heatmap_artifacts(
            heatmap_dir,
            variant,
            counter,
            {
                "A_q": maps["A_q"],
                "D_q_signed": maps["D_signed"],
                "D_q_pos": maps["D_pos"],
                "F_q": flow_maps.get("F", maps["D_softmax"]),
                "CoreScore": _minmax(core_score, eps=esp),
                "HoloDiversity": diversity,
                "DetailPenalty": _minmax(tag_score, eps=esp),
            },
            limit=heatmap_limit,
        )
        counts = torch.bincount(cell_id[final].long(), minlength=16).float()
        active_cells = int((counts > 0).sum().item())
        diag = {
            "selector_mode": "qdh_qflow_tag",
            "method_name": variant,
            "attn_source": "current_image_attention",
            "K_total": int(keep),
            "K_core": int(k_core),
            "K_tag": int(k_tag),
            "core_actual": int(core_actual),
            "tag_actual": int(tag_actual),
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "fallback_reason": fallback_reason,
            "fallback_count": int(0 if fallback_reason == "none" else fallback_count),
            "cos_A_B": cosine(maps["A_q"], maps["B_generic"], eps=esp),
            "corr_D_B": pearson_corr(maps["D_signed"], maps["B_generic"], eps=esp),
            "D_entropy": entropy(maps["D_softmax"], eps=esp),
            "F_entropy": entropy(flow_maps.get("F", maps["D_softmax"]), eps=esp),
            "active_cells": active_cells,
            "max_cell_count": int(counts.max().item()) if int(counts.numel()) else 0,
            "micro_cluster": _micro_cluster_rate(final.detach().cpu().tolist(), rows=rows, cols=cols),
            "local_dup_mean": 0.0,
            "tag_overlap_core": int(len(core_set & set(tag_values))),
            "selected_D_mass": float(maps["D_softmax"][final].sum().item()),
            "selected_F_mass": float(flow_maps.get("F", maps["D_softmax"])[final].sum().item()),
            "selected_TAG_mass": float(_minmax(tag_score, eps=esp)[final].mean().item()) if int(final.numel()) else 0.0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "core_indices": sorted(core_set),
            "tag_indices": [int(x) for x in tag_values[:k_tag]],
        }
        return (final.long(), diag) if return_diagnostics else final.long()
    except Exception as exc:
        fallback_reason = f"exception:{type(exc).__name__}"
        fallback_score = image_attention.float()
        order = torch.argsort(fallback_score, descending=True, stable=True)[:keep]
        final = torch.sort(order.long()).values
        diag = {
            "selector_mode": "qdh_qflow_tag",
            "method_name": variant,
            "attn_source": "current_image_attention",
            "K_total": int(keep),
            "K_core": 0,
            "K_tag": 0,
            "core_actual": 0,
            "tag_actual": 0,
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "fallback_reason": fallback_reason,
            "fallback_count": int(final.numel()),
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "error": str(exc),
        }
        return (final.long(), diag) if return_diagnostics else final.long()


def qdh_log(diag: dict) -> None:
    print(
        "[QDH-QFLOW] "
        "selector_mode=qdh_qflow_tag "
        f"method_name={diag.get('method_name', 'qflow_holocore112_tag16')} "
        f"attn_source={diag.get('attn_source', 'current_image_attention')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_core={int(diag.get('K_core', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"core_actual={int(diag.get('core_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_k={int(diag.get('final_k', diag.get('final_tokens', 0)))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"cos_A_B={float(diag.get('cos_A_B', 0.0)):.4f} "
        f"corr_D_B={float(diag.get('corr_D_B', 0.0)):.4f} "
        f"D_entropy={float(diag.get('D_entropy', 0.0)):.4f} "
        f"F_entropy={float(diag.get('F_entropy', 0.0)):.4f} "
        f"active_cells={int(diag.get('active_cells', 0))} "
        f"max_cell_count={int(diag.get('max_cell_count', 0))} "
        f"micro_cluster={float(diag.get('micro_cluster', 0.0)):.4f} "
        f"selected_D_mass={float(diag.get('selected_D_mass', 0.0)):.4f} "
        f"selected_F_mass={float(diag.get('selected_F_mass', 0.0)):.4f} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )
