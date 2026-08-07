from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from llava.model.qattn_hook import QATTN_QFLOW_ALIASES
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
from llava.model.qdh_selector import (
    _bound_round_quota,
    _cell_ids,
    _crop_mean_diversity,
    _grid_shape,
    _micro_cluster_rate,
    _minmax,
    _quota_topk,
    _repair_exact_k,
)


def _load_bias(generic_bias_path=None, generic_bias=None, device=None, eps: float = 1e-7):
    if generic_bias is not None:
        value = torch.as_tensor(generic_bias).float()
        if value.numel() != 576:
            raise ValueError(f"B_generic must contain 576 values, got {value.numel()}")
        value = value.reshape(-1)
        value = torch.clamp(value, min=float(eps))
        value = value / value.sum().clamp_min(float(eps))
        return value.to(device=device)
    return load_generic_bias(generic_bias_path, device=device, eps=eps)


def _choose_aq(qattn_context: dict, variant: str) -> torch.Tensor:
    if variant == "qattn_last_debias_holocore112_tag16":
        key = "A_last"
    else:
        key = "A_content"
    if key not in qattn_context:
        raise ValueError(f"qattn_context missing {key}")
    value = torch.as_tensor(qattn_context[key]).float().reshape(-1)
    if value.numel() != 576:
        raise ValueError(f"{key} must contain 576 visual values, got {value.numel()}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{key} contains NaN/Inf")
    value = torch.clamp(value, min=1e-7)
    return value / value.sum().clamp_min(1e-7)


def _tag_supplement(tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp):
    if tag_supplement_fn is None or int(k_tag) <= 0:
        return torch.empty(0, device=image_attention.device, dtype=torch.long), {}
    return tag_supplement_fn(image_token, image_attention, keep, rows, cols, core, k_tag, esp=esp)


def _quota_from_topmean(score: torch.Tensor, cell_id: torch.Tensor, total: int, top_m: int = 4) -> torch.Tensor:
    n_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) else 1
    cell_scores = torch.zeros(n_cells, device=score.device, dtype=torch.float32)
    for c in range(n_cells):
        idx = torch.where(cell_id == c)[0]
        if int(idx.numel()) == 0:
            continue
        vals = score[idx].float()
        k = min(int(top_m), int(vals.numel()))
        cell_scores[c] = torch.topk(vals, k=k).values.mean()
    return _bound_round_quota(cell_scores, total, q_min=1, q_max=36)


def _cell_capped_select(score: torch.Tensor, cell_id: torch.Tensor, target: int, cap: int) -> torch.Tensor:
    target = max(0, min(int(target), int(score.numel())))
    if target <= 0:
        return torch.empty(0, device=score.device, dtype=torch.long)
    n_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) else 1
    counts = torch.zeros(n_cells, device=score.device, dtype=torch.long)
    selected = []
    selected_set = set()
    for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
        if len(selected) >= target:
            break
        idx = int(idx)
        c = int(cell_id[idx].item())
        if int(counts[c].item()) >= int(cap):
            continue
        selected.append(idx)
        selected_set.add(idx)
        counts[c] += 1
    if len(selected) < target:
        for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
            if len(selected) >= target:
                break
            idx = int(idx)
            if idx in selected_set:
                continue
            selected.append(idx)
            selected_set.add(idx)
    return torch.tensor(sorted(selected[:target]), device=score.device, dtype=torch.long)


def _quota_topk_excluding(score: torch.Tensor, cell_id: torch.Tensor, quota: torch.Tensor, exclude: set[int]) -> torch.Tensor:
    chosen = []
    for c in range(int(quota.numel())):
        count = int(quota[c].item())
        if count <= 0:
            continue
        idx = torch.where(cell_id == c)[0]
        idx = torch.tensor([int(x) for x in idx.detach().cpu().tolist() if int(x) not in exclude], device=score.device, dtype=torch.long)
        if int(idx.numel()) == 0:
            continue
        k = min(count, int(idx.numel()))
        order = torch.argsort(score[idx].float(), descending=True, stable=True)[:k]
        chosen.extend(int(x) for x in idx[order].detach().cpu().tolist())
    return torch.tensor(sorted(set(chosen)), device=score.device, dtype=torch.long)


def _top_unselected(score: torch.Tensor, selected: set[int], count: int) -> list[int]:
    out = []
    for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
        idx = int(idx)
        if idx in selected:
            continue
        selected.add(idx)
        out.append(idx)
        if len(out) >= int(count):
            break
    return out


def _make_diag_failure(variant, keep, reason, started, source="qattn_unavailable"):
    return {
        "selector_mode": "qattn_qflow_tag",
        "method_name": variant,
        "attn_source": source,
        "K_total": int(keep),
        "K_core": 0,
        "K_tag": 0,
        "core_actual": 0,
        "tag_actual": 0,
        "final_k": int(keep),
        "final_tokens": int(keep),
        "fallback_reason": reason,
        "fallback_count": int(keep),
        "selector_ms": (time.perf_counter() - started) * 1000.0,
    }


def qattn_select_indices(
    image_token: torch.Tensor,
    image_attention: torch.Tensor,
    num_patches: int,
    keep: int,
    *,
    qattn_context: dict | None,
    generic_bias_path: str | Path | None = None,
    generic_bias: torch.Tensor | None = None,
    variant: str = "qattn_content_debias_holocore112_tag16",
    tag_supplement_fn=None,
    return_diagnostics: bool = False,
    esp: float = 1e-6,
    clip: float = 3.0,
    tau_heat: float = 1.0,
    flow_alpha: float = 0.20,
    heatmap_dir: str | Path | None = None,
    heatmap_limit: int = 0,
):
    del num_patches
    started = time.perf_counter()
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    variant = str(variant or "qattn_content_debias_holocore112_tag16").lower()
    if variant not in QATTN_QFLOW_ALIASES:
        variant = "qattn_content_debias_holocore112_tag16"

    def fallback(reason, source="qattn_unavailable"):
        selected = torch.argsort(image_attention.float(), descending=True, stable=True)[:keep]
        selected = torch.sort(selected.long()).values
        diag = _make_diag_failure(variant, keep, reason, started, source=source)
        return (selected, diag) if return_diagnostics else selected

    try:
        if qattn_context is None:
            return fallback("qattn_context_missing")
        if str(qattn_context.get("attn_source", "")) != "language_q_to_visual":
            return fallback("qattn_context_not_language", source=str(qattn_context.get("attn_source", "qattn_unavailable")))
        if n != 576:
            return fallback(f"unsupported_visual_tokens_{n}", source="language_q_to_visual")

        b_generic = _load_bias(generic_bias_path=generic_bias_path, generic_bias=generic_bias, device=device, eps=esp)
        aq = _choose_aq(qattn_context, variant).to(device=device)
        maps = compute_qdebias_heatmap(aq, b_generic, eps=esp, clip=clip)
        rows, cols = _grid_shape(n)
        cell_id = _cell_ids(n, rows, cols, root=4, device=device)
        diversity = _crop_mean_diversity(image_token.float(), cell_id, eps=esp)
        raw_attn = _minmax(image_attention.float().clamp_min(0.0), eps=esp)
        mix = _minmax(0.50 * raw_attn + 0.50 * maps["D_minmax"], eps=esp)

        transition = None
        flow_maps = {}
        flow_minmax = maps["D_minmax"]
        needs_flow = variant in {
            "qattn_flow1_a020_holocore112_tag16",
            "qattn_flow_quotaonly_holocore112_tag16",
            "qattn_pivot64_flow48_tag16",
        }
        if needs_flow:
            transition = build_local_transition(image_token.float(), rows=rows, cols=cols, eps=esp, self_loop=0.0)
            flow_maps = compute_qflow_heatmap(
                maps["D_signed"], transition, tau_heat=tau_heat, alpha=flow_alpha, beta=0.0, eps=esp
            )
            flow_minmax = flow_maps["F_minmax"]

        k_core = min(112, keep)
        k_tag = max(0, min(16, keep - k_core))
        fallback_count = 0
        fallback_reason = "none"

        if variant == "qattn_mix_lam050_holocore112_tag16":
            token_score = diversity + mix
            quota_source = token_score
            core = _quota_topk(token_score, cell_id, _quota_from_topmean(quota_source, cell_id, k_core))
        elif variant == "qattn_flow1_a020_holocore112_tag16":
            token_score = diversity + flow_minmax
            quota_source = token_score
            core = _quota_topk(token_score, cell_id, _quota_from_topmean(quota_source, cell_id, k_core))
        elif variant == "qattn_flow_quotaonly_holocore112_tag16":
            token_score = diversity + mix
            quota_source = flow_minmax
            core = _quota_topk(token_score, cell_id, _quota_from_topmean(quota_source, cell_id, k_core))
        elif variant == "qattn_pivot64_flow48_tag16":
            pivot_score = mix
            flow_score = flow_minmax
            pivots = _cell_capped_select(pivot_score, cell_id, target=min(64, k_core), cap=6)
            pivot_set = {int(x) for x in pivots.detach().cpu().tolist()}
            flow_quota = _quota_from_topmean(flow_score, cell_id, max(0, k_core - int(pivots.numel())))
            flow = _quota_topk_excluding(flow_score, cell_id, flow_quota, pivot_set)
            core = torch.unique(torch.cat([pivots.long(), flow.long()]), sorted=True)
            token_score = _minmax(0.50 * pivot_score + 0.50 * flow_score, eps=esp)
            core, repair_count = _repair_exact_k(core, token_score, k_core)
            fallback_count += int(repair_count)
            fallback_reason = "none"
        else:
            token_score = diversity + maps["D_minmax"]
            quota_source = token_score
            core = _quota_topk(token_score, cell_id, _quota_from_topmean(quota_source, cell_id, k_core))

        if variant != "qattn_pivot64_flow48_tag16":
            core, repair_count = _repair_exact_k(core, token_score, k_core)
            fallback_count += int(repair_count)
            if repair_count and fallback_reason == "none":
                fallback_reason = "core_repair"

        tag_ids, tag_meta = _tag_supplement(
            tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp
        )
        core_set = {int(x) for x in core.detach().cpu().tolist()}
        used = set(core_set)
        tag_values = []
        for idx in tag_ids.detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            used.add(idx)
            tag_values.append(idx)
            if len(tag_values) >= k_tag:
                break
        if len(tag_values) < k_tag:
            fill_score = tag_meta.get("tag_score", image_attention.float()) if isinstance(tag_meta, dict) else image_attention.float()
            tag_values.extend(_top_unselected(fill_score.float(), used, k_tag - len(tag_values)))

        final_values = sorted(core_set | set(tag_values))
        if len(final_values) < keep:
            final_values.extend(_top_unselected(token_score.float(), used, keep - len(final_values)))
        final = torch.tensor(sorted(set(final_values))[:keep], device=device, dtype=torch.long)
        if int(final.numel()) != keep:
            final, repair_count = _repair_exact_k(final, token_score.float(), keep)
            fallback_count += int(repair_count)
        final_set = {int(x) for x in final.detach().cpu().tolist()}
        core_actual = len(core_set & final_set)
        tag_actual = len(set(tag_values) & final_set)
        if int(final.numel()) == keep and core_actual == k_core and tag_actual == k_tag:
            fallback_reason = "none"
            fallback_count = 0

        counter = stable_counter()
        maybe_save_heatmap_artifacts(
            heatmap_dir,
            variant,
            counter,
            {
                "A_q": maps["A_q"],
                "A_image": raw_attn,
                "D_q_signed": maps["D_signed"],
                "D_q_pos": maps["D_pos"],
                "F_q": flow_maps.get("F", maps["D_softmax"]),
                "CoreScore": _minmax(token_score, eps=esp),
            },
            limit=heatmap_limit,
        )

        counts = torch.bincount(cell_id[final].long(), minlength=16).float()
        flow_prob = flow_maps.get("F", maps["D_softmax"])
        top_d = set(int(x) for x in torch.topk(maps["D_softmax"], k=32).indices.detach().cpu().tolist())
        top_f = set(int(x) for x in torch.topk(flow_prob, k=32).indices.detach().cpu().tolist())
        diag = {
            "selector_mode": "qattn_qflow_tag",
            "method_name": variant,
            "attn_source": "language_q_to_visual",
            "attn_layer": int(qattn_context.get("attn_layer", -1)),
            "attn_heads": int(qattn_context.get("attn_heads", 0)),
            "visual_start": int(qattn_context.get("visual_start", -1)),
            "visual_end": int(qattn_context.get("visual_end", -1)),
            "question_start": int(qattn_context.get("question_start", -1)),
            "question_end": int(qattn_context.get("question_end", -1)),
            "num_visual_tokens": int(qattn_context.get("num_visual_tokens", 0)),
            "num_question_tokens": int(qattn_context.get("num_question_tokens", 0)),
            "A_t2v_shape": qattn_context.get("A_t2v_shape", []),
            "A_q_last_sum": float(qattn_context.get("A_q_last_sum", 0.0)),
            "A_q_content_sum": float(qattn_context.get("A_q_content_sum", 0.0)),
            "content_filter": str(qattn_context.get("content_filter", "")),
            "attention_hook_ms": float(qattn_context.get("attention_hook_ms", 0.0)),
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
            "F_entropy": entropy(flow_prob, eps=esp),
            "top32_overlap_D_F": float(len(top_d & top_f)) / 32.0,
            "selected_D_mass": float(maps["D_softmax"][final].sum().item()),
            "selected_F_mass": float(flow_prob[final].sum().item()),
            "selected_rawA_mass": float(maps["A_q"][final].sum().item()),
            "active_cells": int((counts > 0).sum().item()),
            "max_cell_count": int(counts.max().item()) if int(counts.numel()) else 0,
            "micro_cluster": _micro_cluster_rate(final.detach().cpu().tolist(), rows=rows, cols=cols),
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "core_indices": sorted(core_set),
            "tag_indices": [int(x) for x in tag_values[:k_tag]],
        }
        return (final.long(), diag) if return_diagnostics else final.long()
    except Exception as exc:
        return fallback(f"exception:{type(exc).__name__}", source="language_q_to_visual")


def qattn_log(diag: dict) -> None:
    print(
        "[QATTN-QFLOW] "
        "selector_mode=qattn_qflow_tag "
        f"method_name={diag.get('method_name', 'qattn_content_debias_holocore112_tag16')} "
        f"attn_source={diag.get('attn_source', 'qattn_unavailable')} "
        f"attn_layer={int(diag.get('attn_layer', -1))} "
        f"num_visual_tokens={int(diag.get('num_visual_tokens', 0))} "
        f"num_question_tokens={int(diag.get('num_question_tokens', 0))} "
        f"A_t2v_shape={diag.get('A_t2v_shape', [])} "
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
        f"top32_overlap_D_F={float(diag.get('top32_overlap_D_F', 0.0)):.4f} "
        f"selected_D_mass={float(diag.get('selected_D_mass', 0.0)):.4f} "
        f"selected_F_mass={float(diag.get('selected_F_mass', 0.0)):.4f} "
        f"selected_rawA_mass={float(diag.get('selected_rawA_mass', 0.0)):.4f} "
        f"active_cells={int(diag.get('active_cells', 0))} "
        f"max_cell_count={int(diag.get('max_cell_count', 0))} "
        f"micro_cluster={float(diag.get('micro_cluster', 0.0)):.4f} "
        f"attention_hook_ms={float(diag.get('attention_hook_ms', 0.0)):.3f} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )
