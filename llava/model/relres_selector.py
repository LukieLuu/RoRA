from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch

from llava.model.prf_selector import (
    _rank_norm,
    compute_debiased_attention,
    compute_holov_diversity,
)
from llava.model.qdh_selector import (
    _bound_round_quota,
    _cell_ids,
    _grid_shape,
    _micro_cluster_rate,
    _quota_topk,
    _repair_exact_k,
)


RELRES_TAG_ALIASES = {
    "static_relres_node_lam005_core112_tag16",
    "static_relres_node_lam010_core112_tag16",
    "static_relres_node_lam020_core112_tag16",
    "static_relres_quota_lam010_core112_tag16",
    "static_relres_signed_quota_lam010_core112_tag16",
    "static_absrelres_quota_lam010_core112_tag16",
}

_RELRES_PRIOR_CACHE: dict[tuple[str, str], dict[str, torch.Tensor]] = {}


def _as_float_tensor(values: Any, device: torch.device | None = None) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=device).flatten()


def _minmax(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = values.float().flatten()
    finite = torch.isfinite(x)
    if not bool(finite.any().item()):
        return torch.zeros_like(x)
    lo = x[finite].min()
    hi = x[finite].max()
    return (x - lo) / (hi - lo).clamp_min(float(eps))


def _default_prior_dir() -> Path:
    env = os.environ.get("RELRES_PRIOR_DIR") or os.environ.get("HOLOV_RELRES_PRIOR_DIR")
    if env:
        return Path(env)
    return Path("outputs") / "relres_calibration" / "llava-v1.5-7b" / "latest"


def _resolve_prior_dir(prior_dir: str | os.PathLike[str] | None) -> Path:
    path = Path(prior_dir) if prior_dir else _default_prior_dir()
    if path.name == "latest" and path.is_symlink():
        return path.resolve()
    return path


def load_relres_prior(prior_dir: str | os.PathLike[str] | None, device: torch.device) -> dict[str, torch.Tensor]:
    path = _resolve_prior_dir(prior_dir)
    key = (str(path.resolve() if path.exists() else path), str(device))
    if key in _RELRES_PRIOR_CACHE:
        return _RELRES_PRIOR_CACHE[key]
    tensors = path / "tensors"
    if not tensors.exists():
        raise FileNotFoundError(f"RelRes prior tensors not found: {tensors}")

    def load_one(name: str) -> torch.Tensor:
        item = torch.load(tensors / name, map_location="cpu")
        return _as_float_tensor(item, device=device)

    prior = {
        "B_generic": load_one("B_generic.pt"),
        "Pos_R_rel_obj_last": load_one("Pos_R_rel_obj_last.pt"),
        "Mean_R_rel_obj_last": load_one("Mean_R_rel_obj_last.pt"),
        "AbsMean_R_rel_obj_last": load_one("AbsMean_R_rel_obj_last.pt"),
    }
    _RELRES_PRIOR_CACHE[key] = prior
    return prior


def _parse_variant(alias: str) -> dict[str, Any]:
    name = str(alias or "static_relres_quota_lam010_core112_tag16").lower()
    cfg: dict[str, Any] = {
        "method": name,
        "kind": "quota",
        "lambda_prior": 0.10,
        "core": 112,
        "tag": 16,
        "q_min": 2,
        "q_max": 12,
        "diversity_weight": 0.30,
        "quota_diversity_weight": 0.50,
        "quota_prior": True,
        "prior_key": "Pos_R_rel_obj_last",
        "prior_type": "pos",
    }
    if name.startswith("static_relres_node"):
        cfg.update({"kind": "node", "quota_prior": False, "prior_key": "Pos_R_rel_obj_last", "prior_type": "pos"})
        if "lam005" in name:
            cfg["lambda_prior"] = 0.05
        elif "lam020" in name:
            cfg["lambda_prior"] = 0.20
        else:
            cfg["lambda_prior"] = 0.10
    elif name == "static_relres_signed_quota_lam010_core112_tag16":
        cfg.update({"kind": "quota_signed", "prior_key": "Mean_R_rel_obj_last", "prior_type": "signed"})
    elif name == "static_absrelres_quota_lam010_core112_tag16":
        cfg.update({"kind": "quota_abs", "prior_key": "AbsMean_R_rel_obj_last", "prior_type": "abs"})
    elif name != "static_relres_quota_lam010_core112_tag16":
        cfg["method"] = "static_relres_quota_lam010_core112_tag16"
    return cfg


def _cell_topmean(score: torch.Tensor, cell_id: torch.Tensor, top_m: int = 4) -> torch.Tensor:
    n_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) else 1
    out = torch.zeros(n_cells, device=score.device, dtype=torch.float32)
    for cell in range(n_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) == 0:
            continue
        take = min(int(top_m), int(ids.numel()))
        out[cell] = torch.topk(score[ids].float(), k=take).values.mean()
    return out


def _cell_mean(score: torch.Tensor, cell_id: torch.Tensor) -> torch.Tensor:
    n_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) else 1
    out = torch.zeros(n_cells, device=score.device, dtype=torch.float32)
    for cell in range(n_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()):
            out[cell] = score[ids].float().mean()
    return out


def _top_unselected(score: torch.Tensor, selected: set[int], count: int) -> list[int]:
    out: list[int] = []
    for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
        idx = int(idx)
        if idx in selected:
            continue
        selected.add(idx)
        out.append(idx)
        if len(out) >= int(count):
            break
    return out


def _tag_supplement(tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp):
    if tag_supplement_fn is None or int(k_tag) <= 0:
        return torch.empty(0, device=image_attention.device, dtype=torch.long), {}
    return tag_supplement_fn(image_token, image_attention, keep, rows, cols, core, k_tag, esp=esp)


def _repair_to_k(selected: torch.Tensor, keep: int, fallback_scores: torch.Tensor) -> torch.Tensor:
    selected, _ = _repair_exact_k(selected, fallback_scores, keep)
    return selected.long()


def relres_select_indices(
    image_token: torch.Tensor,
    image_attention: torch.Tensor,
    num_patches: int,
    new_image_token_num: int,
    *,
    prior_dir: str | os.PathLike[str] | None = None,
    variant: str = "static_relres_quota_lam010_core112_tag16",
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
        prior = load_relres_prior(prior_dir, device=device)
        B = prior["B_generic"][:n].to(device=device).float()
        R_raw = prior[str(cfg["prior_key"])][:n].to(device=device).float()
        if int(B.numel()) != n or int(R_raw.numel()) != n:
            raise ValueError(f"prior length mismatch: B={int(B.numel())} R={int(R_raw.numel())} n={n}")

        D_img = compute_debiased_attention(image_attention.float(), B, eps=1e-7)
        D_norm = _rank_norm(D_img)
        R_static = _minmax(R_raw, eps=esp)
        diversity = compute_holov_diversity(image_token.float(), crop_grid=(4, 4), eps=esp)
        cell_id = _cell_ids(n, rows, cols, root=4, device=device)

        k_core = max(0, min(int(cfg["core"]), keep))
        k_tag = max(0, min(int(cfg["tag"]), keep - k_core))
        lam = float(cfg["lambda_prior"])
        if str(cfg["kind"]) == "node":
            core_score = D_norm.float() + float(cfg["diversity_weight"]) * diversity.float() + lam * R_static.float()
            quota_score = _cell_topmean(core_score, cell_id)
        else:
            core_score = D_norm.float() + float(cfg["diversity_weight"]) * diversity.float()
            quota_score = (
                _cell_topmean(D_norm, cell_id)
                + float(cfg["quota_diversity_weight"]) * _cell_mean(diversity, cell_id)
                + lam * _cell_mean(R_static, cell_id)
            )

        quota = _bound_round_quota(quota_score, k_core, q_min=int(cfg["q_min"]), q_max=int(cfg["q_max"]))
        core = _quota_topk(core_score, cell_id, quota)
        core = _repair_to_k(core, k_core, core_score)

        tag_ids, tag_meta = _tag_supplement(
            tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp
        )
        core_set = {int(x) for x in core.detach().cpu().tolist()}
        used = set(core_set)
        tag_values: list[int] = []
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
            if not isinstance(fill_score, torch.Tensor) or int(fill_score.numel()) != n:
                fill_score = image_attention.float()
            tag_values.extend(_top_unselected(fill_score.to(device=device).float(), used, k_tag - len(tag_values)))

        final_values = sorted(core_set | set(tag_values))
        if len(final_values) < keep:
            final_values.extend(_top_unselected(core_score.float(), used, keep - len(final_values)))
        final = torch.tensor(sorted(set(final_values)), device=device, dtype=torch.long)
        final = _repair_to_k(final, keep, core_score)

        final_set = {int(x) for x in final.detach().cpu().tolist()}
        tag_set = set(tag_values)
        core_actual = len(core_set & final_set)
        tag_actual = len(tag_set & final_set)
        fallback_reason = "none"
        fallback_count = 0
        if int(final.numel()) != keep or core_actual != k_core or tag_actual != k_tag:
            fallback_reason = "exact_k_repair"
            fallback_count = 1

        counts = torch.bincount(cell_id[final.long()].long(), minlength=16).float() if int(final.numel()) else torch.zeros(16, device=device)
        diag = {
            "selector_mode": "relres_tag",
            "method_name": str(cfg["method"]),
            "variant_kind": str(cfg["kind"]),
            "prior_dir": str(_resolve_prior_dir(prior_dir)),
            "R_static_type": str(cfg["prior_type"]),
            "lambda": float(lam),
            "K_total": int(keep),
            "K_core": int(k_core),
            "K_tag": int(k_tag),
            "core_actual": int(core_actual),
            "tag_actual": int(tag_actual),
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "fallback_reason": fallback_reason,
            "fallback_count": int(fallback_count),
            "attention_source": "image_attention_or_holov_attention",
            "B_generic_path": str(_resolve_prior_dir(prior_dir) / "tensors" / "B_generic.pt"),
            "active_cells": int((counts > 0).sum().item()),
            "max_cell_count": int(counts.max().item()) if int(counts.numel()) else 0,
            "mean_cell_quota": float(quota.float().mean().item()) if int(quota.numel()) else 0.0,
            "selected_D_img_mass": float(D_norm[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "selected_R_static_mass": float(R_static[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "selected_diversity_mean": float(diversity[final.long()].mean().item()) if int(final.numel()) else 0.0,
            "micro_cluster": _micro_cluster_rate(final.detach().cpu().tolist(), rows=rows, cols=cols),
            "selector_ms": float((time.perf_counter() - started) * 1000.0),
            "selector_total_ms": float((time.perf_counter() - started) * 1000.0),
            "core_indices": sorted(core_set),
            "tag_indices": sorted(tag_set),
        }
        return (final.long(), diag) if return_diagnostics else final.long()
    except Exception as exc:
        score = image_attention.float().flatten()
        final = torch.argsort(score, descending=True, stable=True)[:keep]
        final = torch.sort(final.long()).values
        diag = {
            "selector_mode": "relres_tag",
            "method_name": str(cfg["method"]),
            "variant_kind": str(cfg["kind"]),
            "prior_dir": str(_resolve_prior_dir(prior_dir)),
            "R_static_type": str(cfg["prior_type"]),
            "lambda": float(cfg["lambda_prior"]),
            "K_total": int(keep),
            "K_core": 0,
            "K_tag": 0,
            "core_actual": 0,
            "tag_actual": 0,
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": 1,
            "selector_ms": float((time.perf_counter() - started) * 1000.0),
            "selector_total_ms": float((time.perf_counter() - started) * 1000.0),
        }
        return (final.long(), diag) if return_diagnostics else final.long()


def relres_log(diag: dict[str, Any]) -> None:
    print(
        "[RelRes-TAG] "
        "selector_mode=relres_tag "
        f"method_name={diag.get('method_name', 'static_relres_quota_lam010_core112_tag16')} "
        f"variant_kind={diag.get('variant_kind', 'quota')} "
        f"R_static_type={diag.get('R_static_type', 'pos')} "
        f"lambda={float(diag.get('lambda', 0.0)):.3f} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_core={int(diag.get('K_core', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"core_actual={int(diag.get('core_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_k={int(diag.get('final_k', diag.get('final_tokens', 0)))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"active_cells={int(diag.get('active_cells', 0))} "
        f"max_cell_count={int(diag.get('max_cell_count', 0))} "
        f"mean_cell_quota={float(diag.get('mean_cell_quota', 0.0)):.4f} "
        f"selected_D_img_mass={float(diag.get('selected_D_img_mass', 0.0)):.4f} "
        f"selected_R_static_mass={float(diag.get('selected_R_static_mass', 0.0)):.4f} "
        f"micro_cluster={float(diag.get('micro_cluster', 0.0)):.4f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def write_relres_diag_jsonl(path: str | os.PathLike[str], diag: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(diag, ensure_ascii=True, sort_keys=True) + "\n")
