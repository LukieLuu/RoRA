from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import torch

from llava.model.prf_selector import _grid_shape as _prf_grid_shape
from llava.model.prf_selector import _minmax as _prf_minmax
from llava.model.prf_selector import _rank_norm, compute_holov_diversity
from llava.model.qdh_selector import _grid_shape, _micro_cluster_rate, _repair_exact_k


RELOBJ_RATIO_ALIASES = {
    "relobj_ratio_fixedcrop_balanced_core112_tag16",
    "relobj_ratio_fixedcrop_relheavy_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_core112_tag16",
    "relobj_ratio_fixedcrop_relonly_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_lam020_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_lam050_core112_tag16",
    "debiasonly_crop8_core112_tag16",
    "objonly_l002_crop8_core40_tag24",
    "objonly_l002_crop8_core48_tag16",
    "objonly_l002_crop8_core52_tag12",
    "objonly_l002_crop8_core56_tag8",
    "objonly_l002_crop8_core112_tag16",
    "objonly_l002_crop8_core144_tag48",
    "objonly_l002_crop8_core160_tag32",
    "objonly_l002_crop8_core168_tag24",
    "objonly_l002_crop8_core176_tag16",
    "objonly_l005_crop8_core48_tag16",
    "objonly_l005_crop8_core160_tag32",
    "objonly_l005_crop8_core168_tag24",
    "objonly_l005_crop8_core112_tag16",
    "objonly_l002_crop12_core56_tag8",
    "objonly_l002_crop12_core168_tag24",
    "objonly_l002_crop12_core112_tag16",
    "objonly_l005_crop12_core56_tag8",
    "objonly_l005_crop12_core168_tag24",
    "objonly_l005_crop12_core112_tag16",
    "relobj_v1_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v1_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v1_k192_objonly_l002_crop8_core176_tag16",
    "objtag_v1_t1_k192_l002_crop8_core168_tag24_default",
    "objtag_v1_t2_k192_l002_crop8_core168_tag24_ocrplus",
    "objtag_v1_t3_k192_l002_crop8_core160_tag32_ocrplus",
    "objtag_v1_t4_k192_l003_crop8_core168_tag24_default",
    "objtag_v1_t5_k192_l003_crop8_core168_tag24_ocrplus",
    "objtag_v1_t6_k128_l002_crop8_core104_tag24_ocrplus",
    "objtag_v1_t7_k128_l003_crop8_core104_tag24_default",
    "objtag_v1_t8_k64_l003_crop12_core52_tag12_ocrplus",
    "relobj_v2_fast_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v2_fast_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v2_fast_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v3_masked_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v3_masked_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v3_masked_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v4_shared_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v4_shared_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v4_shared_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v5_parallel_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v5_parallel_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v5_parallel_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v6_speedcore_k64_objonly_l005_crop12_core64_tag0",
    "relobj_v6_speedcore_k128_objonly_l002_crop8_core128_tag0",
    "relobj_v6_speedcore_k192_objonly_l002_crop8_core192_tag0",
    "relobj_v7_speedceil_topk_k64",
    "relobj_v7_speedceil_topk_k128",
    "relobj_v7_speedceil_topk_k192",
    "relobj_v8_lighttag_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v8_lighttag_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v8_lighttag_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v9_scoretag_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v9_scoretag_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v9_scoretag_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v10_scoreceil_topk_k64_objonly_l005",
    "relobj_v10_scoreceil_topk_k128_objonly_l002",
    "relobj_v10_scoreceil_topk_k192_objonly_l002",
    "relobj_ratio_fixedcrop_objonly_lam100_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_lam150_core112_tag16",
    "relobj_ratio_fixedcrop_relonly_lam020_core112_tag16",
    "relobj_ratio_fixedcrop_balanced_lam020_core112_tag16",
    "relobj_ratio_globalnms_balanced_core112_tag16",
    "relobj_ratio_globalnms_relheavy_core112_tag16",
    "relobj_ratio_pool160_balanced_core112_tag16",
    "relobj_ratio_pool192_balanced_core112_tag16",
    "relobj_ratio_pool160_relheavy_core112_tag16",
    "relobj_ratio_pool192_relheavy_core112_tag16",
    "relobj_ratio_holopool160_balanced_core112_tag16",
    "relobj_ratio_holopool192_balanced_core112_tag16",
    "relobj_ratio_holopool224_balanced_core112_tag16",
    "relobj_ratio_holopool192_relheavy_core112_tag16",
    "relobj_ratio_holopool192_objonly_core112_tag16",
    "relobj_ratio_holopool192_relonly_core112_tag16",
    "holopool192_shrink_by_holovscore_core112_tag16",
    "holopool192_shrink_by_rawattention_core112_tag16",
}

_RELOBJ_PRIOR_CACHE: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
_RELOBJ_CELL_LAYOUT_CACHE: dict[
    tuple[int, int, int, int, str], tuple[torch.Tensor, tuple[torch.Tensor, ...]]
] = {}
_RELOBJ_EYE_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_RELOBJ_TAG_EXECUTOR: ThreadPoolExecutor | None = None


def _relobj_tag_executor() -> ThreadPoolExecutor:
    global _RELOBJ_TAG_EXECUTOR
    if _RELOBJ_TAG_EXECUTOR is None:
        _RELOBJ_TAG_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relobj-tag")
    return _RELOBJ_TAG_EXECUTOR


def _default_prior_dir() -> Path:
    env = os.environ.get("RELOBJ_PRIOR_DIR") or os.environ.get("HOLOV_RELOBJ_PRIOR_DIR")
    if env:
        return Path(env)
    return Path("outputs") / "relobj_calibration" / "llava-v1.5-7b" / "latest"


def _resolve_prior_dir(prior_dir: str | os.PathLike[str] | None) -> Path:
    path = Path(prior_dir) if prior_dir else _default_prior_dir()
    if path.name == "latest" and path.is_symlink():
        return path.resolve()
    return path


def _as_float_tensor(values: Any, device: torch.device | None = None) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=device).flatten()


def _zscore(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = values.float().flatten()
    finite = torch.isfinite(x)
    if not bool(finite.any().item()):
        return torch.zeros_like(x)
    mean = x[finite].mean()
    std = x[finite].std(unbiased=False).clamp_min(float(eps))
    return torch.where(finite, (x - mean) / std, torch.zeros_like(x))


def _corr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    x = a.float().flatten()
    y = b.float().flatten()
    if int(x.numel()) == 0 or int(x.numel()) != int(y.numel()):
        return 0.0
    finite = torch.isfinite(x) & torch.isfinite(y)
    if not bool(finite.any().item()):
        return 0.0
    x = x[finite] - x[finite].mean()
    y = y[finite] - y[finite].mean()
    denom = (x.norm() * y.norm()).clamp_min(float(eps))
    return float((x @ y / denom).item())


def robust_norm_ratio(ratio: torch.Tensor, clip_q: float = 0.995, eps: float = 1e-6) -> torch.Tensor:
    r = ratio.float().flatten()
    r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if int(r.numel()) == 0:
        return r
    hi = torch.quantile(r, float(clip_q))
    r = torch.clamp(r, min=0.0, max=float(hi.item()))
    return _zscore(r, eps=float(eps)).clamp(-3.0, 3.0)


def load_relobj_prior(prior_dir: str | os.PathLike[str] | None, device: torch.device) -> dict[str, torch.Tensor]:
    path = _resolve_prior_dir(prior_dir)
    key = (str(path.resolve() if path.exists() else path), str(device))
    if key in _RELOBJ_PRIOR_CACHE:
        return _RELOBJ_PRIOR_CACHE[key]
    tensors = path / "tensors"
    if not tensors.exists():
        raise FileNotFoundError(f"RelObj prior tensors not found: {tensors}")

    def load_one(name: str) -> torch.Tensor:
        return _as_float_tensor(torch.load(tensors / name, map_location="cpu"), device=device)

    prior = {
        "B_generic": load_one("B_generic.pt"),
        "P_obj_ratio_z": load_one("P_obj_ratio_z.pt"),
        "P_rel_ratio_z": load_one("P_rel_ratio_z.pt"),
    }
    _RELOBJ_PRIOR_CACHE[key] = prior
    return prior


def _cell_layout(
    n: int,
    rows: int,
    cols: int,
    *,
    root: int,
    device: torch.device | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    grid = int(root)
    key = (int(n), int(rows), int(cols), grid, str(device))
    cached = _RELOBJ_CELL_LAYOUT_CACHE.get(key)
    if cached is not None:
        return cached

    idx = torch.arange(int(n), device=device, dtype=torch.long)
    r = idx // max(1, int(cols))
    c = idx % max(1, int(cols))
    rb = torch.clamp((r * grid) // max(1, int(rows)), max=grid - 1)
    cb = torch.clamp((c * grid) // max(1, int(cols)), max=grid - 1)
    cell_id = (rb * grid + cb).long()
    members = tuple(torch.nonzero(cell_id == cell, as_tuple=False).view(-1) for cell in range(max(1, grid * grid)))
    _RELOBJ_CELL_LAYOUT_CACHE[key] = (cell_id, members)
    return cell_id, members


def _cached_eye(size: int, device: torch.device) -> torch.Tensor:
    key = (int(size), str(device))
    cached = _RELOBJ_EYE_CACHE.get(key)
    if cached is not None:
        return cached
    eye = torch.eye(int(size), device=device, dtype=torch.bool)
    _RELOBJ_EYE_CACHE[key] = eye
    return eye


def _compute_holov_diversity_cached(
    hidden_states: torch.Tensor,
    crop_grid: tuple[int, int] = (4, 4),
    eps: float = 1e-6,
) -> torch.Tensor:
    if int(crop_grid[0]) != int(crop_grid[1]):
        return compute_holov_diversity(hidden_states, crop_grid=crop_grid, eps=eps)
    token = hidden_states.float()
    n = int(token.shape[0])
    rows, cols = _prf_grid_shape(n)
    cell_id, cell_members = _cell_layout(n, rows, cols, root=int(crop_grid[0]), device=token.device)
    del cell_id
    z = token / token.norm(dim=-1, keepdim=True).clamp_min(float(eps))
    out = torch.zeros(n, device=token.device, dtype=torch.float32)
    for cell in range(int(crop_grid[0]) * int(crop_grid[1])):
        ids = cell_members[cell]
        if int(ids.numel()) <= 1:
            continue
        local = z[ids]
        sim = local @ local.t()
        sim = sim.masked_fill(_cached_eye(int(ids.numel()), token.device), 0.0)
        mean = sim.sum(dim=-1) / float(max(1, int(ids.numel()) - 1))
        var = ((sim - mean[:, None]) ** 2).sum(dim=-1) / float(max(1, int(ids.numel()) - 1))
        out[ids] = var
    return _prf_minmax(out, eps=eps)


def _compute_holov_diversity_batched4_with_parts(hidden_states: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token = hidden_states.float()
    n = int(token.shape[0])
    rows, cols = _prf_grid_shape(n)
    cell_id, cell_members = _cell_layout(n, rows, cols, root=4, device=token.device)
    del cell_id
    if len(cell_members) != 16:
        norm_raw = token.norm(dim=-1)
        z = token / norm_raw.unsqueeze(-1).clamp_min(float(eps))
        return _compute_holov_diversity_cached(token, crop_grid=(4, 4), eps=eps), norm_raw, z
    lengths = [int(ids.numel()) for ids in cell_members]
    if not lengths or min(lengths) <= 1 or min(lengths) != max(lengths):
        norm_raw = token.norm(dim=-1)
        z = token / norm_raw.unsqueeze(-1).clamp_min(float(eps))
        return _compute_holov_diversity_cached(token, crop_grid=(4, 4), eps=eps), norm_raw, z
    member_matrix = torch.stack([ids.long() for ids in cell_members], dim=0)
    norm_raw = token.norm(dim=-1)
    z = token / norm_raw.unsqueeze(-1).clamp_min(float(eps))
    local = z[member_matrix]
    sim = torch.bmm(local, local.transpose(1, 2))
    eye = _cached_eye(int(sim.shape[-1]), token.device).view(1, int(sim.shape[-1]), int(sim.shape[-1]))
    sim = sim.masked_fill(eye, 0.0)
    denom = float(max(1, int(sim.shape[-1]) - 1))
    mean = sim.sum(dim=-1) / denom
    var = ((sim - mean.unsqueeze(-1)) ** 2).sum(dim=-1) / denom
    out = torch.empty(n, device=token.device, dtype=torch.float32)
    out[member_matrix.reshape(-1)] = var.reshape(-1)
    return _prf_minmax(out, eps=eps), norm_raw, z


def _compute_holov_diversity_batched4(hidden_states: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    diversity, _norm_raw, _z = _compute_holov_diversity_batched4_with_parts(hidden_states, eps=eps)
    return diversity


def _parse_variant(alias: str) -> dict[str, Any]:
    name = str(alias or "relobj_ratio_holopool192_balanced_core112_tag16").lower()
    cfg: dict[str, Any] = {
        "method": name,
        "selection_mode": "fixedcrop",
        "score_mode": "balanced",
        "pool_type": "none",
        "pool_k": 0,
        "lambda_obj": 0.05,
        "lambda_rel": 0.05,
        "crop_grid": 4,
        "core": 112,
        "tag": 16,
        "tag_profile": "default",
        "tag_detail_scale": 1.0,
        "nms_radius": 1,
        "cell_cap": 12,
    }
    if name == "relobj_ratio_fixedcrop_objonly_lam020_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0})
    elif name == "relobj_ratio_fixedcrop_objonly_lam050_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0})
    elif name == "debiasonly_crop8_core112_tag16":
        cfg.update({"score_mode": "debiasonly", "lambda_obj": 0.0, "lambda_rel": 0.0, "crop_grid": 8})
    elif name == "objonly_l002_crop8_core40_tag24":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 40, "tag": 24})
    elif name == "objonly_l002_crop8_core48_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 48, "tag": 16})
    elif name == "objonly_l002_crop8_core52_tag12":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 52, "tag": 12})
    elif name == "objonly_l002_crop8_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 56, "tag": 8})
    elif name == "objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8})
    elif name == "objonly_l002_crop8_core144_tag48":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 144, "tag": 48})
    elif name == "objonly_l002_crop8_core160_tag32":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 160, "tag": 32})
    elif name == "objonly_l002_crop8_core168_tag24":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 168, "tag": 24})
    elif name == "objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16})
    elif name == "objonly_l005_crop8_core48_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 8, "core": 48, "tag": 16})
    elif name == "objonly_l005_crop8_core160_tag32":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 8, "core": 160, "tag": 32})
    elif name == "objonly_l005_crop8_core168_tag24":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 8, "core": 168, "tag": 24})
    elif name == "objonly_l005_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 8})
    elif name == "objonly_l002_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8})
    elif name == "objonly_l002_crop12_core168_tag24":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 12, "core": 168, "tag": 24})
    elif name == "objonly_l002_crop12_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 12})
    elif name == "objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8})
    elif name == "objonly_l005_crop12_core168_tag24":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 168, "tag": 24})
    elif name == "objonly_l005_crop12_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12})
    elif name == "relobj_v1_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8})
    elif name == "relobj_v1_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8})
    elif name == "relobj_v1_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16})
    elif name == "objtag_v1_t1_k192_l002_crop8_core168_tag24_default":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 168, "tag": 24})
    elif name == "objtag_v1_t2_k192_l002_crop8_core168_tag24_ocrplus":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 168, "tag": 24, "tag_profile": "ocrplus", "tag_detail_scale": 1.25})
    elif name == "objtag_v1_t3_k192_l002_crop8_core160_tag32_ocrplus":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 160, "tag": 32, "tag_profile": "ocrplus", "tag_detail_scale": 1.25})
    elif name == "objtag_v1_t4_k192_l003_crop8_core168_tag24_default":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.030, "lambda_rel": 0.0, "crop_grid": 8, "core": 168, "tag": 24})
    elif name == "objtag_v1_t5_k192_l003_crop8_core168_tag24_ocrplus":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.030, "lambda_rel": 0.0, "crop_grid": 8, "core": 168, "tag": 24, "tag_profile": "ocrplus", "tag_detail_scale": 1.25})
    elif name == "objtag_v1_t6_k128_l002_crop8_core104_tag24_ocrplus":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 104, "tag": 24, "tag_profile": "ocrplus", "tag_detail_scale": 1.25})
    elif name == "objtag_v1_t7_k128_l003_crop8_core104_tag24_default":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.030, "lambda_rel": 0.0, "crop_grid": 8, "core": 104, "tag": 24})
    elif name == "objtag_v1_t8_k64_l003_crop12_core52_tag12_ocrplus":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.030, "lambda_rel": 0.0, "crop_grid": 12, "core": 52, "tag": 12, "tag_profile": "ocrplus", "tag_detail_scale": 1.25})
    elif name == "relobj_v2_fast_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8, "fast_version": "v2"})
    elif name == "relobj_v2_fast_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "fast_version": "v2"})
    elif name == "relobj_v2_fast_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16, "fast_version": "v2"})
    elif name == "relobj_v3_masked_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8, "fast_version": "v2"})
    elif name == "relobj_v3_masked_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "fast_version": "v2"})
    elif name == "relobj_v3_masked_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16, "fast_version": "v2"})
    elif name == "relobj_v4_shared_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8, "fast_version": "v4_shared"})
    elif name == "relobj_v4_shared_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "fast_version": "v4_shared"})
    elif name == "relobj_v4_shared_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16, "fast_version": "v4_shared"})
    elif name == "relobj_v5_parallel_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8, "fast_version": "v2"})
    elif name == "relobj_v5_parallel_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "fast_version": "v2"})
    elif name == "relobj_v5_parallel_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16, "fast_version": "v2"})
    elif name == "relobj_v6_speedcore_k64_objonly_l005_crop12_core64_tag0":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 64, "tag": 0, "fast_version": "v6_scoreonly"})
    elif name == "relobj_v6_speedcore_k128_objonly_l002_crop8_core128_tag0":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 128, "tag": 0, "fast_version": "v6_scoreonly"})
    elif name == "relobj_v6_speedcore_k192_objonly_l002_crop8_core192_tag0":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 192, "tag": 0, "fast_version": "v6_scoreonly"})
    elif name == "relobj_v7_speedceil_topk_k64":
        cfg.update({"score_mode": "attention_topk", "lambda_obj": 0.0, "lambda_rel": 0.0, "crop_grid": 1, "core": 64, "tag": 0, "fast_version": "v7_topk"})
    elif name == "relobj_v7_speedceil_topk_k128":
        cfg.update({"score_mode": "attention_topk", "lambda_obj": 0.0, "lambda_rel": 0.0, "crop_grid": 1, "core": 128, "tag": 0, "fast_version": "v7_topk"})
    elif name == "relobj_v7_speedceil_topk_k192":
        cfg.update({"score_mode": "attention_topk", "lambda_obj": 0.0, "lambda_rel": 0.0, "crop_grid": 1, "core": 192, "tag": 0, "fast_version": "v7_topk"})
    elif name == "relobj_v8_lighttag_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8, "fast_version": "v8_lighttag"})
    elif name == "relobj_v8_lighttag_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 112, "tag": 16, "fast_version": "v8_lighttag"})
    elif name == "relobj_v8_lighttag_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16, "fast_version": "v8_lighttag"})
    elif name == "relobj_v9_scoretag_k64_objonly_l005_crop12_core56_tag8":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 12, "core": 56, "tag": 8, "fast_version": "v9_scoretag"})
    elif name == "relobj_v9_scoretag_k128_objonly_l002_crop8_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 112, "tag": 16, "fast_version": "v9_scoretag"})
    elif name == "relobj_v9_scoretag_k192_objonly_l002_crop8_core176_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 8, "core": 176, "tag": 16, "fast_version": "v9_scoretag"})
    elif name == "relobj_v10_scoreceil_topk_k64_objonly_l005":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.050, "lambda_rel": 0.0, "crop_grid": 1, "core": 64, "tag": 0, "fast_version": "v10_scoreceil"})
    elif name == "relobj_v10_scoreceil_topk_k128_objonly_l002":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 1, "core": 128, "tag": 0, "fast_version": "v10_scoreceil"})
    elif name == "relobj_v10_scoreceil_topk_k192_objonly_l002":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.020, "lambda_rel": 0.0, "crop_grid": 1, "core": 192, "tag": 0, "fast_version": "v10_scoreceil"})
    elif name == "relobj_ratio_fixedcrop_objonly_lam100_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.100, "lambda_rel": 0.0})
    elif name == "relobj_ratio_fixedcrop_objonly_lam150_core112_tag16":
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.150, "lambda_rel": 0.0})
    elif name == "relobj_ratio_fixedcrop_relonly_lam020_core112_tag16":
        cfg.update({"score_mode": "relonly", "lambda_obj": 0.0, "lambda_rel": 0.020})
    elif name == "relobj_ratio_fixedcrop_balanced_lam020_core112_tag16":
        cfg.update({"score_mode": "balanced_lam020", "lambda_obj": 0.020, "lambda_rel": 0.020})
    elif "relheavy" in name:
        cfg.update({"score_mode": "relheavy", "lambda_obj": 0.05, "lambda_rel": 0.15})
    elif "objonly" in name:
        cfg.update({"score_mode": "objonly", "lambda_obj": 0.10, "lambda_rel": 0.0})
    elif "relonly" in name:
        cfg.update({"score_mode": "relonly", "lambda_obj": 0.0, "lambda_rel": 0.10})
    elif name.startswith("holopool192_shrink_by_holovscore"):
        cfg.update({"score_mode": "holovscore", "lambda_obj": 0.0, "lambda_rel": 0.0})
    elif name.startswith("holopool192_shrink_by_rawattention"):
        cfg.update({"score_mode": "rawattention", "lambda_obj": 0.0, "lambda_rel": 0.0})

    if "globalnms" in name:
        cfg["selection_mode"] = "globalnms"
    elif "pool160" in name:
        cfg.update({"selection_mode": "poolshrink", "pool_type": "relobj", "pool_k": 160})
    elif "pool192" in name and "holopool" not in name:
        cfg.update({"selection_mode": "poolshrink", "pool_type": "relobj", "pool_k": 192})
    elif "holopool160" in name:
        cfg.update({"selection_mode": "holopoolshrink", "pool_type": "holov", "pool_k": 160})
    elif "holopool224" in name:
        cfg.update({"selection_mode": "holopoolshrink", "pool_type": "holov", "pool_k": 224})
    elif "holopool192" in name:
        cfg.update({"selection_mode": "holopoolshrink", "pool_type": "holov", "pool_k": 192})
    return cfg


def _normalize_attention(attn: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    a = attn.float().flatten().clamp_min(0.0)
    return a / a.sum().clamp_min(float(eps))


def _relobj_score(
    image_attention: torch.Tensor,
    B_generic: torch.Tensor,
    P_obj: torch.Tensor,
    P_rel: torch.Tensor,
    cfg: dict[str, Any],
    *,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    A = _normalize_attention(image_attention, eps=eps)
    B = _normalize_attention(B_generic.to(device=A.device), eps=eps)
    D_img = robust_norm_ratio(A / B.clamp_min(float(eps)), eps=float(eps))
    mode = str(cfg.get("score_mode", "balanced"))
    if mode == "rawattention":
        S = _zscore(A)
    elif mode == "holovscore":
        S = _zscore(A)
    else:
        S = D_img + float(cfg.get("lambda_obj", 0.0)) * P_obj.float() + float(cfg.get("lambda_rel", 0.0)) * P_rel.float()
    return _zscore(S).clamp(-3.0, 3.0), D_img


def _cell_topk(score: torch.Tensor, k_per_cell: int, cell_id: torch.Tensor, n_cells: int = 16) -> torch.Tensor:
    selected = []
    for cell in range(n_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) == 0:
            continue
        take = min(int(k_per_cell), int(ids.numel()))
        selected.extend(int(x) for x in ids[torch.argsort(score[ids].float(), descending=True, stable=True)[:take]].detach().cpu().tolist())
    return torch.tensor(sorted(set(selected)), device=score.device, dtype=torch.long)


def _quota_histogram(quota: torch.Tensor) -> str:
    q = quota.long().flatten().detach().cpu()
    if int(q.numel()) == 0:
        return ""
    values, counts = torch.unique(q, sorted=True, return_counts=True)
    return ",".join(f"{int(v)}:{int(c)}" for v, c in zip(values.tolist(), counts.tolist()))


def _cell_score_for_quota(
    score: torch.Tensor,
    cell_id: torch.Tensor,
    n_cells: int,
    mode: str,
    cell_members: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    out = torch.full((int(n_cells),), -float("inf"), device=score.device, dtype=torch.float32)
    for cell in range(int(n_cells)):
        ids = cell_members[cell] if cell_members is not None else torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) == 0:
            continue
        vals = score[ids].float()
        if mode == "top2_mean":
            k = min(2, int(vals.numel()))
            out[cell] = vals[torch.argsort(vals, descending=True, stable=True)[:k]].mean()
        elif mode == "max":
            out[cell] = vals.max()
        else:
            out[cell] = vals.mean()
    return torch.nan_to_num(out, nan=-float("inf"), posinf=-float("inf"), neginf=-float("inf"))


def _select_by_cell_quota(
    score: torch.Tensor,
    cell_id: torch.Tensor,
    quota: torch.Tensor,
    cell_members: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    selected: list[int] = []
    for cell in range(int(quota.numel())):
        need = int(quota[cell].item())
        if need <= 0:
            continue
        ids = cell_members[cell] if cell_members is not None else torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) == 0:
            continue
        take = min(need, int(ids.numel()))
        order = torch.argsort(score[ids].float(), descending=True, stable=True)[:take]
        selected.extend(int(x) for x in ids[order].detach().cpu().tolist())
    return torch.tensor(sorted(set(selected)), device=score.device, dtype=torch.long)


def _cell_member_matrix(
    cell_members: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_cells = len(cell_members)
    max_len = max((int(ids.numel()) for ids in cell_members), default=0)
    if max_len <= 0:
        return (
            torch.empty((n_cells, 0), device=device, dtype=torch.long),
            torch.empty((n_cells, 0), device=device, dtype=torch.bool),
        )
    matrix = torch.full((n_cells, max_len), -1, device=device, dtype=torch.long)
    valid = torch.zeros((n_cells, max_len), device=device, dtype=torch.bool)
    for cell, ids in enumerate(cell_members):
        count = int(ids.numel())
        if count <= 0:
            continue
        matrix[cell, :count] = ids.long().to(device=device)
        valid[cell, :count] = True
    return matrix, valid


def _fixedcrop_core_matrix(
    core_score: torch.Tensor,
    crop_grid: int,
    target: int,
    cell_members: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = int(crop_grid)
    n_cells = max(1, grid * grid)
    target = max(0, int(target))
    quota = torch.zeros(n_cells, device=core_score.device, dtype=torch.long)
    member_matrix, valid = _cell_member_matrix(cell_members, core_score.device)
    if int(member_matrix.numel()) == 0 or target <= 0:
        return torch.empty(0, device=core_score.device, dtype=torch.long), quota
    safe_members = member_matrix.clamp_min(0)
    vals = core_score.float()[safe_members].masked_fill(~valid, -float("inf"))
    order = torch.argsort(vals, dim=1, descending=True, stable=True)
    sorted_vals = torch.gather(vals, 1, order)
    sorted_members = torch.gather(member_matrix, 1, order)
    sorted_valid = torch.gather(valid, 1, order)

    if grid == 12:
        chosen_cells = torch.argsort(sorted_vals[:, 0], descending=True, stable=True)[: min(target, n_cells)]
        if int(chosen_cells.numel()) > 0:
            quota[chosen_cells.long()] = 1
            selected = sorted_members[chosen_cells.long(), 0]
        else:
            selected = torch.empty(0, device=core_score.device, dtype=torch.long)
        return torch.sort(selected.long()).values, quota

    if grid == 8:
        base = target // n_cells
        rem = target - base * n_cells
        quota.fill_(int(base))
        if rem > 0:
            if base > 0:
                k = min(2, int(sorted_vals.shape[1]))
                top = sorted_vals[:, :k]
                top_valid = sorted_valid[:, :k]
                cell_score = top.masked_fill(~top_valid, 0.0).sum(dim=1) / top_valid.float().sum(dim=1).clamp_min(1.0)
                cell_score = torch.where(top_valid.any(dim=1), cell_score, torch.full_like(cell_score, -float("inf")))
            else:
                cell_score = sorted_vals[:, 0]
            quota[torch.argsort(cell_score, descending=True, stable=True)[:rem]] += 1
        ranks = torch.arange(int(sorted_members.shape[1]), device=core_score.device).view(1, -1)
        selected_mask = (ranks < quota.view(-1, 1)) & sorted_valid
        selected = sorted_members[selected_mask]
        return torch.sort(torch.unique(selected.long(), sorted=True)).values, quota

    return _select_by_cell_quota(core_score, torch.empty(0, device=core_score.device, dtype=torch.long), quota, cell_members), quota


def _fixedcrop_core(
    core_score: torch.Tensor,
    cell_id: torch.Tensor,
    crop_grid: int,
    target: int,
    cell_members: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = int(crop_grid)
    n_cells = max(1, grid * grid)
    target = max(0, int(target))
    if cell_members is not None and grid in {8, 12}:
        return _fixedcrop_core_matrix(core_score, grid, target, cell_members)
    if grid == 8:
        base = target // n_cells
        rem = target - base * n_cells
        quota = torch.full((n_cells,), int(base), device=core_score.device, dtype=torch.long)
        if rem > 0:
            mode = "top2_mean" if base > 0 else "max"
            cell_score = _cell_score_for_quota(core_score, cell_id, n_cells, mode, cell_members)
            quota[torch.argsort(cell_score, descending=True, stable=True)[:rem]] += 1
    elif grid == 12:
        quota = torch.zeros(n_cells, device=core_score.device, dtype=torch.long)
        selected_cells: list[int] = []
        selected_tokens: list[int] = []
        seen_cells: set[int] = set()
        for idx in torch.argsort(core_score.float(), descending=True, stable=True).detach().cpu().tolist():
            cell = int(cell_id[int(idx)].item())
            if cell in seen_cells:
                continue
            seen_cells.add(cell)
            selected_cells.append(cell)
            selected_tokens.append(int(idx))
            if len(selected_tokens) >= min(target, n_cells):
                break
        if selected_cells:
            quota[torch.tensor(selected_cells, device=core_score.device, dtype=torch.long)] = 1
        return torch.tensor(sorted(selected_tokens), device=core_score.device, dtype=torch.long), quota
    else:
        base = target // n_cells
        rem = target - base * n_cells
        quota = torch.full((n_cells,), int(base), device=core_score.device, dtype=torch.long)
        if rem > 0:
            cell_score = _cell_score_for_quota(core_score, cell_id, n_cells, "mean", cell_members)
            quota[torch.argsort(cell_score, descending=True, stable=True)[:rem]] += 1
    return _select_by_cell_quota(core_score, cell_id, quota, cell_members), quota


def _neighbor_mask(index: int, selected: list[int], rows: int, cols: int, radius: int = 1) -> bool:
    if int(radius) <= 0:
        return False
    r, c = divmod(int(index), cols)
    for item in selected:
        rr, cc = divmod(int(item), cols)
        if abs(r - rr) <= int(radius) and abs(c - cc) <= int(radius):
            return True
    return False


def _global_nms_pool(score: torch.Tensor, count: int, cell_id: torch.Tensor, rows: int, cols: int, *, nms_radius: int = 1, cell_cap: int = 12) -> torch.Tensor:
    selected: list[int] = []
    cell_counts = torch.zeros(int(cell_id.max().item()) + 1, device=score.device, dtype=torch.long)
    for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
        idx = int(idx)
        cell = int(cell_id[idx].item())
        if int(cell_counts[cell].item()) >= int(cell_cap):
            continue
        if _neighbor_mask(idx, selected, rows, cols, radius=int(nms_radius)):
            continue
        selected.append(idx)
        cell_counts[cell] += 1
        if len(selected) >= int(count):
            break
    if len(selected) < int(count):
        used = set(selected)
        relaxed_cap = max(int(cell_cap), 64)
        for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            cell = int(cell_id[idx].item())
            if int(cell_counts[cell].item()) >= relaxed_cap:
                continue
            selected.append(idx)
            used.add(idx)
            cell_counts[cell] += 1
            if len(selected) >= int(count):
                break
    return torch.tensor(selected[: int(count)], device=score.device, dtype=torch.long)


def _proportional_shrink(pool: torch.Tensor, score: torch.Tensor, cell_id: torch.Tensor, target: int) -> torch.Tensor:
    pool = torch.unique(pool.long().flatten(), sorted=True)
    if int(pool.numel()) <= int(target):
        selected = pool
        if int(selected.numel()) < int(target):
            selected, _ = _repair_exact_k(selected, score.float(), int(target))
        return selected.long()
    n_cells = int(cell_id.max().item()) + 1
    pool_sets = []
    raw = []
    for cell in range(n_cells):
        ids = pool[cell_id[pool.long()] == int(cell)]
        pool_sets.append(ids)
        quota_f = float(target) * float(int(ids.numel())) / float(max(1, int(pool.numel())))
        raw.append(quota_f)
    quotas = torch.tensor([int(v) for v in raw], device=score.device, dtype=torch.long)
    while int(quotas.sum().item()) < int(target):
        best = None
        best_score = -float("inf")
        for cell, ids in enumerate(pool_sets):
            if int(quotas[cell].item()) >= int(ids.numel()):
                continue
            local = ids[torch.argsort(score[ids].float(), descending=True, stable=True)]
            cand = local[int(quotas[cell].item())]
            frac = raw[cell] - math.floor(raw[cell])
            value = float(score[int(cand)].item()) + 0.01 * float(frac)
            if value > best_score:
                best = cell
                best_score = value
        if best is None:
            break
        quotas[best] += 1
    while int(quotas.sum().item()) > int(target):
        eligible = torch.where(quotas > 0, quotas.float(), torch.full_like(quotas.float(), -float("inf")))
        quotas[int(torch.argmax(eligible).item())] -= 1
    selected: list[int] = []
    for cell, ids in enumerate(pool_sets):
        take = int(quotas[cell].item())
        if take <= 0 or int(ids.numel()) == 0:
            continue
        local = ids[torch.argsort(score[ids].float(), descending=True, stable=True)[:take]]
        selected.extend(int(x) for x in local.detach().cpu().tolist())
    out = torch.tensor(selected, device=score.device, dtype=torch.long)
    out, _ = _repair_exact_k(out, score.float(), int(target))
    return out.long()


def _pool_order_score(pool: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    score = torch.full((n,), -1e6, device=device, dtype=torch.float32)
    for rank, idx in enumerate(pool.detach().cpu().tolist()):
        score[int(idx)] = float(n - rank)
    return _zscore(score)


def _top_unselected(score: torch.Tensor, used: set[int], count: int) -> list[int]:
    out: list[int] = []
    for idx in torch.argsort(score.float(), descending=True, stable=True).detach().cpu().tolist():
        idx = int(idx)
        if idx in used:
            continue
        used.add(idx)
        out.append(idx)
        if len(out) >= int(count):
            break
    return out


def _tag_supplement(tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp, cfg=None):
    if tag_supplement_fn is None or int(k_tag) <= 0:
        return torch.empty(0, device=image_attention.device, dtype=torch.long), {}
    tag_detail_scale = float((cfg or {}).get("tag_detail_scale", 1.0))
    if abs(tag_detail_scale - 1.0) > 1e-9:
        return tag_supplement_fn(
            image_token,
            image_attention,
            keep,
            rows,
            cols,
            core,
            k_tag,
            esp=esp,
            tag_detail_scale=tag_detail_scale,
        )
    return tag_supplement_fn(image_token, image_attention, keep, rows, cols, core, k_tag, esp=esp)


def relobj_select_indices(
    image_token: torch.Tensor,
    image_attention: torch.Tensor,
    num_patches: int,
    new_image_token_num: int,
    *,
    prior_dir: str | os.PathLike[str] | None = None,
    variant: str = "relobj_ratio_holopool192_balanced_core112_tag16",
    tag_supplement_fn: Callable[..., tuple[torch.Tensor, dict[str, Any]]] | None = None,
    tag_precompute_fn: Callable[..., Any] | None = None,
    tag_select_from_precompute_fn: Callable[..., tuple[torch.Tensor, dict[str, Any]]] | None = None,
    holov_pool_fn: Callable[..., torch.Tensor] | None = None,
    return_diagnostics: bool = False,
    esp: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    started = time.perf_counter()
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(new_image_token_num), n))
    cfg = _parse_variant(variant)
    rows, cols = _grid_shape(n)
    k_core = max(0, min(int(cfg["core"]), keep))
    k_tag = max(0, min(int(cfg["tag"]), keep - k_core))
    tag_future = None
    try:
        if tag_precompute_fn is not None and tag_select_from_precompute_fn is not None and k_tag > 0:
            tag_future = _relobj_tag_executor().submit(
                tag_precompute_fn,
                image_token,
                image_attention,
                keep,
                rows,
                cols,
                k_tag,
                esp,
            )
        prior = load_relobj_prior(prior_dir, device=device)
        B = prior["B_generic"][:n].to(device=device).float()
        P_obj = prior["P_obj_ratio_z"][:n].to(device=device).float()
        P_rel = prior["P_rel_ratio_z"][:n].to(device=device).float()
        if int(B.numel()) != n or int(P_obj.numel()) != n or int(P_rel.numel()) != n:
            raise ValueError("relobj prior length mismatch")
        S, D_img = _relobj_score(image_attention.float(), B, P_obj, P_rel, cfg, eps=1e-7)
        fast_version = str(cfg.get("fast_version", ""))
        if fast_version == "v10_scoreceil":
            core_score = _zscore(S)
            final = torch.argsort(core_score.float(), descending=True, stable=True)[:keep]
            final = torch.sort(final.long()).values
            if not return_diagnostics:
                return final.long()
            prior_contrib = float(cfg.get("lambda_obj", 0.0)) * P_obj.float() + float(cfg.get("lambda_rel", 0.0)) * P_rel.float()
            mean_abs_D_img = float(D_img.abs().mean().item()) if int(D_img.numel()) else 0.0
            max_abs_D_img = float(D_img.abs().max().item()) if int(D_img.numel()) else 0.0
            mean_abs_prior = float(prior_contrib.abs().mean().item()) if int(prior_contrib.numel()) else 0.0
            max_abs_prior = float(prior_contrib.abs().max().item()) if int(prior_contrib.numel()) else 0.0
            diag = {
                "selector_mode": "relobj_ratio_tag",
                "method_name": str(cfg["method"]),
                "attention_source": "image_attention_or_holov_attention",
                "prior_dir": str(_resolve_prior_dir(prior_dir)),
                "score_mode": str(cfg.get("score_mode")),
                "selection_mode": "scoreceil_topk",
                "crop_grid": int(cfg.get("crop_grid", 1)),
                "crop_cell_count": 0,
                "quota_min": 0,
                "quota_max": 0,
                "quota_histogram": "",
                "pool_type": "none",
                "pool_k": 0,
                "lambda_obj": float(cfg.get("lambda_obj", 0.0)),
                "lambda_rel": float(cfg.get("lambda_rel", 0.0)),
                "core_k": int(k_core),
                "tag_k": int(k_tag),
                "K_total": int(keep),
                "K_core": int(k_core),
                "K_tag": int(k_tag),
                "core_actual": int(final.numel()),
                "tag_actual": 0,
                "final_k": int(final.numel()),
                "final_tokens": int(final.numel()),
                "fallback_reason": "none" if int(final.numel()) == keep else "exact_k_repair",
                "fallback_count": 0 if int(final.numel()) == keep else 1,
                "active_cells": 0,
                "core_active_cells": 0,
                "core_min_cell_count": 0,
                "core_max_cell_count": 0,
                "min_cell_count": 0,
                "max_cell_count": 0,
                "mean_cell_count": 0.0,
                "micro_cluster": _micro_cluster_rate(final.detach().cpu().tolist(), rows=rows, cols=cols),
                "mean_abs_D_img": mean_abs_D_img,
                "mean_abs_prior": mean_abs_prior,
                "mean_abs_prior_ratio": mean_abs_prior / max(mean_abs_D_img, 1e-7),
                "max_abs_D_img": max_abs_D_img,
                "max_abs_prior": max_abs_prior,
                "max_abs_prior_ratio": max_abs_prior / max(max_abs_D_img, 1e-7),
                "corr_D_obj": _corr(D_img, P_obj),
                "corr_D_rel": _corr(D_img, P_rel),
                "corr_obj_rel": _corr(P_obj, P_rel),
                "selected_D_img_mass": float(D_img[final.long()].sum().item()) if int(final.numel()) else 0.0,
                "selected_P_obj_mass": float(P_obj[final.long()].sum().item()) if int(final.numel()) else 0.0,
                "selected_P_rel_mass": float(P_rel[final.long()].sum().item()) if int(final.numel()) else 0.0,
                "selected_prior_mass": float(prior_contrib[final.long()].sum().item()) if int(final.numel()) else 0.0,
                "selected_score_mass": float(S[final.long()].sum().item()) if int(final.numel()) else 0.0,
                "core_from_pool_ratio": 0.0,
                "tag_overlap_pool": 0,
                "selector_ms": float((time.perf_counter() - started) * 1000.0),
                "ratio_ms": 0.0,
                "pool_ms": 0.0,
                "core_ms": 0.0,
                "tag_ms": 0.0,
                "core_indices": final.detach().cpu().tolist(),
                "tag_indices": [],
                "pool_indices": [],
            }
            return (final.long(), diag) if return_diagnostics else final.long()
        shared_norm_raw = None
        shared_z = None
        if fast_version in {"v6_scoreonly", "v9_scoretag"}:
            diversity = torch.zeros_like(S, dtype=torch.float32, device=device)
        elif fast_version in {"v4_shared", "v8_lighttag"}:
            diversity, shared_norm_raw, shared_z = _compute_holov_diversity_batched4_with_parts(image_token.float(), eps=esp)
        elif fast_version == "v2":
            diversity = _compute_holov_diversity_batched4(image_token.float(), eps=esp)
        else:
            diversity = _compute_holov_diversity_cached(image_token.float(), crop_grid=(4, 4), eps=esp)
        if fast_version in {"v6_scoreonly", "v9_scoretag"}:
            core_score = _zscore(S)
        elif str(cfg.get("score_mode")) not in {"rawattention", "holovscore"}:
            core_score = _zscore(S + 0.10 * diversity)
        elif str(cfg.get("score_mode")) == "rawattention":
            core_score = _zscore(_rank_norm(image_attention.float()) + 0.10 * diversity)
        else:
            core_score = _zscore(_rank_norm(image_attention.float()) + 0.10 * diversity)
        crop_grid = int(cfg.get("crop_grid", 4))
        cell_id, cell_members = _cell_layout(n, rows, cols, root=crop_grid, device=device)
        cell_count = max(1, crop_grid * crop_grid)
        pool = torch.empty(0, device=device, dtype=torch.long)
        pool_type = str(cfg.get("pool_type", "none"))
        mode = str(cfg.get("selection_mode", "fixedcrop"))
        nms_radius = int(cfg.get("nms_radius", 1))
        cell_cap = int(cfg.get("cell_cap", 12))
        quota = torch.empty(0, device=device, dtype=torch.long)
        if mode == "fixedcrop":
            core, quota = _fixedcrop_core(core_score, cell_id, crop_grid, k_core, cell_members)
            core, _ = _repair_exact_k(core, core_score, k_core)
        elif mode == "globalnms":
            core = _global_nms_pool(core_score, k_core, cell_id, rows, cols, nms_radius=nms_radius, cell_cap=cell_cap)
            core, _ = _repair_exact_k(core, core_score, k_core)
        elif mode == "poolshrink":
            pool_k = max(k_core, min(int(cfg.get("pool_k", 192)), n))
            pool = _global_nms_pool(core_score, pool_k, cell_id, rows, cols, nms_radius=nms_radius, cell_cap=max(cell_cap, int(pool_k / 16) + 4))
            if int(pool.numel()) < pool_k:
                pool = _global_nms_pool(core_score, pool_k, cell_id, rows, cols, nms_radius=0, cell_cap=max(cell_cap, int(pool_k / 16) + 8))
            core = _proportional_shrink(pool, core_score, cell_id, k_core)
        elif mode == "holopoolshrink":
            if holov_pool_fn is None:
                raise ValueError("holov_pool_fn is required for HoloPoolShrink")
            pool_k = max(k_core, min(int(cfg.get("pool_k", 192)), n))
            pool = holov_pool_fn(image_token.float(), image_attention.float(), num_patches, pool_k, esp=esp).to(device=device).long().flatten()
            pool = torch.unique(pool[(pool >= 0) & (pool < n)], sorted=True)
            if str(cfg.get("score_mode")) == "holovscore":
                shrink_score = _pool_order_score(pool, n, device)
            else:
                shrink_score = core_score
            core = _proportional_shrink(pool, shrink_score, cell_id, k_core)
        else:
            raise ValueError(f"unknown selection mode: {mode}")
        core = torch.unique(core.long().flatten(), sorted=True)
        if int(core.numel()) != k_core:
            core, _ = _repair_exact_k(core, core_score, k_core)

        if tag_future is not None and tag_select_from_precompute_fn is not None:
            tag_ids, tag_meta = tag_select_from_precompute_fn(tag_future.result(), core, k_tag)
        elif fast_version in {"v4_shared", "v8_lighttag"} and tag_supplement_fn is not None:
            tag_ids, tag_meta = tag_supplement_fn(
                image_token,
                image_attention,
                keep,
                rows,
                cols,
                core,
                k_tag,
                esp=esp,
                norm_raw=shared_norm_raw,
                z=shared_z,
            )
        else:
            tag_ids, tag_meta = _tag_supplement(tag_supplement_fn, image_token, image_attention, keep, rows, cols, core, k_tag, esp, cfg)
        if not return_diagnostics:
            tag_flat = tag_ids.long().flatten()
            tag_flat = tag_flat[(tag_flat >= 0) & (tag_flat < n)]
            if int(tag_flat.numel()) > 0 or k_tag == 0:
                used_mask = torch.zeros(n, device=device, dtype=torch.bool)
                used_mask[core.long()] = True
                tag_flat = tag_flat[~used_mask[tag_flat]][:k_tag]
                final_fast = torch.unique(torch.cat([core.long(), tag_flat.long()]), sorted=True)
                if int(final_fast.numel()) == keep:
                    return final_fast.long()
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
            tag_score = tag_meta.get("tag_score", image_attention.float()) if isinstance(tag_meta, dict) else image_attention.float()
            if not isinstance(tag_score, torch.Tensor) or int(tag_score.numel()) != n:
                tag_score = image_attention.float()
            tag_values.extend(_top_unselected(tag_score.to(device=device).float(), used, k_tag - len(tag_values)))

        final_values = sorted(core_set | set(tag_values))
        if len(final_values) < keep:
            final_values.extend(_top_unselected(core_score.float(), used, keep - len(final_values)))
        final = torch.tensor(sorted(set(final_values)), device=device, dtype=torch.long)
        if int(final.numel()) != keep:
            final, _ = _repair_exact_k(final, core_score, keep)
        if not return_diagnostics:
            return final.long()

        prior_contrib = float(cfg.get("lambda_obj", 0.0)) * P_obj.float() + float(cfg.get("lambda_rel", 0.0)) * P_rel.float()
        mean_abs_D_img = float(D_img.abs().mean().item()) if int(D_img.numel()) else 0.0
        max_abs_D_img = float(D_img.abs().max().item()) if int(D_img.numel()) else 0.0
        mean_abs_prior = float(prior_contrib.abs().mean().item()) if int(prior_contrib.numel()) else 0.0
        max_abs_prior = float(prior_contrib.abs().max().item()) if int(prior_contrib.numel()) else 0.0
        mean_abs_prior_ratio = mean_abs_prior / max(mean_abs_D_img, 1e-7)
        max_abs_prior_ratio = max_abs_prior / max(max_abs_D_img, 1e-7)

        final_set = {int(x) for x in final.detach().cpu().tolist()}
        tag_set = set(tag_values)
        core_actual = len(core_set & final_set)
        tag_actual = len(tag_set & final_set)
        fallback_reason = "none"
        fallback_count = 0
        if int(final.numel()) != keep or core_actual != k_core or tag_actual != k_tag:
            fallback_reason = "exact_k_repair"
            fallback_count = 1
        pool_set = {int(x) for x in pool.detach().cpu().tolist()} if int(pool.numel()) else set()
        if mode == "holopoolshrink" and not core_set.issubset(pool_set):
            fallback_reason = "core_not_subset_pool"
            fallback_count = 1
        counts = torch.bincount(cell_id[final.long()].long(), minlength=cell_count).float() if int(final.numel()) else torch.zeros(cell_count, device=device)
        core_counts = torch.bincount(cell_id[core.long()].long(), minlength=cell_count).float() if int(core.numel()) else torch.zeros(cell_count, device=device)
        quota_hist = _quota_histogram(quota)
        diag = {
            "selector_mode": "relobj_ratio_tag",
            "method_name": str(cfg["method"]),
            "attention_source": "image_attention_or_holov_attention",
            "prior_dir": str(_resolve_prior_dir(prior_dir)),
            "score_mode": str(cfg.get("score_mode")),
            "selection_mode": mode,
            "crop_grid": int(crop_grid),
            "crop_cell_count": int(cell_count),
            "quota_min": int(quota.min().item()) if int(quota.numel()) else 0,
            "quota_max": int(quota.max().item()) if int(quota.numel()) else 0,
            "quota_histogram": quota_hist,
            "pool_type": pool_type,
            "pool_k": int(cfg.get("pool_k", 0)),
            "lambda_obj": float(cfg.get("lambda_obj", 0.0)),
            "lambda_rel": float(cfg.get("lambda_rel", 0.0)),
            "tag_profile": str(cfg.get("tag_profile", "default")),
            "tag_detail_scale": float(cfg.get("tag_detail_scale", 1.0)),
            "core_k": int(k_core),
            "tag_k": int(k_tag),
            "K_total": int(keep),
            "K_core": int(k_core),
            "K_tag": int(k_tag),
            "core_actual": int(core_actual),
            "tag_actual": int(tag_actual),
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "fallback_reason": fallback_reason,
            "fallback_count": int(fallback_count),
            "active_cells": int((counts > 0).sum().item()),
            "core_active_cells": int((core_counts > 0).sum().item()),
            "core_min_cell_count": int(core_counts.min().item()) if int(core_counts.numel()) else 0,
            "core_max_cell_count": int(core_counts.max().item()) if int(core_counts.numel()) else 0,
            "min_cell_count": int(counts.min().item()) if int(counts.numel()) else 0,
            "max_cell_count": int(counts.max().item()) if int(counts.numel()) else 0,
            "mean_cell_count": float(counts.mean().item()) if int(counts.numel()) else 0.0,
            "micro_cluster": _micro_cluster_rate(final.detach().cpu().tolist(), rows=rows, cols=cols),
            "mean_abs_D_img": mean_abs_D_img,
            "mean_abs_prior": mean_abs_prior,
            "mean_abs_prior_ratio": mean_abs_prior_ratio,
            "max_abs_D_img": max_abs_D_img,
            "max_abs_prior": max_abs_prior,
            "max_abs_prior_ratio": max_abs_prior_ratio,
            "corr_D_obj": _corr(D_img, P_obj),
            "corr_D_rel": _corr(D_img, P_rel),
            "corr_obj_rel": _corr(P_obj, P_rel),
            "mean_D_img_selected": float(D_img[final.long()].mean().item()) if int(final.numel()) else 0.0,
            "mean_P_obj_selected": float(P_obj[final.long()].mean().item()) if int(final.numel()) else 0.0,
            "mean_P_rel_selected": float(P_rel[final.long()].mean().item()) if int(final.numel()) else 0.0,
            "selected_D_img_mass": float(D_img[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "selected_P_obj_mass": float(P_obj[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "selected_P_rel_mass": float(P_rel[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "selected_prior_mass": float(prior_contrib[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "selected_score_mass": float(S[final.long()].sum().item()) if int(final.numel()) else 0.0,
            "pool_tail_count": int(max(0, int(pool.numel()) - len(pool_set & set(final_set)))) if int(pool.numel()) else 0,
            "core_from_pool_ratio": float(len(core_set & pool_set) / max(1, len(core_set))) if pool_set else 0.0,
            "tag_overlap_pool": int(len(tag_set & pool_set)) if pool_set else 0,
            "selector_ms": float((time.perf_counter() - started) * 1000.0),
            "ratio_ms": 0.0,
            "pool_ms": 0.0,
            "core_ms": 0.0,
            "tag_ms": 0.0,
            "core_indices": sorted(core_set),
            "tag_indices": sorted(tag_set),
            "pool_indices": sorted(pool_set),
        }
        return (final.long(), diag) if return_diagnostics else final.long()
    except Exception as exc:
        if tag_future is not None:
            tag_future.cancel()
        score = image_attention.float().flatten()
        final = torch.argsort(score, descending=True, stable=True)[:keep]
        final = torch.sort(final.long()).values
        diag = {
            "selector_mode": "relobj_ratio_tag",
            "method_name": str(cfg["method"]),
            "selection_mode": str(cfg.get("selection_mode", "unknown")),
            "crop_grid": int(cfg.get("crop_grid", 4)),
            "score_mode": str(cfg.get("score_mode", "unknown")),
            "pool_type": str(cfg.get("pool_type", "none")),
            "pool_k": int(cfg.get("pool_k", 0)),
            "lambda_obj": float(cfg.get("lambda_obj", 0.0)),
            "lambda_rel": float(cfg.get("lambda_rel", 0.0)),
            "tag_profile": str(cfg.get("tag_profile", "default")),
            "tag_detail_scale": float(cfg.get("tag_detail_scale", 1.0)),
            "K_total": int(keep),
            "K_core": 0,
            "K_tag": 0,
            "core_actual": 0,
            "tag_actual": 0,
            "final_k": int(final.numel()),
            "final_tokens": int(final.numel()),
            "fallback_reason": exc.__class__.__name__,
            "fallback_error": repr(exc),
            "fallback_count": 1,
            "selector_ms": float((time.perf_counter() - started) * 1000.0),
        }
        return (final.long(), diag) if return_diagnostics else final.long()


def relobj_log(diag: dict[str, Any]) -> None:
    print(
        "[RelObj-TAG] "
        "selector_mode=relobj_ratio_tag "
        f"method_name={diag.get('method_name', 'relobj_ratio_holopool192_balanced_core112_tag16')} "
        f"attention_source={diag.get('attention_source', 'image_attention_or_holov_attention')} "
        f"score_mode={diag.get('score_mode', 'balanced')} "
        f"selection_mode={diag.get('selection_mode', 'fixedcrop')} "
        f"crop_grid={int(diag.get('crop_grid', 4))} "
        f"crop_cell_count={int(diag.get('crop_cell_count', 0))} "
        f"quota_min={int(diag.get('quota_min', 0))} "
        f"quota_max={int(diag.get('quota_max', 0))} "
        f"quota_histogram={diag.get('quota_histogram', '')} "
        f"pool_type={diag.get('pool_type', 'none')} "
        f"pool_k={int(diag.get('pool_k', 0))} "
        f"lambda_obj={float(diag.get('lambda_obj', 0.0)):.3f} "
        f"lambda_rel={float(diag.get('lambda_rel', 0.0)):.3f} "
        f"tag_detail_scale={float(diag.get('tag_detail_scale', 1.0)):.3f} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_core={int(diag.get('K_core', diag.get('core_k', 0)))} "
        f"K_tag={int(diag.get('K_tag', diag.get('tag_k', 0)))} "
        f"core_actual={int(diag.get('core_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_k={int(diag.get('final_k', diag.get('final_tokens', 0)))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"active_cells={int(diag.get('active_cells', 0))} "
        f"core_active_cells={int(diag.get('core_active_cells', 0))} "
        f"core_min_cell_count={int(diag.get('core_min_cell_count', 0))} "
        f"core_max_cell_count={int(diag.get('core_max_cell_count', 0))} "
        f"min_cell_count={int(diag.get('min_cell_count', 0))} "
        f"max_cell_count={int(diag.get('max_cell_count', 0))} "
        f"micro_cluster={float(diag.get('micro_cluster', 0.0)):.4f} "
        f"mean_abs_D_img={float(diag.get('mean_abs_D_img', 0.0)):.6f} "
        f"mean_abs_prior={float(diag.get('mean_abs_prior', 0.0)):.6f} "
        f"mean_abs_prior_ratio={float(diag.get('mean_abs_prior_ratio', 0.0)):.6f} "
        f"max_abs_D_img={float(diag.get('max_abs_D_img', 0.0)):.6f} "
        f"max_abs_prior={float(diag.get('max_abs_prior', 0.0)):.6f} "
        f"max_abs_prior_ratio={float(diag.get('max_abs_prior_ratio', 0.0)):.6f} "
        f"corr_D_obj={float(diag.get('corr_D_obj', 0.0)):.6f} "
        f"corr_D_rel={float(diag.get('corr_D_rel', 0.0)):.6f} "
        f"corr_obj_rel={float(diag.get('corr_obj_rel', 0.0)):.6f} "
        f"selected_D_img_mass={float(diag.get('selected_D_img_mass', 0.0)):.4f} "
        f"selected_P_obj_mass={float(diag.get('selected_P_obj_mass', 0.0)):.4f} "
        f"selected_P_rel_mass={float(diag.get('selected_P_rel_mass', 0.0)):.4f} "
        f"selected_prior_mass={float(diag.get('selected_prior_mass', 0.0)):.4f} "
        f"selected_score_mass={float(diag.get('selected_score_mass', 0.0)):.4f} "
        f"core_from_pool_ratio={float(diag.get('core_from_pool_ratio', 0.0)):.4f} "
        f"tag_overlap_pool={int(diag.get('tag_overlap_pool', 0))} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def write_relobj_diag_jsonl(path: str | os.PathLike[str], diag: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(diag, ensure_ascii=True, sort_keys=True) + "\n")
