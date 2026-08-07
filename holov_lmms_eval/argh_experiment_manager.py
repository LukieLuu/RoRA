"""Small helpers for ARGH/ARGH-Lite experiment dispatch.

This module deliberately does not run lmms-eval itself.  It centralizes the
model/method/config-to-args mapping used by worker scripts and quick notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ARGHRunConfig:
    model: str
    method: str
    keep_tokens: int = 128
    keep_rate: float | None = None
    num_patches: int | None = None
    params: dict[str, Any] = field(default_factory=dict)


def budget_defaults(keep_tokens: int) -> tuple[float, int]:
    if int(keep_tokens) == 64:
        return 0.111111, 16
    if int(keep_tokens) == 192:
        return 0.333333, 5
    return 0.222222, 8


def method_to_mode(method: str) -> str:
    method = str(method).lower()
    if method in {"holov", "original"}:
        return "original"
    if method in {"argh_v1", "argh", "argh_holov"}:
        return "argh_holov"
    if method in {"argh_lite", "argh_lite_holov"}:
        return "argh_lite"
    raise ValueError(f"Unsupported ARGH method: {method}")


def model_name(model: str) -> str:
    model = str(model).lower()
    if model in {"qwen25", "qwen2.5", "qwen2_5", "qwen2_5_vl_holov"}:
        return "qwen2_5_vl_holov"
    if model in {"llava15", "llava1.5", "llava15_holov"}:
        return "llava15_holov"
    raise ValueError(f"Unsupported ARGH model: {model}")


def build_model_args(config: ARGHRunConfig) -> dict[str, Any]:
    keep_rate, num_patches = budget_defaults(config.keep_tokens)
    keep_rate = config.keep_rate if config.keep_rate is not None else keep_rate
    num_patches = config.num_patches if config.num_patches is not None else num_patches
    args: dict[str, Any] = {
        "keep_rate": keep_rate,
        "num_patches": num_patches,
        "keep_tokens": int(config.keep_tokens),
        "holov_mode": method_to_mode(config.method),
    }
    if args["holov_mode"] == "argh_holov":
        args.setdefault("argh_variant", "argh_no_bridge")
        args.setdefault("argh_eta_bridge", 0.0)
    if args["holov_mode"] == "argh_lite":
        args.update(
            {
                "argh_lite_k_edges": 2,
                "argh_lite_window_size": 16,
                "argh_lite_sampling_mode": "topk",
                "argh_lite_alpha_diversity": 0.10,
                "argh_lite_core_ratio": 0.0,
                "argh_lite_candidate_pool": 0,
                "argh_lite_seed": 0,
            }
        )
    args.update(config.params)
    return args


def run(model: str, method: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = dict(config or {})
    keep_tokens = int(config.pop("keep_tokens", 128))
    run_config = ARGHRunConfig(model=model, method=method, keep_tokens=keep_tokens, params=config)
    return {
        "model": model_name(model),
        "method": method,
        "config": build_model_args(run_config),
    }
