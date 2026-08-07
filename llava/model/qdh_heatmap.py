from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F


def _as_flat_576(tensor: torch.Tensor, *, name: str) -> torch.Tensor:
    value = torch.as_tensor(tensor).float()
    if value.numel() != 576:
        raise ValueError(f"{name} must contain 576 values, got {value.numel()}")
    return value.reshape(-1)


def load_generic_bias(path: str | Path | None, device=None, eps: float = 1e-7) -> torch.Tensor:
    """Load a calibrated generic visual-position prior and normalize it."""
    if path is None or str(path).strip() == "":
        raise ValueError("qdh_generic_bias_path is required")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"generic bias file not found: {path}")
    if path.suffix.lower() == ".npy":
        import numpy as np

        value = torch.from_numpy(np.load(path))
    else:
        value = torch.load(path, map_location="cpu")
    value = _as_flat_576(value, name="B_generic")
    if not torch.isfinite(value).all():
        raise ValueError("B_generic contains NaN/Inf")
    value = torch.clamp(value, min=float(eps))
    value = value / (value.sum() + float(eps))
    return value.to(device=device) if device is not None else value


def normalize_question_attention(attention: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Normalize the current sample/question visual attention vector."""
    value = _as_flat_576(attention, name="A_q")
    if not torch.isfinite(value).all():
        raise ValueError("A_q contains NaN/Inf")
    value = torch.clamp(value.float(), min=float(eps))
    return value / (value.sum() + float(eps))


def compute_qdebias_heatmap(
    attention: torch.Tensor,
    generic_bias: torch.Tensor,
    eps: float = 1e-7,
    clip: float = 3.0,
):
    """Compute D_q = zscore(log(A_q) - log(B_generic))."""
    a_q = normalize_question_attention(attention, eps=eps).to(device=generic_bias.device)
    b = _as_flat_576(generic_bias, name="B_generic").to(device=a_q.device)
    b = torch.clamp(b.float(), min=float(eps))
    b = b / (b.sum() + float(eps))
    signed = torch.log(a_q + float(eps)) - torch.log(b + float(eps))
    signed = signed - signed.mean()
    signed = signed / (signed.std(unbiased=False) + float(eps))
    signed = torch.clamp(signed, -float(clip), float(clip))
    minmax = (signed - signed.min()) / (signed.max() - signed.min() + float(eps))
    positive = torch.relu(signed)
    softmax = torch.softmax(signed, dim=0)
    return {
        "A_q": a_q,
        "D_signed": signed,
        "D_pos": positive,
        "D_minmax": minmax,
        "D_softmax": softmax,
        "B_generic": b,
    }


def _neighbor_pairs(rows: int, cols: int, device=None):
    src, dst = [], []
    for r in range(int(rows)):
        for c in range(int(cols)):
            i = r * int(cols) + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < int(rows) and 0 <= cc < int(cols):
                        src.append(i)
                        dst.append(rr * int(cols) + cc)
    return (
        torch.tensor(src, device=device, dtype=torch.long),
        torch.tensor(dst, device=device, dtype=torch.long),
    )


def build_local_transition(
    hidden: torch.Tensor,
    rows: int = 24,
    cols: int = 24,
    eps: float = 1e-7,
    self_loop: float = 0.0,
) -> torch.Tensor:
    """Build a sparse row-normalized 8-neighbor transition matrix."""
    n = int(hidden.shape[0])
    if n != int(rows) * int(cols):
        raise ValueError(f"expected {rows}x{cols} visual grid, got {n} tokens")
    h = F.normalize(hidden.float(), dim=-1)
    src, dst = _neighbor_pairs(rows, cols, device=h.device)
    vals = (h[src] * h[dst]).sum(dim=-1).clamp(min=0.0)
    if float(self_loop) > 0:
        loop = torch.arange(n, device=h.device, dtype=torch.long)
        src = torch.cat([src, loop])
        dst = torch.cat([dst, loop])
        vals = torch.cat([vals, torch.full((n,), float(self_loop), device=h.device)])
    row_sum = torch.zeros(n, device=h.device, dtype=torch.float32)
    row_sum.scatter_add_(0, src, vals.float())
    vals = vals.float() / (row_sum[src] + float(eps))
    empty_rows = row_sum <= float(eps)
    if bool(empty_rows.any().item()):
        # Uniform spatial fallback for degenerate hidden states.
        src2, dst2 = _neighbor_pairs(rows, cols, device=h.device)
        deg = torch.zeros(n, device=h.device, dtype=torch.float32)
        deg.scatter_add_(0, src2, torch.ones_like(src2, dtype=torch.float32))
        uniform = torch.ones_like(src2, dtype=torch.float32) / torch.clamp(deg[src2], min=1.0)
        keep = ~empty_rows[src]
        src = torch.cat([src[keep], src2[empty_rows[src2]]])
        dst = torch.cat([dst[keep], dst2[empty_rows[src2]]])
        vals = torch.cat([vals[keep], uniform[empty_rows[src2]]])
    idx = torch.stack([src, dst], dim=0)
    return torch.sparse_coo_tensor(idx, vals, (n, n), device=h.device).coalesce()


def compute_qflow_heatmap(
    d_signed: torch.Tensor,
    transition: torch.Tensor,
    tau_heat: float = 1.0,
    alpha: float = 0.5,
    beta: float = 0.25,
    eps: float = 1e-7,
):
    """Diffuse question-debiased mass over a sparse local visual graph."""
    d = _as_flat_576(d_signed, name="D_q").to(device=transition.device)
    m0 = torch.softmax(d.float() / max(float(tau_heat), float(eps)), dim=0)
    m1 = torch.sparse.mm(transition.transpose(0, 1), m0[:, None]).squeeze(1)
    m2 = torch.sparse.mm(transition.transpose(0, 1), m1[:, None]).squeeze(1)
    flow = m0 + float(alpha) * m1 + float(beta) * m2
    flow = torch.clamp(flow.float(), min=0.0)
    flow = flow / (flow.sum() + float(eps))
    flow_minmax = (flow - flow.min()) / (flow.max() - flow.min() + float(eps))
    return {
        "m0": m0,
        "m1": m1,
        "m2": m2,
        "F": flow,
        "F_minmax": flow_minmax,
    }


def entropy(prob: torch.Tensor, eps: float = 1e-7) -> float:
    p = torch.clamp(prob.float().reshape(-1), min=float(eps))
    p = p / (p.sum() + float(eps))
    return float((-(p * torch.log(p))).sum().item())


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> float:
    aa = a.float().reshape(-1)
    bb = b.float().reshape(-1).to(device=aa.device)
    denom = aa.norm() * bb.norm() + float(eps)
    return float((aa * bb).sum().item() / float(denom))


def pearson_corr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> float:
    aa = a.float().reshape(-1)
    bb = b.float().reshape(-1).to(device=aa.device)
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = aa.norm() * bb.norm() + float(eps)
    return float((aa * bb).sum().item() / float(denom))


def maybe_save_heatmap_artifacts(
    root: str | Path | None,
    alias: str,
    counter: int,
    maps: dict[str, torch.Tensor],
    *,
    limit: int = 0,
) -> None:
    if root is None or str(root).strip() == "" or int(limit) <= 0 or int(counter) >= int(limit):
        return
    out_dir = Path(root) / str(alias) / f"sample_{int(counter):06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, tensor in maps.items():
        arr = tensor.detach().float().cpu().reshape(24, 24)
        torch.save(arr, out_dir / f"{name}.pt")
        try:
            from PIL import Image

            v = arr
            v = (v - v.min()) / (v.max() - v.min() + 1e-7)
            img = (v.numpy() * 255.0).clip(0, 255).astype("uint8")
            Image.fromarray(img, mode="L").resize((240, 240)).save(out_dir / f"{name}.png")
        except Exception:
            pass


def stable_counter() -> int:
    # Per-process monotonic counter without global imports at module load.
    value = getattr(stable_counter, "_value", 0)
    setattr(stable_counter, "_value", int(value) + 1)
    return int(value)
