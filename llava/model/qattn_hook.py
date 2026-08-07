from __future__ import annotations

import time
from typing import Iterable

import torch

from llava.constants import IMAGE_TOKEN_INDEX


QATTN_QFLOW_ALIASES = {
    "qattn_last_debias_holocore112_tag16",
    "qattn_content_debias_holocore112_tag16",
    "qattn_mix_lam050_holocore112_tag16",
    "qattn_flow1_a020_holocore112_tag16",
    "qattn_flow_quotaonly_holocore112_tag16",
    "qattn_pivot64_flow48_tag16",
}


def is_qattn_mode(mode: str | None) -> bool:
    return str(mode or "").lower() in QATTN_QFLOW_ALIASES


def _normalize(vec: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    value = vec.float().reshape(-1)
    value = torch.clamp(value, min=float(eps))
    return value / value.sum().clamp_min(float(eps))


def _select_layer(attentions: Iterable[torch.Tensor], layer: int = -1) -> tuple[torch.Tensor, int]:
    layers = tuple(attentions or ())
    if len(layers) == 0:
        raise ValueError("language attentions are empty")
    layer_idx = int(layer)
    if layer_idx < 0:
        layer_idx = len(layers) + layer_idx
    if layer_idx < 0 or layer_idx >= len(layers):
        raise IndexError(f"qattn layer {layer} out of range for {len(layers)} layers")
    return layers[layer_idx], layer_idx


def extract_qattn_context(
    attentions: Iterable[torch.Tensor],
    *,
    visual_start: int,
    visual_end: int,
    question_start: int,
    question_end: int,
    batch_index: int = 0,
    layer: int = -1,
    eps: float = 1e-7,
    attention_hook_ms: float = 0.0,
    content_filter: str = "fallback_all_question_tokens",
) -> dict:
    """Extract normalized question-token to visual-token attention from LM attentions."""
    selected_layer, layer_idx = _select_layer(attentions, layer=layer)
    if selected_layer.dim() != 4:
        raise ValueError(f"expected attention [B,H,S,S], got {tuple(selected_layer.shape)}")
    bsz, heads, seq_q, seq_k = selected_layer.shape
    batch_index = int(batch_index)
    if batch_index < 0 or batch_index >= int(bsz):
        raise IndexError(f"batch_index {batch_index} out of range for batch {bsz}")
    visual_start = int(visual_start)
    visual_end = int(visual_end)
    question_start = int(question_start)
    question_end = int(question_end)
    if not (0 <= visual_start < visual_end <= int(seq_k)):
        raise ValueError(f"invalid visual span {visual_start}:{visual_end} for seq {seq_k}")
    if not (0 <= question_start < question_end <= int(seq_q)):
        raise ValueError(f"invalid question span {question_start}:{question_end} for seq {seq_q}")
    block = selected_layer[batch_index, :, question_start:question_end, visual_start:visual_end]
    block = block.float().mean(dim=0)
    if int(block.numel()) == 0:
        raise ValueError("empty question-to-visual attention block")
    if not torch.isfinite(block).all():
        raise ValueError("question-to-visual attention contains NaN/Inf")
    a_last = _normalize(block[-1], eps=eps)
    a_content = _normalize(block.mean(dim=0), eps=eps)
    a_max = _normalize(block.max(dim=0).values, eps=eps)
    return {
        "attn_source": "language_q_to_visual",
        "visual_start": visual_start,
        "visual_end": visual_end,
        "question_start": question_start,
        "question_end": question_end,
        "num_visual_tokens": visual_end - visual_start,
        "num_question_tokens": question_end - question_start,
        "attn_layer": int(layer_idx),
        "attn_heads": int(heads),
        "A_t2v_shape": [question_end - question_start, visual_end - visual_start],
        "A_t2v_mean": block.detach(),
        "A_last": a_last.detach(),
        "A_content": a_content.detach(),
        "A_maxcontent": a_max.detach(),
        "A_q_last_sum": float(a_last.sum().item()),
        "A_q_content_sum": float(a_content.sum().item()),
        "A_q_maxcontent_sum": float(a_max.sum().item()),
        "attention_hook_ms": float(attention_hook_ms),
        "content_filter": content_filter,
    }


def infer_qattn_spans(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    prepared_attention_mask: torch.Tensor | None,
    *,
    full_seq_len: int,
    tokenizer_padding_side: str = "right",
) -> list[dict]:
    """Infer visual/question spans after LLaVA replaces IMAGE_TOKEN_INDEX by visual tokens."""
    spans = []
    bsz = int(input_ids.shape[0])
    for b in range(bsz):
        if attention_mask is None:
            valid_ids = input_ids[b]
        else:
            valid_ids = input_ids[b][attention_mask[b].bool()]
        image_positions = torch.where(valid_ids == IMAGE_TOKEN_INDEX)[0]
        if int(image_positions.numel()) <= 0:
            raise ValueError("cannot infer qattn span: no IMAGE_TOKEN_INDEX in prompt")
        num_images = int(image_positions.numel())
        if num_images != 1:
            raise ValueError(f"qattn span currently expects one image, got {num_images}")
        true_prepared_len = int(prepared_attention_mask[b].bool().sum().item()) if prepared_attention_mask is not None else int(full_seq_len)
        text_len_without_images = int(valid_ids.numel()) - num_images
        if true_prepared_len <= text_len_without_images:
            raise ValueError("prepared prompt is too short to contain visual tokens")
        num_visual = (true_prepared_len - text_len_without_images) // num_images
        image_pos = int(image_positions[0].item())
        visual_start = image_pos
        visual_end = visual_start + int(num_visual)
        question_start = visual_end
        question_end = true_prepared_len
        content_filter = "fallback_all_question_tokens"
        if question_end <= question_start:
            question_start = 0
            question_end = image_pos
            content_filter = "fallback_text_before_image"
        if str(tokenizer_padding_side).lower() == "left":
            offset = int(full_seq_len) - int(true_prepared_len)
            visual_start += offset
            visual_end += offset
            question_start += offset
            question_end += offset
        spans.append(
            {
                "visual_start": int(visual_start),
                "visual_end": int(visual_end),
                "question_start": int(question_start),
                "question_end": int(question_end),
                "num_visual_tokens": int(num_visual),
                "num_question_tokens": max(0, int(question_end) - int(question_start)),
                "content_filter": content_filter,
            }
        )
    return spans


def build_qattn_contexts_from_outputs(
    attentions: Iterable[torch.Tensor],
    spans: list[dict],
    *,
    layer: int = -1,
    eps: float = 1e-7,
    attention_hook_ms: float | None = None,
) -> list[dict]:
    started = time.perf_counter()
    elapsed = float(attention_hook_ms) if attention_hook_ms is not None else 0.0
    contexts = []
    for b, span in enumerate(spans):
        if attention_hook_ms is None:
            elapsed = (time.perf_counter() - started) * 1000.0
        contexts.append(
            extract_qattn_context(
                attentions,
                visual_start=span["visual_start"],
                visual_end=span["visual_end"],
                question_start=span["question_start"],
                question_end=span["question_end"],
                batch_index=b,
                layer=layer,
                eps=eps,
                attention_hook_ms=elapsed,
                content_filter=span.get("content_filter", "fallback_all_question_tokens"),
            )
        )
    return contexts
