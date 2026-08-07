from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GENERIC_PROMPT = "Describe the image in detail."


def _entropy(values: torch.Tensor) -> float:
    probs = values.float().flatten()
    probs = probs / probs.sum().clamp_min(1e-12)
    return float(-(probs * probs.clamp_min(1e-12).log()).sum().item())


def _normalize(values: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    tensor = values.float()
    total = tensor.sum().clamp_min(float(eps))
    return tensor / total


def _save_heatmap_png(path: Path, values: torch.Tensor, title: str) -> None:
    import matplotlib.pyplot as plt

    array = values.detach().float().cpu().numpy()
    side = int(round(math.sqrt(int(array.size))))
    if side * side == int(array.size):
        array = array.reshape(side, side)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(4, 4))
    plt.imshow(array, cmap="viridis")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout(pad=0.1)
    plt.savefig(path, dpi=200)
    plt.close()


def load_manifest(path: Path, image_root: Path | None, limit: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("samples") or payload.get("data") or payload.get("images") or []
        rows = list(payload)
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line) if line.startswith("{") else {"image_path": line})

    random.Random(int(seed)).shuffle(rows)
    if int(limit) > 0:
        rows = rows[: int(limit)]
    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        item = dict(row)
        image_path = item.get("image_path") or item.get("image") or item.get("path")
        if not image_path:
            raise ValueError(f"manifest row {idx} does not contain an image path")
        image_path = Path(str(image_path))
        if image_root is not None and not image_path.is_absolute():
            image_path = image_root / image_path
        item["sample_id"] = item.get("sample_id", idx)
        item["image_path"] = str(image_path)
        normalized.append(item)
    return normalized


def _load_rora_model_bundle(model_path: str, device: str, load_4bit: bool = False):
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model

    effective_device = str(device)
    if effective_device == "cuda" and torch.cuda.is_available():
        effective_device = "cuda:0"
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _context_len = load_pretrained_model(
        model_path,
        None,
        model_name,
        load_4bit=load_4bit,
        device=effective_device,
    )
    return tokenizer, model, image_processor


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def jsonl_append(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _coerce_rora_attention(attn: torch.Tensor) -> torch.Tensor:
    """Return an attention tensor with the same rank contract as RoRA attention-prior contract."""
    tensor = attn.detach().float().cpu()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ValueError(f"expected attention tensor rank 3 or 4, got shape={tuple(tensor.shape)}")
    if int(tensor.shape[0]) != 1:
        tensor = tensor.mean(dim=0, keepdim=True)
    # Some modern transformer attention paths can emit NaN/Inf for masked
    # positions. RoRA's prior is an average over valid attention mass, so masked
    # invalid values must not contaminate the whole prior tensor.
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    return tensor.contiguous()


def official_bias_tensor_from_attentions(attentions: Iterable[torch.Tensor]) -> torch.Tensor:
    total: torch.Tensor | None = None
    count = 0
    shape: tuple[int, ...] | None = None
    for item in attentions:
        tensor = _coerce_rora_attention(item)
        current_shape = tuple(int(x) for x in tensor.shape)
        if shape is None:
            shape = current_shape
            total = torch.zeros_like(tensor, dtype=torch.float32)
        elif current_shape != shape:
            raise ValueError(f"attention shape mismatch: expected={shape} got={current_shape}")
        total = total + tensor.float()
        count += 1
    if total is None or count == 0:
        raise ValueError("no attention tensors were provided")
    return (total / float(count)).contiguous()


def visual_bias_vector_from_official_tensor(
    official_tensor: torch.Tensor,
    *,
    visual_start: int,
    visual_len: int,
) -> torch.Tensor:
    tensor = _coerce_rora_attention(official_tensor)
    visual_start = int(visual_start)
    visual_len = int(visual_len)
    visual_end = visual_start + visual_len
    if visual_start < 0 or visual_len <= 0 or visual_end > int(tensor.shape[-1]):
        raise ValueError(
            f"visual span out of range: start={visual_start} len={visual_len} tensor_shape={tuple(tensor.shape)}"
        )
    return tensor.mean(dim=1)[0][-1][visual_start:visual_end].float().contiguous()


def parse_layers(value: str) -> list[int]:
    layers = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        layers.append(int(item))
    if not layers:
        raise ValueError("at least one layer index is required")
    return layers


def _load_image_tensor(
    image_path: str,
    image_processor: Any,
    model: Any,
    *,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    from PIL import Image
    from llava.mm_utils import process_images

    image = Image.open(image_path).convert("RGB")
    image_tensor = process_images([image], image_processor, model.config)
    if isinstance(image_tensor, list):
        image_tensor = torch.stack([x if x.ndim == 3 else x.squeeze(0) for x in image_tensor], dim=0)
    device = next(model.parameters()).device
    return image_tensor.to(device=device, dtype=dtype)


def apply_rora_attention_capture_patch(model: Any) -> int:
    """Patch LlamaAttention to expose finite RoRA attention-prior weights.

    Transformers 4.57 can return all-NaN `outputs.attentions` for this LLaVA
    path. The RoRA prior builder computes q/k attention manually in fp32
    inside the attention module, then stores/returns those weights. This helper
    keeps the model behavior equivalent while making the returned attentions
    usable for average-prior construction.
    """
    import types

    import torch.nn as nn
    import transformers.models.llama.modeling_llama as llama

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = cos[position_ids].unsqueeze(unsqueeze_dim)
        sin = sin[position_ids].unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (_rotate_half(q) * sin)
        k_embed = (k * cos) + (_rotate_half(k) * sin)
        return q_embed, k_embed

    def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

    class RoRACaptureLlamaAttention(llama.LlamaAttention):  # type: ignore[misc]
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_value: Any | None = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None, Any]:
            self._rora_prior_capture_calls = int(getattr(self, "_rora_prior_capture_calls", 0)) + 1
            if position_ids is None:
                position_ids = torch.arange(
                    hidden_states.shape[1],
                    device=hidden_states.device,
                    dtype=torch.long,
                ).unsqueeze(0)

            bsz, q_len, _ = hidden_states.size()

            hidden_finite_ratio = float(torch.isfinite(hidden_states).float().mean().item())
            hidden_abs_max = float(torch.nan_to_num(hidden_states.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item())
            if self.config.pretraining_tp > 1:
                key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
                query_slices = self.q_proj.weight.split(
                    (self.num_heads * self.head_dim) // self.config.pretraining_tp,
                    dim=0,
                )
                key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
                value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)
                query_states = torch.cat([nn.functional.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)
                key_states = torch.cat([nn.functional.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)
                value_states = torch.cat([nn.functional.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)
            else:
                query_states = self.q_proj(hidden_states)
                key_states = self.k_proj(hidden_states)
                value_states = self.v_proj(hidden_states)

            query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            q_finite_ratio = float(torch.isfinite(query_states).float().mean().item())
            k_finite_ratio = float(torch.isfinite(key_states).float().mean().item())

            kv_seq_len = key_states.shape[-2]
            if past_key_value is not None:
                if self.layer_idx is None:
                    raise ValueError("LlamaAttention cache requires layer_idx")
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

            cos, sin = self.rotary_emb(value_states, seq_len=position_ids.max().item() + 1)
            query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
            q_rotary_finite_ratio = float(torch.isfinite(query_states).float().mean().item())
            k_rotary_finite_ratio = float(torch.isfinite(key_states).float().mean().item())

            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos}
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

            key_states = _repeat_kv(key_states, self.num_key_value_groups)
            value_states = _repeat_kv(value_states, self.num_key_value_groups)

            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
            logits_finite_ratio = float(torch.isfinite(attn_weights).float().mean().item())
            if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, "
                    f"but is {attn_weights.size()}"
                )
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            elif q_len > 1:
                kv_len = int(key_states.shape[-2])
                causal = torch.ones((q_len, kv_len), device=attn_weights.device, dtype=torch.bool).triu(diagonal=1)
                attn_weights = attn_weights.masked_fill(causal.view(1, 1, q_len, kv_len), torch.finfo(attn_weights.dtype).min)
            attn_weights = torch.nan_to_num(
                attn_weights,
                nan=0.0,
                posinf=torch.finfo(attn_weights.dtype).max,
                neginf=torch.finfo(attn_weights.dtype).min,
            )
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0, posinf=0.0, neginf=0.0)
            attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
            self.rora_prior_last_debug = {
                "hidden_finite_ratio": hidden_finite_ratio,
                "hidden_abs_max": hidden_abs_max,
                "q_finite_ratio": q_finite_ratio,
                "k_finite_ratio": k_finite_ratio,
                "q_rotary_finite_ratio": q_rotary_finite_ratio,
                "k_rotary_finite_ratio": k_rotary_finite_ratio,
                "logits_finite_ratio": logits_finite_ratio,
                "attn_sum": float(attn_weights.float().sum().item()),
                "attn_max": float(attn_weights.float().max().item()),
            }
            self.rora_prior_last_attention = attn_weights.detach()
            attn_output = torch.matmul(attn_weights, value_states)
            if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, "
                    f"but is {attn_output.size()}"
                )
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
            if self.config.pretraining_tp > 1:
                attn_output_parts = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
                o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
                attn_output = sum([nn.functional.linear(attn_output_parts[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
            else:
                attn_output = self.o_proj(attn_output)
            attn_output = attn_output.to(dtype=hidden_states.dtype)
            return attn_output, attn_weights if output_attentions else None, past_key_value

    patched = 0
    for module in model.modules():
        if isinstance(module, llama.LlamaAttention) and not isinstance(module, RoRACaptureLlamaAttention):
            module.__class__ = RoRACaptureLlamaAttention
            module.forward = types.MethodType(RoRACaptureLlamaAttention.forward, module)
            module._rora_prior_capture_patched = True
            module._rora_prior_capture_calls = 0
            module.rora_prior_last_attention = None
            module.rora_prior_last_debug = {}
            patched += 1
    return patched


def _rora_attention_modules_by_layer(model: Any) -> dict[int, Any]:
    modules: dict[int, Any] = {}
    ordered_idx = 0
    for module in model.modules():
        if (
            bool(getattr(module, "_rora_prior_capture_patched", False))
            or hasattr(module, "rora_prior_last_attention")
            or module.__class__.__name__ == "RoRACaptureLlamaAttention"
        ):
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is None:
                layer_idx = ordered_idx
            modules[int(layer_idx)] = module
            ordered_idx += 1
    return modules


def _rora_prompt_to_input_ids(tokenizer: Any, prompt: str, prompt_style: str) -> torch.Tensor:
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    style = str(prompt_style).lower()
    if style == "plain":
        full_prompt = DEFAULT_IMAGE_TOKEN + "\n" + str(prompt)
    elif style == "llava_v1":
        conv = conv_templates["llava_v1"].copy()
        # Match llava.eval.model_vqa_loader and run_llava_rora:
        # the image marker is the first user token after "USER:", so visual
        # tokens start at fast_v_sys_length=35 for LLaVA-1.5/Vicuna v1.
        inp = DEFAULT_IMAGE_TOKEN + "\n" + str(prompt)
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()
    else:
        raise ValueError(f"unsupported prompt style: {prompt_style}")
    return tokenizer_image_token(full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")


def collect_prompt_layer_attentions(
    tokenizer: Any,
    model: Any,
    image_processor: Any,
    *,
    image_path: str,
    prompt: str,
    prompt_style: str,
    layer_indices: list[int],
    visual_token_length: int = 576,
    debug_image_features: bool = False,
    image_dtype: torch.dtype = torch.float16,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    from llava.constants import IMAGE_TOKEN_INDEX

    image_tensor = _load_image_tensor(image_path, image_processor, model, dtype=image_dtype)
    device = next(model.parameters()).device
    image_debug: dict[str, Any] = {
        "image_tensor_shape": [int(x) for x in image_tensor.shape],
        "image_tensor_finite_ratio": float(torch.isfinite(image_tensor).float().mean().item()),
    }
    with torch.no_grad():
        encoded = model.encode_images(image_tensor)
    feature_tensor = encoded[0] if isinstance(encoded, (tuple, list)) else encoded
    pre_projector_tensor = encoded[2] if isinstance(encoded, (tuple, list)) and len(encoded) > 2 else None
    if bool(debug_image_features):
        image_debug.update(
            {
                "encode_images_type": type(encoded).__name__,
                "image_tensor_dtype": str(image_tensor.dtype),
                "image_features_shape": [int(x) for x in feature_tensor.shape],
                "image_features_dtype": str(feature_tensor.dtype),
                "image_features_finite_ratio": float(torch.isfinite(feature_tensor).float().mean().item()),
                "image_features_nan_count": int(torch.isnan(feature_tensor).sum().item()),
                "image_features_abs_max": float(
                    torch.nan_to_num(feature_tensor.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
                ),
            }
        )
        if torch.is_tensor(pre_projector_tensor):
            image_debug.update(
                {
                    "pre_projector_shape": [int(x) for x in pre_projector_tensor.shape],
                    "pre_projector_dtype": str(pre_projector_tensor.dtype),
                    "pre_projector_finite_ratio": float(torch.isfinite(pre_projector_tensor).float().mean().item()),
                    "pre_projector_nan_count": int(torch.isnan(pre_projector_tensor).sum().item()),
                    "pre_projector_abs_max": float(
                        torch.nan_to_num(pre_projector_tensor.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
                    ),
                }
            )
    input_ids = _rora_prompt_to_input_ids(tokenizer, prompt, prompt_style).unsqueeze(0).to(device)
    where = torch.nonzero(input_ids[0] == IMAGE_TOKEN_INDEX, as_tuple=False).flatten()
    if int(where.numel()) == 0:
        raise RuntimeError("IMAGE_TOKEN_INDEX not found in prompt")
    image_pos = int(where[0].item())
    visual_start = int(image_pos)
    image_features_single = feature_tensor[0]
    visual_token_length = int(image_features_single.shape[0])
    visual_end = visual_start + int(visual_token_length)

    embed_tokens = model.get_model().embed_tokens
    text_before_ids = input_ids[0, :image_pos]
    text_after_ids = input_ids[0, image_pos + 1 :]
    with torch.no_grad():
        text_before = embed_tokens(text_before_ids)
        text_after = embed_tokens(text_after_ids)
    image_features_single = image_features_single.to(device=text_before.device, dtype=text_before.dtype)
    manual_image_features_finite_ratio = float(torch.isfinite(image_features_single).float().mean().item())
    manual_image_features_abs_max = float(
        torch.nan_to_num(image_features_single.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
    )
    inputs_embeds = torch.cat([text_before, image_features_single, text_after], dim=0).unsqueeze(0)
    attention_mask = torch.ones(
        (1, int(inputs_embeds.shape[1])),
        dtype=torch.bool,
        device=inputs_embeds.device,
    )
    position_ids = torch.arange(
        int(inputs_embeds.shape[1]),
        dtype=torch.long,
        device=inputs_embeds.device,
    ).unsqueeze(0)

    if bool(debug_image_features):
        with torch.no_grad():
            first_norm = model.model.layers[0].input_layernorm(inputs_embeds)
        prep_visual = inputs_embeds[:, visual_start:visual_end]
        norm_visual = first_norm[:, visual_start:visual_end]
        manual_diff = prep_visual[0].float() - image_features_single.float()
        image_debug.update(
            {
                "prepared_embeds_source": "manual_single_image_prompt",
                "manual_text_before_len": int(text_before.shape[0]),
                "manual_text_after_len": int(text_after.shape[0]),
                "manual_image_features_finite_ratio": manual_image_features_finite_ratio,
                "manual_image_features_abs_max": manual_image_features_abs_max,
                "manual_visual_diff_abs_max": float(
                    torch.nan_to_num(manual_diff, nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
                ),
                "prepared_embeds_shape": [int(x) for x in inputs_embeds.shape],
                "prepared_embeds_dtype": str(inputs_embeds.dtype),
                "prepared_embeds_finite_ratio": float(torch.isfinite(inputs_embeds).float().mean().item()),
                "prepared_visual_finite_ratio": float(torch.isfinite(prep_visual).float().mean().item()),
                "prepared_visual_abs_max": float(
                    torch.nan_to_num(prep_visual.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
                ),
                "first_norm_finite_ratio": float(torch.isfinite(first_norm).float().mean().item()),
                "first_norm_visual_finite_ratio": float(torch.isfinite(norm_visual).float().mean().item()),
                "first_norm_visual_abs_max": float(
                    torch.nan_to_num(norm_visual.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
                ),
                "prepared_attention_mask_shape": [int(x) for x in attention_mask.shape],
                "prepared_position_ids_shape": [int(x) for x in position_ids.shape],
            }
        )
    with torch.no_grad():
        outputs = model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=True,
            output_hidden_states=False,
            return_dict=True,
            use_cache=False,
        )
    attentions = outputs.attentions
    if attentions is None:
        raise RuntimeError("model did not return attentions")
    rora_modules = _rora_attention_modules_by_layer(model)
    rora_ready_count = sum(1 for module in rora_modules.values() if getattr(module, "rora_prior_last_attention", None) is not None)
    rora_call_count = sum(int(getattr(module, "_rora_prior_capture_calls", 0)) for module in rora_modules.values())
    layer_tensors: dict[int, torch.Tensor] = {}
    layer_stats: dict[str, Any] = {}
    for requested in layer_indices:
        layer = int(requested)
        actual = len(attentions) + layer if layer < 0 else layer
        actual = max(0, min(actual, len(attentions) - 1))
        captured = getattr(rora_modules.get(actual), "rora_prior_last_attention", None)
        source = "rora_prior_last_attention" if captured is not None else "outputs.attentions"
        raw_source = captured if captured is not None else attentions[actual]
        raw = raw_source.detach().float().cpu()
        raw_tensor = raw.unsqueeze(0) if raw.ndim == 3 else raw
        row = raw_tensor.mean(dim=1)[0][-1]
        visual = row[visual_start:visual_end] if visual_end <= int(row.numel()) else row[:0]
        layer_stats[str(requested)] = {
            "actual_layer": int(actual),
            "attention_source": source,
            "capture_debug": dict(getattr(rora_modules.get(actual), "rora_prior_last_debug", {}) or {}),
            "raw_shape": [int(x) for x in raw_tensor.shape],
            "raw_finite_ratio": float(torch.isfinite(raw_tensor).float().mean().item()),
            "raw_nan_count": int(torch.isnan(raw_tensor).sum().item()),
            "last_row_finite_ratio": float(torch.isfinite(row).float().mean().item()),
            "last_row_sum_nan_to_num": float(torch.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0).sum().item()),
            "visual_finite_ratio": float(torch.isfinite(visual).float().mean().item()) if int(visual.numel()) else 0.0,
            "visual_sum_nan_to_num": float(torch.nan_to_num(visual, nan=0.0, posinf=0.0, neginf=0.0).sum().item())
            if int(visual.numel())
            else 0.0,
            "visual_max_nan_to_num": float(torch.nan_to_num(visual, nan=0.0, posinf=0.0, neginf=0.0).max().item())
            if int(visual.numel())
            else 0.0,
        }
        layer_tensors[int(requested)] = _coerce_rora_attention(raw)
    meta = {
        "image_path": image_path,
        "prompt_style": str(prompt_style),
        "text_len": int(input_ids.numel()),
        "visual_start": visual_start,
        "visual_end": visual_end,
        "visual_len": int(visual_token_length),
        "num_layers": int(len(attentions)),
        "num_heads": int(next(iter(layer_tensors.values())).shape[1]) if layer_tensors else 0,
        "seq_len": int(next(iter(layer_tensors.values())).shape[-1]) if layer_tensors else 0,
        "image_debug": image_debug,
        "rora_module_count": int(len(rora_modules)),
        "rora_ready_count": int(rora_ready_count),
        "rora_call_count": int(rora_call_count),
        "layer_stats": layer_stats,
    }
    if meta["visual_end"] > meta["seq_len"]:
        raise RuntimeError(
            f"visual span out of range start={meta['visual_start']} end={meta['visual_end']} seq={meta['seq_len']}"
        )
    return layer_tensors, meta


def _synthetic_attention(sample_idx: int, layer_idx: int, heads: int = 2, seq_len: int = 10) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1009 + int(sample_idx) * 97 + int(layer_idx))
    tensor = torch.rand((1, heads, seq_len, seq_len), generator=generator).float()
    tensor = tensor / tensor.sum(dim=-1, keepdim=True).clamp_min(1e-7)
    return tensor


def _update_running_average(
    sums: dict[int, torch.Tensor],
    counts: dict[int, int],
    layer_tensors: dict[int, torch.Tensor],
) -> None:
    for layer, tensor in layer_tensors.items():
        tensor = _coerce_rora_attention(tensor).float()
        if layer not in sums:
            sums[layer] = torch.zeros_like(tensor)
            counts[layer] = 0
        if tuple(sums[layer].shape) != tuple(tensor.shape):
            raise ValueError(
                f"layer {layer} attention shape mismatch: expected={tuple(sums[layer].shape)} got={tuple(tensor.shape)}"
            )
        sums[layer] += tensor
        counts[layer] += 1


def build_rora_attention_prior(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    if str(out_dir).endswith("AUTO"):
        stamp = datetime.now().strftime("rora_avg_attn_%Y%m%d_%H%M%S")
        out_dir = Path("outputs") / "rora_avg_attention" / "llava-v1.5-7b" / stamp
    for sub in ["avg_attn", "tensors", "arrays", "heatmaps", "logs", "manifests"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    json_dump(out_dir / "config.yaml", vars(args))
    json_dump(out_dir / "prompts.json", {"generic": args.prompt})

    layers = parse_layers(args.layers)
    rows = load_manifest(
        Path(args.image_list),
        image_root=Path(args.image_root) if args.image_root else None,
        limit=int(args.num_samples),
        seed=int(args.seed),
    )
    with (out_dir / "manifests" / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    bundle = None
    patched_attention_modules = 0
    if not bool(args.synthetic_smoke):
        bundle = _load_rora_model_bundle(args.model_path, args.device, load_4bit=bool(args.load_4bit))
        _tokenizer, model, _image_processor = bundle
        model.config.rora_visual_enable = False
        model.config.rora_visual_mode = "rora_prior_attention"
        model.config.rora_visual_keep_tokens = None
        model.config.rora_visual_keep_rate = 1.0
        image_dtype = torch.float16
        if str(args.vision_dtype).lower() == "float32":
            model.get_vision_tower().to(dtype=torch.float32)
            model.get_model().mm_projector.to(dtype=torch.float32)
            image_dtype = torch.float32
        patched_attention_modules = apply_rora_attention_capture_patch(model)
    else:
        image_dtype = torch.float16

    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    failed = 0
    metas: list[dict[str, Any]] = []
    started = time.perf_counter()
    for i, row in enumerate(rows):
        try:
            if bool(args.synthetic_smoke):
                layer_tensors = {layer: _synthetic_attention(i, layer) for layer in layers}
                meta = {
                    "image_path": row.get("image_path", ""),
                    "text_len": 10,
                    "visual_start": 1,
                    "visual_end": 5,
                    "visual_len": 4,
                    "num_layers": max(layers) + 1 if layers else 0,
                    "num_heads": 2,
                    "seq_len": 10,
                    "source": "synthetic_smoke",
                }
            else:
                tokenizer, model, image_processor = bundle  # type: ignore[misc]
                layer_tensors, meta = collect_prompt_layer_attentions(
                    tokenizer,
                    model,
                    image_processor,
                    image_path=row["image_path"],
                    prompt=str(args.prompt),
                    prompt_style=str(args.prompt_style),
                    layer_indices=layers,
                    visual_token_length=int(args.visual_token_length),
                    debug_image_features=bool(args.debug_image_features),
                    image_dtype=image_dtype,
                )
            _update_running_average(sums, counts, layer_tensors)
            metas.append(meta)
            jsonl_append(
                out_dir / "logs" / "per_sample_stats.jsonl",
                {
                    "sample_id": row.get("sample_id", ""),
                    "image_path": row.get("image_path", ""),
                    "meta": meta,
                },
            )
        except Exception as exc:
            failed += 1
            jsonl_append(out_dir / "logs" / "failed_samples.jsonl", {"sample": row, "error": repr(exc)})
        if (i + 1) % max(1, int(args.log_every)) == 0:
            print(
                f"[RoRA-Prior] processed={i+1}/{len(rows)} failed={failed} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    if not sums:
        raise RuntimeError("no RoRA attention-prior samples were processed")

    summaries: dict[str, Any] = {}
    visual_starts = sorted({int(m["visual_start"]) for m in metas})
    visual_lens = sorted({int(m["visual_len"]) for m in metas})
    if len(visual_starts) != 1 or len(visual_lens) != 1:
        raise RuntimeError(f"inconsistent visual spans starts={visual_starts} lens={visual_lens}")
    visual_start = int(visual_starts[0])
    visual_len = int(visual_lens[0])
    for layer in sorted(sums):
        official = (sums[layer] / float(max(1, counts[layer]))).contiguous()
        visual = visual_bias_vector_from_official_tensor(
            official,
            visual_start=visual_start,
            visual_len=visual_len,
        )
        visual_norm = _normalize(visual.clamp_min(float(args.eps)), eps=float(args.eps))
        torch.save(official.float().cpu(), out_dir / "avg_attn" / f"layer_{layer}.pt")
        torch.save(official.float().cpu(), out_dir / "tensors" / f"layer_{layer}_official.pt")
        torch.save(visual.float().cpu(), out_dir / "tensors" / f"layer_{layer}_visual.pt")
        torch.save(visual_norm.float().cpu(), out_dir / "tensors" / f"layer_{layer}_visual_norm.pt")
        np.save(out_dir / "arrays" / f"layer_{layer}_visual.npy", visual.float().cpu().numpy())
        np.save(out_dir / "arrays" / f"layer_{layer}_visual_norm.npy", visual_norm.float().cpu().numpy())
        if int(visual_len) == 576:
            _save_heatmap_png(out_dir / "heatmaps" / f"layer_{layer}_visual_norm.png", visual_norm, f"layer_{layer}_visual_norm")
        summaries[str(layer)] = {
            "count": int(counts[layer]),
            "official_shape": [int(x) for x in official.shape],
            "visual_shape": [int(x) for x in visual.shape],
            "visual_sum": float(visual.sum().item()),
            "visual_norm_sum": float(visual_norm.sum().item()),
            "visual_min": float(visual.min().item()),
            "visual_max": float(visual.max().item()),
            "visual_entropy_norm": _entropy(visual_norm),
        }

    summary = {
        "num_images": int(sum(counts.values()) // max(1, len(counts))),
        "num_requested": int(len(rows)),
        "num_failed": int(failed),
        "source": "synthetic_smoke" if bool(args.synthetic_smoke) else "llava_language_self_attention",
        "prompt": str(args.prompt),
        "prompt_style": str(args.prompt_style),
        "attention_capture": "rora_manual_qk_softmax",
        "patched_attention_modules": int(patched_attention_modules),
        "layers": layers,
        "visual_start": visual_start,
        "visual_len": visual_len,
        "layer_summaries": summaries,
        "elapsed_sec": float(time.perf_counter() - started),
    }
    json_dump(out_dir / "calibration_summary.json", summary)
    json_dump(out_dir / "logs" / "calibration_summary.json", summary)
    print(f"[RoRA-Prior] wrote {out_dir}", flush=True)
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the RoRA attention prior from calibration images.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--image-list", required=True)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--out-dir", default="AUTO")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--layers", default="1", help="Comma-separated LLM attention layer indices to average.")
    parser.add_argument("--prompt", default=GENERIC_PROMPT)
    parser.add_argument("--prompt-style", default="llava_v1", choices=("llava_v1", "plain"))
    parser.add_argument("--visual-token-length", type=int, default=576)
    parser.add_argument("--eps", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--vision-dtype", default="float32", choices=("model", "float32"))
    parser.add_argument("--debug-image-features", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(int(args.seed))
    build_rora_attention_prior(args)


if __name__ == "__main__":
    main()
