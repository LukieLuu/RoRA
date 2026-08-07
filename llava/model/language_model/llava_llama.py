#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from ..qattn_hook import build_qattn_contexts_from_outputs, infer_qattn_spans, is_qattn_mode


class LlavaConfig(LlamaConfig):
    model_type = "llava_llama"


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModel, self).__init__(config)


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def _build_qattn_contexts_for_prompt(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        images: torch.FloatTensor,
        image_sizes: Optional[torch.Tensor],
    ):
        if input_ids is None:
            raise ValueError("qattn hook requires input_ids")
        saved = {}
        for name in ("holov_mode", "holov_keep_tokens", "holov_keep_rate"):
            saved[name] = (hasattr(self.config, name), getattr(self.config, name, None))
        started = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        ended = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        wall_start = None
        try:
            self.config.holov_mode = "no_prune"
            self.config.holov_keep_tokens = None
            self.config.holov_keep_rate = 1.0
            if started is not None:
                started.record()
            else:
                import time

                wall_start = time.perf_counter()
            (
                _input_ids,
                full_position_ids,
                full_attention_mask,
                _past_key_values,
                full_inputs_embeds,
                _labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes,
            )
            outputs = super().forward(
                input_ids=None,
                attention_mask=full_attention_mask,
                position_ids=full_position_ids,
                past_key_values=None,
                inputs_embeds=full_inputs_embeds,
                labels=None,
                use_cache=False,
                output_attentions=True,
                output_hidden_states=False,
                return_dict=True,
            )
            if outputs.attentions is None:
                raise ValueError("language model did not return attentions")
            if ended is not None:
                ended.record()
                torch.cuda.synchronize()
                hook_ms = float(started.elapsed_time(ended))
            else:
                import time

                hook_ms = (time.perf_counter() - wall_start) * 1000.0 if wall_start is not None else 0.0
            spans = infer_qattn_spans(
                input_ids,
                attention_mask,
                full_attention_mask,
                full_seq_len=int(full_inputs_embeds.shape[1]),
                tokenizer_padding_side=getattr(self.config, "tokenizer_padding_side", "right"),
            )
            contexts = build_qattn_contexts_from_outputs(
                outputs.attentions,
                spans,
                layer=int(getattr(self.config, "qattn_layer", -1)),
                eps=float(getattr(self.config, "qattn_eps", 1e-7)),
                attention_hook_ms=hook_ms,
            )
            print(
                "[QATTN-HOOK] "
                f"status=ok contexts={len(contexts)} "
                f"num_visual_tokens={contexts[0].get('num_visual_tokens', 0) if contexts else 0} "
                f"num_question_tokens={contexts[0].get('num_question_tokens', 0) if contexts else 0} "
                f"attn_layer={contexts[0].get('attn_layer', -1) if contexts else -1} "
                f"attention_hook_ms={hook_ms:.3f}",
                flush=True,
            )
            return contexts
        finally:
            for name, (existed, value) in saved.items():
                if existed:
                    setattr(self.config, name, value)
                elif hasattr(self.config, name):
                    delattr(self.config, name)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes
            )

        # Prepare kwargs for parent forward, including cache_position and other new parameters
        forward_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "inputs_embeds": inputs_embeds,
            "labels": labels,
            "use_cache": use_cache,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "return_dict": return_dict,
        }
        
        # Add cache_position if provided (for newer transformers versions)
        if cache_position is not None:
            forward_kwargs["cache_position"] = cache_position
        
        # Add any other kwargs that might be passed
        forward_kwargs.update(kwargs)

        return super().forward(**forward_kwargs)

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        # Get input_ids from kwargs if inputs is None
        if inputs is None:
            inputs = kwargs.pop("input_ids", None)
        
        if images is not None:
            if is_qattn_mode(getattr(self.config, "holov_mode", None)):
                try:
                    self._qattn_contexts = self._build_qattn_contexts_for_prompt(
                        inputs,
                        attention_mask,
                        position_ids,
                        images,
                        image_sizes,
                    )
                except Exception as exc:
                    self._qattn_contexts = None
                    print(
                        "[QATTN-HOOK] "
                        f"status=failed reason={exc.__class__.__name__} message={str(exc)}",
                        flush=True,
                    )
            else:
                self._qattn_contexts = None
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes
            )
        else:
            if inputs is None:
                raise ValueError("Either `inputs` (or `input_ids` in kwargs) or `images` must be provided")
            inputs_embeds = self.get_model().embed_tokens(inputs)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs['images'] = images
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs

AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
