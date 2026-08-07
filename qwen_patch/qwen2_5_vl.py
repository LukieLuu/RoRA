import base64
from io import BytesIO
from typing import List, Optional, Tuple, Union

import decord
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    AutoTokenizer,
)
import sys
from pathlib import Path
import os

_qwen_root = os.environ.get("QWEN_ROOT")
if _qwen_root:
    sys.path.insert(0, _qwen_root)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Qwen2_5-VL"))
from Qwen2_5VL_RoRA import Qwen2_5_VLForConditionalGeneration
from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
try:
    from lmms_eval.models.model_utils.load_video import read_video_pyav_base64
except ImportError:
    read_video_pyav_base64 = None

import logging
logging.basicConfig(level=logging.ERROR)

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    eval_logger.warning("Failed to import qwen_vl_utils; Please install it via `pip install qwen-vl-utils`")

def configure_RoRA(model, config):

    if config['Sparse']:
        model.config.text_config.RoRA_config = config

    else:
        model.config.text_config.RoRA_config = None

    language_model = getattr(getattr(model, "model", None), "language_model", None)
    if language_model is not None:
        language_model.config.RoRA_config = model.config.text_config.RoRA_config


@register_model("qwen2_5_vl")
class Qwen2_5_VL(lmms):
    """
    Qwen2.5_VL Model
    "https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct"
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache=True,
        use_flash_attention_2: Optional[bool] = False,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        max_num_frames: int = 32,
        use_custom_video_loader: Optional[bool] = False,
        fps: Optional[float] = None,  # Only applicable if use_custom_video_loader is True
        max_image_size: Optional[int] = None,  # Only applicable if use_custom_video_loader is True

        attn_implementation="flash_attention_2",
        Sparse=True,
        pruned_layer=2,
        image_token_start_index=0,
        image_token_length=0,
        max_num_trunction=0,
        reduction_ratio=0.778,
        core_image_token=4,
        core_text_token=4,
        pruner_method: str = "rora",
        rora_prior_path: Optional[str] = None,
        rora_similarity_threshold: float = 0.8,
        rora_graph_core_ratio: float = 0.7,
        rora_spatial_weight: float = 0.0,
        rora_core_ratio: float = 0.65,
        rora_aar_anchor_count: int = 24,
        rora_aar_radius: int = 2,
        rora_aar_weight: float = 0.05,
        rora_aar_inside_value: float = 0.25,
        rora_aar_outside_value: float = 1.0,
        rora_use_graph_mask: bool = True,
        rora_detail_count: int = 4,
        rora_detail_aar_gate: float = 0.20,
        rora_detail_repair_weight: float = 0.0,
        rora_detail_candidate_pool: int = 0,
        rora_detail_graph_safe: bool = False,
        rora_obj_prior_path: Optional[str] = None,
        rora_object_prior_weight: float = 0.0025,
        rora_fig_export_dir: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        self.use_custom_video_loader = use_custom_video_loader
        self.fps = fps
        # if self.fps and not self.use_custom_video_loader:
        #     raise ValueError("FPS is only applicable if use_custom_video_loader is True")
        self.max_image_size = max_image_size
        if self.max_image_size and not self.use_custom_video_loader:
            raise ValueError("max_image_size is only applicable if use_custom_video_loader is True")

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        if use_flash_attention_2:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                pretrained,
                torch_dtype=torch.bfloat16,
                device_map=self.device_map,
                attn_implementation="flash_attention_2",
            ).eval()
        else:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(pretrained, torch_dtype="auto", device_map=self.device_map).eval()
        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.max_num_frames = max_num_frames
        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)

        RoRA_config = {
            "Sparse": Sparse,
            "pruner_method": pruner_method,
            "K": pruned_layer,
            "image_token_start_index": image_token_start_index,
            "image_token_length": image_token_length,
            "max_num_trunction": max_num_trunction,
            "reduction_ratio": reduction_ratio,
            "core_image_token": core_image_token,
            "core_text_token": core_text_token,
            "rora_prior_path": rora_prior_path,
            "rora_similarity_threshold": rora_similarity_threshold,
            "rora_graph_core_ratio": rora_graph_core_ratio,
            "rora_spatial_weight": rora_spatial_weight,
            "rora_core_ratio": rora_core_ratio,
            "rora_aar_anchor_count": rora_aar_anchor_count,
            "rora_aar_radius": rora_aar_radius,
            "rora_aar_weight": rora_aar_weight,
            "rora_aar_inside_value": rora_aar_inside_value,
            "rora_aar_outside_value": rora_aar_outside_value,
            "rora_use_graph_mask": rora_use_graph_mask,
            "rora_detail_count": rora_detail_count,
            "rora_detail_aar_gate": rora_detail_aar_gate,
            "rora_detail_repair_weight": rora_detail_repair_weight,
            "rora_detail_candidate_pool": rora_detail_candidate_pool,
            "rora_detail_graph_safe": rora_detail_graph_safe,
            "rora_obj_prior_path": rora_obj_prior_path,
            "rora_object_prior_weight": rora_object_prior_weight,
            "rora_fig_export_dir": rora_fig_export_dir or os.environ.get("RORA_FIG_EXPORT_DIR"),
        }
        configure_RoRA(self._model, RoRA_config) # HACK



        self._config = self.model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for Qwen2.5_VL")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        # we group requests by their generation_kwargs,
        # so that we don't try to execute e.g. greedy sampling and temp=0.8 sampling
        # in the same batch.
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            visuals = self.flatten(visuals)

            gen_kwargs = all_gen_kwargs[0]

            # Set default values for until and max_new_tokens
            until = [self.tokenizer.decode(self.eot_token_id)]

            # Update values from gen_kwargs if present
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(f"Expected `gen_kwargs['until']` to be of type Union[str,list] but got {type(until)}")

            # if isinstance(contexts, tuple):
            #     contexts = list(contexts)

            # for i in range(len(contexts)):
            #     for j in range(32):
            #         if f"<image {j}>" in contexts[i]:
            #             contexts[i] = contexts[i].replace(f"<image {j}>", "<image>")
            #         if f"\\<image {j}\\>" in contexts[i]:
            #             contexts[i] = contexts[i].replace(f"\\<image {j}\\>", "<image>")
            # if "<image>" in contexts[i]:
            #     contexts[i] = contexts[i].replace("<image>", "")
            # print(contexts[i])

            # for i in range(len(contexts)):
            #     if "<image>" in contexts[i]:
            #         contexts[i] = contexts[i].replace("<image>", "")

            messages = []
            processed_visuals = []
            for i, context in enumerate(contexts):
                # context += "\nPlease think step by step."
                # if "<image>" in context:
                #     context = context.replace("<image>", "")

                message = [{"role": "system", "content": "You are a helpful assistant."}]

                if len(visuals) > 0:
                    visual = visuals[i] if i < len(visuals) else None
                    if isinstance(visual, str) and visual.endswith((".mp4", ".avi", ".mov")):  # Video file
                        if self.use_custom_video_loader:
                            if read_video_pyav_base64 is None:
                                raise ImportError("read_video_pyav_base64 is unavailable in this lmms-eval checkout")
                            visual = read_video_pyav_base64(visual, num_frm=self.max_num_frames, fps=self.fps, img_format="JPEG", max_image_size=self.max_image_size)
                            image_contents = list(map(lambda x: f"data:image/jpeg;base64,{x}", visual))
                            message.append({"role": "user", "content": [{"type": "video", "video": image_contents}, {"type": "text", "text": context}]})
                        else:
                            vr = decord.VideoReader(visual)
                            first_frame = vr[0].asnumpy()
                            height, width = first_frame.shape[:2]
                            # max_pixels = height * width
                            message.append({"role": "user", "content": [{"type": "video", "video": visual, "max_pixels": 360 * 420}, {"type": "text", "text": context}]})
                    elif isinstance(visual, Image.Image):  # Single image
                        base64_image = visual.convert("RGB")
                        buffer = BytesIO()
                        base64_image.save(buffer, format="JPEG")
                        base64_bytes = base64.b64encode(buffer.getvalue())
                        base64_string = base64_bytes.decode("utf-8")
                        message.append({"role": "user", "content": [{"type": "image", "image": f"data:image/jpeg;base64,{base64_string}"}, {"type": "text", "text": context}]})
                    elif isinstance(visual, (list, tuple)) and all(isinstance(v, Image.Image) for v in visual):  # Multiple images
                        image_content = []
                        for v in visual:
                            base64_image = v.convert("RGB")
                            buffer = BytesIO()
                            base64_image.save(buffer, format="JPEG")
                            base64_bytes = base64.b64encode(buffer.getvalue())
                            base64_string = base64_bytes.decode("utf-8")
                            image_content.append({"type": "image", "image": f"data:image/jpeg;base64,{base64_string}"})
                        message.append({"role": "user", "content": image_content + [{"type": "text", "text": context}]})
                    else:
                        message.append({"role": "user", "content": [{"type": "text", "text": context}]})
                else:
                    message.append({"role": "user", "content": [{"type": "text", "text": context}]})

                messages.append(message)
            # print("message")

            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=text,
                images=image_inputs,
                videos=video_inputs,
                # fps=self.fps,
                padding=True,
                return_tensors="pt",
            )

            if self.device_map == "auto":
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to(self.device)

            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 4096
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1

            pad_token_id = self.tokenizer.pad_token_id

    
            if self.config.text_config.RoRA_config is not None:
                # HACK
                image_token_start_index = inputs.input_ids.tolist()[0].index(151655)
                image_token_end_index = inputs.input_ids.tolist()[0].index(151653)
                image_token_length = image_token_end_index - image_token_start_index
                self.config.text_config.RoRA_config['image_token_start_index'] = image_token_start_index
                self.config.text_config.RoRA_config['image_token_length'] = image_token_length
                self.config.text_config.RoRA_config.pop("_fig_image", None)
                self.config.text_config.RoRA_config.pop("_fig_metadata", None)
                fig_export_dir = self.config.text_config.RoRA_config.get("rora_fig_export_dir") or os.environ.get("RORA_FIG_EXPORT_DIR")
                if fig_export_dir:
                    fig_image = None
                    if len(visuals) > 0:
                        first_visual = visuals[0]
                        if isinstance(first_visual, Image.Image):
                            fig_image = first_visual.copy()
                        elif isinstance(first_visual, (list, tuple)) and first_visual and isinstance(first_visual[0], Image.Image):
                            fig_image = first_visual[0].copy()
                    self.config.text_config.RoRA_config["_fig_image"] = fig_image
                    self.config.text_config.RoRA_config["_fig_metadata"] = {
                        "task": task,
                        "split": split,
                        "doc_id": list(doc_id),
                        "prompt": list(contexts),
                        "source": "qwen2_5_vl.generate_until",
                    }
                # HACK

            cont = self.model.generate(
                **inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=pad_token_id,
                do_sample=True if gen_kwargs["temperature"] > 0 else False,
                temperature=gen_kwargs["temperature"],
                top_p=gen_kwargs["top_p"],
                num_beams=gen_kwargs["num_beams"],
                max_new_tokens=4096,
                use_cache=self.use_cache,
            )
            if self.config.text_config.RoRA_config is not None:
                self.config.text_config.RoRA_config.pop("_fig_image", None)
                self.config.text_config.RoRA_config.pop("_fig_metadata", None)

            generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
            answers = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            
            print(f"answers: {answers}")
            
            for i, ans in enumerate(answers):
                answers[i] = ans

            for ans, context in zip(answers, contexts):
                res.append(ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
                pbar.update(1)
            # reorder this group of results back to original unsorted form
        res = re_ords.get_original(res)

        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
