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


from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from llava.mm_utils import get_anyres_image_grid_shape

from .utils import HoloV
class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            if 'unpad' in getattr(config, 'mm_patch_merge_type', ''):
                self.image_newline = nn.Parameter(
                    torch.empty(config.hidden_size, dtype=self.dtype)
                )

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter
        mm_patch_merge_type = model_args.mm_patch_merge_type

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)

            if 'unpad' in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.image_newline = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding:current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding:current_width - padding]

    return unpadded_tensor


def _block_diag_routing(routes):
    routes = [route for route in routes if torch.is_tensor(route)]
    if not routes:
        return None
    if len(routes) == 1:
        return routes[0]
    layers = routes[0].shape[0]
    total = sum(route.shape[-1] for route in routes)
    out = routes[0].new_zeros((layers, total, total))
    cursor = 0
    for route in routes:
        if route.shape[0] != layers or route.ndim != 3:
            return None
        width = route.shape[-1]
        out[:, cursor:cursor + width, cursor:cursor + width] = route
        cursor += width
    return out


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    # image_attentions
    def encode_images(self, images):
        vision_tower = self.get_model().get_vision_tower()
        setattr(vision_tower, "marc_attention_layers", getattr(self.config, "marc_attention_layers", "-9,-5,-2"))
        setattr(vision_tower, "argh_attention_layers", getattr(self.config, "argh_attention_layers", "-9:-5:-2"))
        setattr(vision_tower, "holov_mode", getattr(self.config, "holov_mode", "original"))
        vision_outputs = vision_tower(images)
        if isinstance(vision_outputs, (list, tuple)) and len(vision_outputs) == 5:
            image_features, image_attentions, marc_multi_features, marc_multi_attentions, argh_routing_attentions = vision_outputs
        elif isinstance(vision_outputs, (list, tuple)) and len(vision_outputs) == 4:
            image_features, image_attentions, marc_multi_features, marc_multi_attentions = vision_outputs
            argh_routing_attentions = None
        else:
            image_features, image_attentions = vision_outputs
            marc_multi_features, marc_multi_attentions = None, None
            argh_routing_attentions = None
        pre_projector_features = image_features
        image_attentions = image_attentions.mean(dim=1).float()
        image_features = self.get_model().mm_projector(image_features)
        if str(getattr(self.config, "holov_mode", "original") or "original").lower() == "d2_avg_attention":
            image_features = image_features.to(dtype=self.get_model().embed_tokens.weight.dtype)
        return image_features, image_attentions, pre_projector_features, marc_multi_attentions, marc_multi_features, argh_routing_attentions

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        images, image_sizes=None
    ):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
            concat_images = torch.cat([image for image in images], dim=0)
            image_features, image_attns, image_preprojs, image_marc_attns, image_marc_features, image_argh_routes = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            image_attns = torch.split(image_attns, split_sizes, dim=0)
            image_preprojs = torch.split(image_preprojs, split_sizes, dim=0)
            image_marc_attns = torch.split(image_marc_attns, split_sizes, dim=0) if torch.is_tensor(image_marc_attns) else [None] * len(split_sizes)
            image_marc_features = torch.split(image_marc_features, split_sizes, dim=0) if torch.is_tensor(image_marc_features) else [None] * len(split_sizes)
            image_argh_routes = torch.split(image_argh_routes, split_sizes, dim=0) if torch.is_tensor(image_argh_routes) else [None] * len(split_sizes)
            
            mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
            image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
            if mm_patch_merge_type == 'flat':
                image_features = [x.flatten(0, 1) for x in image_features]
                image_attns = [x.flatten(0, 1) for x in image_attns]
                image_preprojs = [x.flatten(0, 1) for x in image_preprojs]
                image_marc_attns = [
                    x.permute(1, 0, 2).flatten(1, 2) if torch.is_tensor(x) else None
                    for x in image_marc_attns
                ]
                image_marc_features = [
                    x.permute(1, 0, 2, 3).flatten(1, 2) if torch.is_tensor(x) else None
                    for x in image_marc_features
                ]
                image_argh_routes = [
                    _block_diag_routing([route for route in x]) if torch.is_tensor(x) else None
                    for x in image_argh_routes
                ]
            elif mm_patch_merge_type.startswith('spatial'):
                new_image_features,new_image_attns,new_image_preprojs,new_image_marc_attns,new_image_marc_features,new_image_argh_routes = [],[],[],[],[],[]
                for image_idx, (image_feature, image_attn, image_preproj, image_marc_attn, image_marc_feature, image_argh_route) in enumerate(zip(image_features, image_attns, image_preprojs, image_marc_attns, image_marc_features, image_argh_routes)):
                    if image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        base_image_attn = image_attn[0]
                        base_image_preproj = image_preproj[0]
                        image_feature = image_feature[1:]
                        image_attn = image_attn[1:]
                        image_preproj = image_preproj[1:]
                        image_marc_attn = image_marc_attn[:, 1:] if torch.is_tensor(image_marc_attn) else None
                        image_marc_feature = image_marc_feature[:, 1:] if torch.is_tensor(image_marc_feature) else None
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]
                        if image_aspect_ratio == 'anyres':
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, self.get_vision_tower().config.image_size)
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                            image_attn = image_attn.view(num_patch_height, num_patch_width, height, width)
                            image_preproj = image_preproj.view(num_patch_height, num_patch_width, height, width, -1)
                            if torch.is_tensor(image_marc_attn):
                                image_marc_attn = image_marc_attn.view(image_marc_attn.shape[0], num_patch_height, num_patch_width, height, width)
                            if torch.is_tensor(image_marc_feature):
                                image_marc_feature = image_marc_feature.view(image_marc_feature.shape[0], num_patch_height, num_patch_width, height, width, -1)
                        else:
                            raise NotImplementedError
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_attn = image_attn.permute(0, 2, 1, 3).contiguous().unsqueeze(0)
                            image_preproj = image_preproj.permute(4, 0, 2, 1, 3).contiguous()
                            if torch.is_tensor(image_marc_attn):
                                image_marc_attn = image_marc_attn.permute(0, 1, 3, 2, 4).contiguous()
                                image_marc_attn = image_marc_attn.flatten(1, 2).flatten(2, 3)
                                image_marc_attn = unpad_image(image_marc_attn, image_sizes[image_idx])
                                image_marc_attn = image_marc_attn.flatten(1, 2)
                            if torch.is_tensor(image_marc_feature):
                                image_marc_feature = image_marc_feature.permute(0, 5, 1, 3, 2, 4).contiguous()
                                image_marc_feature = image_marc_feature.flatten(2, 3).flatten(3, 4)
                                layers = []
                                for layer_feature in image_marc_feature:
                                    layer_feature = unpad_image(layer_feature, image_sizes[image_idx])
                                    layers.append(layer_feature.flatten(1, 2).transpose(0, 1))
                                image_marc_feature = torch.stack(layers, dim=0)
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_attn = image_attn.flatten(1, 2).flatten(2, 3)
                            image_preproj = image_preproj.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            image_attn = unpad_image(image_attn, image_sizes[image_idx])
                            image_preproj = unpad_image(image_preproj, image_sizes[image_idx])
                            # image_feature = torch.cat((
                            #     image_feature,
                            #     self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)
                            # ), dim=-1)
                            # image_attn = torch.cat((
                            #     image_attn,
                            #     torch.zeros(*image_attn.shape[:-1], 1, dtype=torch.float()).to(image_attn.device)
                            # ), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            image_attn = image_attn.flatten(1, 2).squeeze(0)
                            image_preproj = image_preproj.flatten(1, 2).transpose(0, 1)
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            image_attn = image_attn.permute(0, 2, 1, 3).contiguous()
                            image_preproj = image_preproj.permute(0, 2, 1, 3, 4).contiguous()
                            if torch.is_tensor(image_marc_attn):
                                image_marc_attn = image_marc_attn.permute(0, 1, 3, 2, 4).contiguous()
                                image_marc_attn = image_marc_attn.flatten(1, 4)
                            if torch.is_tensor(image_marc_feature):
                                image_marc_feature = image_marc_feature.permute(0, 1, 3, 2, 4, 5).contiguous()
                                image_marc_feature = image_marc_feature.flatten(1, 4)
                            image_feature = image_feature.flatten(0, 3)
                            image_attn = image_attn.flatten(0, 3)
                            image_preproj = image_preproj.flatten(0, 3)
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                        image_attn = torch.cat((base_image_attn, image_attn), dim=0)
                        image_preproj = torch.cat((base_image_preproj, image_preproj), dim=0)
                        if torch.is_tensor(image_marc_attn):
                            base_marc_attn = image_marc_attns[image_idx][:, 0]
                            image_marc_attn = torch.cat((base_marc_attn, image_marc_attn), dim=1)
                        if torch.is_tensor(image_marc_feature):
                            base_marc_feature = image_marc_features[image_idx][:, 0]
                            image_marc_feature = torch.cat((base_marc_feature, image_marc_feature), dim=1)
                    else:
                        image_feature = image_feature[0]
                        image_attn = image_attn[0]
                        image_preproj = image_preproj[0]
                        image_marc_attn = image_marc_attn[:, 0] if torch.is_tensor(image_marc_attn) else None
                        image_marc_feature = image_marc_feature[:, 0] if torch.is_tensor(image_marc_feature) else None
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = image_feature
                            image_attn = image_attn
                            image_preproj = image_preproj
                            # image_feature = torch.cat((
                            #     image_feature,
                            #     self.model.image_newline[None].to(image_feature.device)
                            # ), dim=0)
                            # image_attn = torch.cat((
                            #     image_attn,
                            #     torch.zeros(1, dtype=torch.float()).to(image_attn.device)
                            # ), dim=0)
                    new_image_features.append(image_feature)
                    new_image_attns.append(image_attn)
                    new_image_preprojs.append(image_preproj)
                    new_image_marc_attns.append(image_marc_attn)
                    new_image_marc_features.append(image_marc_feature)
                    new_image_argh_routes.append(None)
                image_features = new_image_features
                image_attns = new_image_attns
                image_preprojs = new_image_preprojs
                image_marc_attns = new_image_marc_attns
                image_marc_features = new_image_marc_features
                image_argh_routes = new_image_argh_routes
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features, image_attns, image_preprojs, image_marc_attns, image_marc_features, image_argh_routes = self.encode_images(images)
        if type(image_features) is not torch.Tensor and len(image_features)>1:
            image_features = torch.cat(image_features, dim=0)
            image_attns = torch.cat(image_attns, dim=0)
            image_preprojs = torch.cat(image_preprojs, dim=0)
            image_marc_attns = torch.cat([x for x in image_marc_attns if torch.is_tensor(x)], dim=1) if any(torch.is_tensor(x) for x in image_marc_attns) else None
            image_marc_features = torch.cat([x for x in image_marc_features if torch.is_tensor(x)], dim=1) if any(torch.is_tensor(x) for x in image_marc_features) else None
            image_argh_routes = None
        elif type(image_features) is not torch.Tensor:
            image_features = torch.cat(image_features, dim=0).unsqueeze(0)
            image_attns = torch.cat(image_attns, dim=0).unsqueeze(0)
            image_preprojs = torch.cat(image_preprojs, dim=0).unsqueeze(0)
            image_marc_attns = torch.cat([x for x in image_marc_attns if torch.is_tensor(x)], dim=1).unsqueeze(0) if any(torch.is_tensor(x) for x in image_marc_attns) else None
            image_marc_features = torch.cat([x for x in image_marc_features if torch.is_tensor(x)], dim=1).unsqueeze(0) if any(torch.is_tensor(x) for x in image_marc_features) else None
            image_argh_routes = _block_diag_routing([x for x in image_argh_routes if torch.is_tensor(x)])
            image_argh_routes = image_argh_routes.unsqueeze(0) if torch.is_tensor(image_argh_routes) else None

        if getattr(self.config, "holov_enable", False):
            keep_tokens = getattr(self.config, "holov_keep_tokens", None)
            if keep_tokens is not None:
                keep_num = int(keep_tokens)
            else:
                keep_rate = float(getattr(self.config, "holov_keep_rate", 64 / image_features.shape[1]))
                keep_num = int(image_features.shape[1] * keep_rate)
            keep_num = max(1, min(image_features.shape[1], keep_num))
            num_patches = int(getattr(self.config, "holov_num_patches", 16))
            holov_mode = str(getattr(self.config, "holov_mode", "original"))
            sor_variant = getattr(self.config, "sor_variant", None)
            tor_variant = getattr(self.config, "tor_variant", None)
            tor_query_weight = float(getattr(self.config, "tor_query_weight", 0.0))
            slr_variant = getattr(self.config, "slr_variant", None)
            slr_query_weight = float(getattr(self.config, "slr_query_weight", 0.0))
            rb_variant = getattr(self.config, "rb_variant", None)
            rb_query_weight = float(getattr(self.config, "rb_query_weight", 0.0))
            sgr_variant = getattr(self.config, "sgr_variant", None)
            sgr_query_weight = float(getattr(self.config, "sgr_w_query", 0.0))
            marc_variant = getattr(self.config, "marc_variant", None)
            dpg_variant = getattr(self.config, "dpg_variant", None)
            d2_variant = getattr(self.config, "d2_variant", None)
            stg_variant = getattr(self.config, "stg_variant", None)
            argh_variant = getattr(self.config, "argh_variant", None)
            holov_text_features = None
            holov_text_token_ids = None
            qsent_modes = {
                "qsent_tag",
                "qsent_tag_holov",
                "query_sentinel_tag",
                "qsent_tag_current",
                "qsent_tag_obj_b1",
                "qsent_tag_obj_b2",
                "qsent_tag_obj_b3",
                "qsent_tag_obj_adaptive_bmax3",
                "qsent_tag_obj_adaptive_safe_drop",
                "qsent_tag_objrel_gqa_b3",
            }
            needs_text_features = (
                holov_mode.lower() in {"tor", "tor_holov"} and tor_query_weight > 0
            ) or (
                holov_mode.lower() in {"slr", "slr_holov"} and slr_query_weight > 0
            ) or (
                holov_mode.lower() in {"rb", "rb_holov", "cond_budget"} and rb_query_weight > 0
            ) or (
                holov_mode.lower() in {"sgr", "sgr_holov"} and sgr_query_weight > 0
            ) or (
                holov_mode.lower() in qsent_modes
            )
            if needs_text_features:
                text_features = []
                text_token_ids = []
                for row_idx in range(input_ids.shape[0]):
                    row_ids = input_ids[row_idx]
                    valid = (row_ids != IMAGE_TOKEN_INDEX) & (row_ids >= 0)
                    if attention_mask is not None:
                        valid = valid & attention_mask[row_idx].bool()
                    text_ids = row_ids[valid]
                    text_token_ids.append(text_ids.to(image_features.device))
                    if text_ids.numel() == 0:
                        text_features.append(torch.zeros((0, image_features.shape[-1]), device=image_features.device, dtype=image_features.dtype))
                    else:
                        text_features.append(self.get_model().embed_tokens(text_ids.to(input_ids.device)).to(image_features.device))
                if len(text_features) == image_features.shape[0]:
                    holov_text_features = text_features
                    holov_text_token_ids = text_token_ids
                elif len(text_features) == 1:
                    holov_text_features = text_features * image_features.shape[0]
                    holov_text_token_ids = text_token_ids * image_features.shape[0]
            if not getattr(self.config, "_holov_logged_token_shape", False):
                print(
                    "[HoloV] visual_token_shape "
                    f"original={image_features.shape[1]} keep={keep_num} keep_rate={keep_num / image_features.shape[1]:.4f} "
                    f"keep_tokens={keep_tokens} "
                    f"num_patches={num_patches} holov_mode={holov_mode} sor_variant={sor_variant} "
                    f"tor_variant={tor_variant} slr_variant={slr_variant} rb_variant={rb_variant} "
                    f"sgr_variant={sgr_variant} marc_variant={marc_variant} dpg_variant={dpg_variant} "
                    f"d2_variant={d2_variant} stg_variant={stg_variant} argh_variant={argh_variant}",
                    flush=True,
                )
                self.config._holov_logged_token_shape = True
            image_features = HoloV(
                image_features,
                image_attns,
                num_patches=num_patches,
                new_image_token_num=keep_num,
                holov_mode=holov_mode,
                sor_variant=sor_variant,
                sor_max_split_crops=int(getattr(self.config, "sor_max_split_crops", 0)),
                sor_tau_split=float(getattr(self.config, "sor_tau_split", 0.55)),
                sor_max_quota_shift=int(getattr(self.config, "sor_max_quota_shift", 2)),
                sor_core_keep_ratio=float(getattr(self.config, "sor_core_keep_ratio", 0.60)),
                sor_ocr_safe=bool(getattr(self.config, "sor_ocr_safe", False)),
                tor_variant=tor_variant,
                tor_base_grid=int(getattr(self.config, "tor_base_grid", 4)),
                tor_min_leaf_size=int(getattr(self.config, "tor_min_leaf_size", 8)),
                tor_max_leaf_count=int(getattr(self.config, "tor_max_leaf_count", 16)),
                tor_core_keep_ratio=float(getattr(self.config, "tor_core_keep_ratio", 0.50)),
                tor_detail_weight=float(getattr(self.config, "tor_detail_weight", 0.35)),
                tor_attention_weight=float(getattr(self.config, "tor_attention_weight", 0.45)),
                tor_hetero_weight=float(getattr(self.config, "tor_hetero_weight", 0.20)),
                tor_query_weight=tor_query_weight,
                tor_ocr_safe=bool(getattr(self.config, "tor_ocr_safe", False)),
                tor_virtual_merge=bool(getattr(self.config, "tor_virtual_merge", False)),
                tor_text_features=holov_text_features,
                slr_variant=slr_variant,
                slr_backbone_tokens=getattr(self.config, "slr_backbone_tokens", None),
                slr_refine_tokens=int(getattr(self.config, "slr_refine_tokens", 16)),
                slr_max_refine_parents=int(getattr(self.config, "slr_max_refine_parents", 2)),
                slr_query_weight=slr_query_weight,
                slr_ocr_safe=bool(getattr(self.config, "slr_ocr_safe", False)),
                slr_evidence_floor=float(getattr(self.config, "slr_evidence_floor", 0.985)),
                slr_text_features=holov_text_features,
                rb_variant=rb_variant,
                rb_base_tokens=int(getattr(self.config, "rb_base_tokens", 128)),
                rb_delta_tokens=int(getattr(self.config, "rb_delta_tokens", 16)),
                rb_trigger_tau=float(getattr(self.config, "rb_trigger_tau", 0.60)),
                rb_subspace_rank=int(getattr(self.config, "rb_subspace_rank", 8)),
                rb_use_preproj=bool(getattr(self.config, "rb_use_preproj", True)),
                rb_query_weight=rb_query_weight,
                rb_detail_weight=float(getattr(self.config, "rb_detail_weight", 0.20)),
                rb_residual_weight=float(getattr(self.config, "rb_residual_weight", 0.35)),
                rb_leaf_weight=float(getattr(self.config, "rb_leaf_weight", 0.10)),
                rb_text_features=holov_text_features,
                rb_pre_projector_tokens=image_preprojs,
                sgr_variant=sgr_variant,
                sgr_rank=int(getattr(self.config, "sgr_rank", 8)),
                sgr_max_swaps=int(getattr(self.config, "sgr_max_swaps", 4)),
                sgr_eps_rec=float(getattr(self.config, "sgr_eps_rec", 0.0)),
                sgr_leverage_floor=float(getattr(self.config, "sgr_leverage_floor", 0.995)),
                sgr_holo_floor=float(getattr(self.config, "sgr_holo_floor", 0.990)),
                sgr_top_p_holov=float(getattr(self.config, "sgr_top_p_holov", 0.60)),
                sgr_top_p_leverage=float(getattr(self.config, "sgr_top_p_leverage", 0.20)),
                sgr_top_p_contribution=float(getattr(self.config, "sgr_top_p_contribution", 0.25)),
                sgr_top_p_detail=float(getattr(self.config, "sgr_top_p_detail", 0.15)),
                sgr_crop_min_leverage_keep=int(getattr(self.config, "sgr_crop_min_leverage_keep", 1)),
                sgr_crop_min_contribution_keep=int(getattr(self.config, "sgr_crop_min_contribution_keep", 1)),
                sgr_eps_band=float(getattr(self.config, "sgr_eps_band", 0.03)),
                sgr_subres_candidate_threshold=float(getattr(self.config, "sgr_subres_candidate_threshold", 0.90)),
                sgr_detail_candidate_threshold=float(getattr(self.config, "sgr_detail_candidate_threshold", 0.90)),
                sgr_w_h=float(getattr(self.config, "sgr_w_h", 0.30)),
                sgr_w_detail=float(getattr(self.config, "sgr_w_detail", 0.30)),
                sgr_w_subres=float(getattr(self.config, "sgr_w_subres", 0.25)),
                sgr_w_query=sgr_query_weight,
                sgr_w_leverage=float(getattr(self.config, "sgr_w_leverage", 0.10)),
                sgr_text_features=holov_text_features,
                sgr_pre_projector_tokens=image_preprojs,
                marc_variant=marc_variant,
                marc_attention_layers=getattr(self.config, "marc_attention_layers", "-9,-5,-2"),
                marc_rho_anchor=float(getattr(self.config, "marc_rho_anchor", 0.15)),
                marc_rho_register=float(getattr(self.config, "marc_rho_register", 0.20)),
                marc_rho_buffer=float(getattr(self.config, "marc_rho_buffer", 0.20)),
                marc_anchor_position_weight=float(getattr(self.config, "marc_anchor_position_weight", 0.45)),
                marc_anchor_stability_weight=float(getattr(self.config, "marc_anchor_stability_weight", 0.45)),
                marc_register_persistence_weight=float(getattr(self.config, "marc_register_persistence_weight", 0.55)),
                marc_register_low_drift_weight=float(getattr(self.config, "marc_register_low_drift_weight", 0.45)),
                marc_buffer_detail_weight=float(getattr(self.config, "marc_buffer_detail_weight", 0.35)),
                marc_buffer_subres_weight=float(getattr(self.config, "marc_buffer_subres_weight", 0.35)),
                marc_buffer_holov_weight=float(getattr(self.config, "marc_buffer_holov_weight", 0.20)),
                marc_pre_projector_tokens=image_preprojs,
                marc_multi_attentions=image_marc_attns,
                marc_multi_features=image_marc_features,
                dpg_variant=getattr(self.config, "dpg_variant", "product"),
                dpg_feature_source=getattr(self.config, "dpg_feature_source", "preproj_or_postproj"),
                dpg_num_clusters=int(getattr(self.config, "dpg_num_clusters", 24)),
                dpg_candidate_pool=int(getattr(self.config, "dpg_candidate_pool", 0)),
                dpg_use_global=bool(getattr(self.config, "dpg_use_global", True)),
                dpg_use_uniqueness=bool(getattr(self.config, "dpg_use_uniqueness", True)),
                dpg_use_redundancy=bool(getattr(self.config, "dpg_use_redundancy", True)),
                dpg_beam_size=int(getattr(self.config, "dpg_beam_size", 1)),
                dpg_pre_projector_tokens=image_preprojs,
                d2_variant=getattr(self.config, "d2_variant", "d2"),
                d2_bias_path=getattr(self.config, "d2_bias_path", None),
                d2_similarity_threshold=float(getattr(self.config, "d2_similarity_threshold", 0.8)),
                d2_pivot_ratio=float(getattr(self.config, "d2_pivot_ratio", 0.5)),
                d2_spatial_weight=float(getattr(self.config, "d2_spatial_weight", 1.0)),
                d2_l1_weight=float(getattr(self.config, "d2_l1_weight", 0.0)),
                d2_div_weight=float(getattr(self.config, "d2_div_weight", 0.0)),
                d2_bias_eps=float(getattr(self.config, "d2_bias_eps", 1e-7)),
                d2_grid_size=int(getattr(self.config, "d2_grid_size", 0)),
                stg_variant=getattr(self.config, "stg_variant", "stg_balanced"),
                stg_attention_layers=getattr(self.config, "stg_attention_layers", "-9:-5:-2"),
                stg_knn=int(getattr(self.config, "stg_knn", 8)),
                stg_num_clusters=int(getattr(self.config, "stg_num_clusters", 24)),
                stg_alpha_importance=float(getattr(self.config, "stg_alpha_importance", 0.35)),
                stg_beta_stability=float(getattr(self.config, "stg_beta_stability", 0.25)),
                stg_gamma_backbone=float(getattr(self.config, "stg_gamma_backbone", 0.25)),
                stg_eta_coverage=float(getattr(self.config, "stg_eta_coverage", 0.10)),
                stg_delta_harmful_redundancy=float(getattr(self.config, "stg_delta_harmful_redundancy", 0.25)),
                stg_pre_projector_tokens=image_preprojs,
                stg_multi_attentions=image_marc_attns,
                argh_variant=getattr(self.config, "argh_variant", "argh_balanced"),
                argh_attention_layers=getattr(self.config, "argh_attention_layers", "-9:-5:-2"),
                argh_route_topk=int(getattr(self.config, "argh_route_topk", 16)),
                argh_num_clusters=int(getattr(self.config, "argh_num_clusters", 24)),
                argh_dense_max_tokens=int(getattr(self.config, "argh_dense_max_tokens", 1024)),
                argh_alpha_importance=float(getattr(self.config, "argh_alpha_importance", 0.20)),
                argh_beta_edge=float(getattr(self.config, "argh_beta_edge", 0.30)),
                argh_gamma_path=float(getattr(self.config, "argh_gamma_path", 0.25)),
                argh_eta_bridge=float(getattr(self.config, "argh_eta_bridge", 0.15)),
                argh_rho_coverage=float(getattr(self.config, "argh_rho_coverage", 0.10)),
                argh_delta_route_redundancy=float(getattr(self.config, "argh_delta_route_redundancy", 0.10)),
                argh_v1_fast_enable_cache=bool(getattr(self.config, "argh_v1_fast_enable_cache", True)),
                argh_v1_fast_verify_equivalence=bool(getattr(self.config, "argh_v1_fast_verify_equivalence", False)),
                argh_v1_fast_strict=bool(getattr(self.config, "argh_v1_fast_strict", True)),
                argh_v1_fast_extreme_enable_route_sim_cache=bool(getattr(self.config, "argh_v1_fast_extreme_enable_route_sim_cache", True)),
                argh_v1_fast_extreme_verify_equivalence=bool(getattr(self.config, "argh_v1_fast_extreme_verify_equivalence", False)),
                argh_v1_fast_extreme_strict=bool(getattr(self.config, "argh_v1_fast_extreme_strict", True)),
                argh_sparse_v1_k_edges=int(getattr(self.config, "argh_sparse_v1_k_edges", 8)),
                argh_sparse_v1_hops=int(getattr(self.config, "argh_sparse_v1_hops", 2)),
                argh_sparse_v1_symmetric=bool(getattr(self.config, "argh_sparse_v1_symmetric", True)),
                argh_sparse_v1_remove_repair=bool(getattr(self.config, "argh_sparse_v1_remove_repair", True)),
                argh_sparse_v1_verify_against_v1=bool(getattr(self.config, "argh_sparse_v1_verify_against_v1", False)),
                argh_sparse_v1_strict=bool(getattr(self.config, "argh_sparse_v1_strict", False)),
                argh_sparse_v1_block_count=int(getattr(self.config, "argh_sparse_v1_block_count", 0)),
                argh_sparse_v1_block_mode=str(getattr(self.config, "argh_sparse_v1_block_mode", "none")),
                argh_fast_topk_edges=int(getattr(self.config, "argh_fast_topk_edges", 4)),
                argh_fast_flow_steps=int(getattr(self.config, "argh_fast_flow_steps", 2)),
                argh_fast_beta_edge=float(getattr(self.config, "argh_fast_beta_edge", 0.30)),
                argh_fast_gamma_flow=float(getattr(self.config, "argh_fast_gamma_flow", 0.25)),
                argh_fast_rho_coverage=float(getattr(self.config, "argh_fast_rho_coverage", 0.10)),
                argh_fast_delta_redundancy=float(getattr(self.config, "argh_fast_delta_redundancy", 0.10)),
                argh_fast_use_bridge=bool(getattr(self.config, "argh_fast_use_bridge", False)),
                argh_fast_flow_norm_mode=getattr(self.config, "argh_fast_flow_norm_mode", "plain"),
                argh_fast_k_ref=int(getattr(self.config, "argh_fast_k_ref", 128)),
                argh_fast_k_scale_alpha=float(getattr(self.config, "argh_fast_k_scale_alpha", 0.0)),
                argh_fast_entropy_damping=bool(getattr(self.config, "argh_fast_entropy_damping", False)),
                argh_fast_cache_topk_edges=int(getattr(self.config, "argh_fast_cache_topk_edges", 4)),
                argh_fast_cache_steps=int(getattr(self.config, "argh_fast_cache_steps", 2)),
                argh_fast_cache_lambda=float(getattr(self.config, "argh_fast_cache_lambda", 0.10)),
                argh_fast_cache_entropy_scale=float(getattr(self.config, "argh_fast_cache_entropy_scale", 1.0)),
                argh_pre_projector_tokens=image_preprojs,
                argh_routing_attentions=image_argh_routes,
                argh_lite_k_edges=int(getattr(self.config, "argh_lite_k_edges", 2)),
                argh_lite_window_size=int(getattr(self.config, "argh_lite_window_size", 16)),
                argh_lite_sampling_mode=getattr(self.config, "argh_lite_sampling_mode", "topk"),
                argh_lite_alpha_diversity=float(getattr(self.config, "argh_lite_alpha_diversity", 0.10)),
                argh_lite_core_ratio=float(getattr(self.config, "argh_lite_core_ratio", 0.0)),
                argh_lite_candidate_pool=int(getattr(self.config, "argh_lite_candidate_pool", 0)),
                argh_lite_seed=int(getattr(self.config, "argh_lite_seed", 0)),
                argh_lite2_lambda_route=float(getattr(self.config, "argh_lite2_lambda_route", 0.05)),
                argh_lite2_mu_diversity=float(getattr(self.config, "argh_lite2_mu_diversity", 0.0)),
                argh_lite2_core_ratio=float(getattr(self.config, "argh_lite2_core_ratio", 0.80)),
                argh_lite2_candidate_multiplier=float(getattr(self.config, "argh_lite2_candidate_multiplier", 2)),
                argh_lite2_window_size=int(getattr(self.config, "argh_lite2_window_size", 16)),
                argh_lite2_seed=int(getattr(self.config, "argh_lite2_seed", 0)),
                argh_lite3_lambda_flow=float(getattr(self.config, "argh_lite3_lambda_flow", 0.01)),
                argh_lite3_replace_budget=int(getattr(self.config, "argh_lite3_replace_budget", -1)),
                argh_lite3_candidate_multiplier=float(getattr(self.config, "argh_lite3_candidate_multiplier", 2)),
                argh_lite3_window_size=int(getattr(self.config, "argh_lite3_window_size", 16)),
                argh_lite3_flow_clip=float(getattr(self.config, "argh_lite3_flow_clip", 0.05)),
                sdhg_alpha=float(getattr(self.config, "sdhg_alpha", 0.65)),
                sdhg_local_window=int(getattr(self.config, "sdhg_local_window", 3)),
                sdhg_global_anchor_count=int(getattr(self.config, "sdhg_global_anchor_count", 0)),
                sdhg_uniform_anchor_ratio=float(getattr(self.config, "sdhg_uniform_anchor_ratio", 0.05)),
                sdhg_temperature=float(getattr(self.config, "sdhg_temperature", 0.10)),
                t2vp_lambda_lap=float(getattr(self.config, "t2vp_lambda_lap", 0.35)),
                t2vp_alpha_grad=float(getattr(self.config, "t2vp_alpha_grad", 0.50)),
                t2vp_energy_weight=float(getattr(self.config, "t2vp_energy_weight", 0.15)),
                t2vp_anchor_ratio=float(getattr(self.config, "t2vp_anchor_ratio", 0.05)),
                otbp_num_anchors=int(getattr(self.config, "otbp_num_anchors", 8)),
                otbp_sinkhorn_iters=int(getattr(self.config, "otbp_sinkhorn_iters", 3)),
                otbp_epsilon=float(getattr(self.config, "otbp_epsilon", 0.07)),
                otbp_alpha_transport=float(getattr(self.config, "otbp_alpha_transport", 0.55)),
                otbp_beta_query=float(getattr(self.config, "otbp_beta_query", 0.25)),
                otbp_gamma_diversity=float(getattr(self.config, "otbp_gamma_diversity", 0.20)),
                ac2tp_anchor_ratio=float(getattr(self.config, "ac2tp_anchor_ratio", 0.10)),
                ac2tp_alpha=float(getattr(self.config, "ac2tp_alpha", 0.50)),
                ac2tp_beta=float(getattr(self.config, "ac2tp_beta", 0.30)),
                ac2tp_gamma=float(getattr(self.config, "ac2tp_gamma", 0.20)),
                ac2tp_lambda_lap=float(getattr(self.config, "ac2tp_lambda_lap", 0.40)),
                ac2tp_lr=float(getattr(self.config, "ac2tp_lr", 0.10)),
                bird_rho=float(getattr(self.config, "bird_rho", 0.65)),
                bird_steps=int(getattr(self.config, "bird_steps", 3)),
                bird_landmarks=int(getattr(self.config, "bird_landmarks", 8)),
                bird_landmark_tau=float(getattr(self.config, "bird_landmark_tau", 0.07)),
                bird_lambda_local=float(getattr(self.config, "bird_lambda_local", 0.70)),
                bird_lambda_sem=float(getattr(self.config, "bird_lambda_sem", 0.30)),
                bird_detail_ratio=float(getattr(self.config, "bird_detail_ratio", 0.15)),
                bird_global_weight=float(getattr(self.config, "bird_global_weight", 0.70)),
                bird_residual_weight=float(getattr(self.config, "bird_residual_weight", 0.20)),
                bird_seed_weight=float(getattr(self.config, "bird_seed_weight", 0.10)),
                bird_nms_radius=int(getattr(self.config, "bird_nms_radius", 1)),
                bird_use_nms=bool(getattr(self.config, "bird_use_nms", True)),
                bird_bias_mode=getattr(self.config, "bird_bias_mode", "rowcol"),
                tag_root_grid=int(getattr(self.config, "tag_root_grid", 4)),
                tag_max_leaf_count=int(getattr(self.config, "tag_max_leaf_count", 0)),
                tag_max_split_depth=int(getattr(self.config, "tag_max_split_depth", 2)),
                tag_core_ratio=float(getattr(self.config, "tag_core_ratio", 0.62)),
                tag_detail_weight=float(getattr(self.config, "tag_detail_weight", 0.25)),
                tag_query_weight=float(getattr(self.config, "tag_query_weight", 0.15)),
                tag_hetero_weight=float(getattr(self.config, "tag_hetero_weight", 0.20)),
                tag_ocr_weight=float(getattr(self.config, "tag_ocr_weight", 0.15)),
                tag_use_ocr_safe=bool(getattr(self.config, "tag_use_ocr_safe", True)),
                tag_min_leaf_tokens=int(getattr(self.config, "tag_min_leaf_tokens", 4)),
                tag_max_quota_shift=int(getattr(self.config, "tag_max_quota_shift", 3)),
                tag_stripe_count=int(getattr(self.config, "tag_stripe_count", 3)),
                sc_core_ratio_k64=float(getattr(self.config, "sc_core_ratio_k64", 0.66)),
                sc_core_ratio_k128=float(getattr(self.config, "sc_core_ratio_k128", 0.64)),
                sc_core_ratio_k192=float(getattr(self.config, "sc_core_ratio_k192", 0.60)),
                sc_core_penalty_eta=float(getattr(self.config, "sc_core_penalty_eta", 0.50)),
                sc_leaf_tau=float(getattr(self.config, "sc_leaf_tau", 1.0)),
                sc_max_quota_shift=int(getattr(self.config, "sc_max_quota_shift", 2)),
                sc_ocr_anchor_ratio=float(getattr(self.config, "sc_ocr_anchor_ratio", 0.05)),
                sc_stripe_count=int(getattr(self.config, "sc_stripe_count", 3)),
                drc_comp_k64=int(getattr(self.config, "drc_comp_k64", 6)),
                drc_comp_k128=int(getattr(self.config, "drc_comp_k128", 16)),
                drc_comp_k192=int(getattr(self.config, "drc_comp_k192", 20)),
                drc_pool_k64=int(getattr(self.config, "drc_pool_k64", 64)),
                drc_pool_k128=int(getattr(self.config, "drc_pool_k128", 96)),
                drc_pool_k192=int(getattr(self.config, "drc_pool_k192", 128)),
                drc_alpha_quality=float(getattr(self.config, "drc_alpha_quality", 0.45)),
                drc_beta_novelty=float(getattr(self.config, "drc_beta_novelty", 0.40)),
                drc_gamma_coverage=float(getattr(self.config, "drc_gamma_coverage", 0.15)),
                drc_anchor_proto_max=int(getattr(self.config, "drc_anchor_proto_max", 64)),
                drc_quality_quantile=float(getattr(self.config, "drc_quality_quantile", 0.40)),
                drc_use_sim_cap=bool(getattr(self.config, "drc_use_sim_cap", False)),
                drc_sim_cap=float(getattr(self.config, "drc_sim_cap", 0.88)),
                hq_lambda=float(getattr(self.config, "hq_lambda", 0.25)),
                hq_norm=getattr(self.config, "hq_norm", "rank"),
                hq_safety_floor_ratio=float(getattr(self.config, "hq_safety_floor_ratio", 0.0)),
                mars_repair_gain_margin=float(getattr(self.config, "mars_repair_gain_margin", 0.02)),
                mars_eps_tag=float(getattr(self.config, "mars_eps_tag", 0.006)),
                mars_eps_detail=float(getattr(self.config, "mars_eps_detail", 0.006)),
                mars_eps_ocr=float(getattr(self.config, "mars_eps_ocr", 0.006)),
                mars_lite_alpha_k64=float(getattr(self.config, "mars_lite_alpha_k64", 0.10)),
                mars_lite_beta_k64=float(getattr(self.config, "mars_lite_beta_k64", 0.10)),
                mars_lite_gamma_k64=float(getattr(self.config, "mars_lite_gamma_k64", 0.08)),
                mars_lite_eta_k64=float(getattr(self.config, "mars_lite_eta_k64", 0.05)),
                mars_lite_protect_top_k64=float(getattr(self.config, "mars_lite_protect_top_k64", 0.50)),
                mars_lite_alpha_k128=float(getattr(self.config, "mars_lite_alpha_k128", 0.08)),
                mars_lite_beta_k128=float(getattr(self.config, "mars_lite_beta_k128", 0.08)),
                mars_lite_gamma_k128=float(getattr(self.config, "mars_lite_gamma_k128", 0.06)),
                mars_lite_eta_k128=float(getattr(self.config, "mars_lite_eta_k128", 0.04)),
                mars_lite_protect_top_k128=float(getattr(self.config, "mars_lite_protect_top_k128", 0.45)),
                mars_lite_alpha_k192=float(getattr(self.config, "mars_lite_alpha_k192", 0.06)),
                mars_lite_beta_k192=float(getattr(self.config, "mars_lite_beta_k192", 0.10)),
                mars_lite_gamma_k192=float(getattr(self.config, "mars_lite_gamma_k192", 0.10)),
                mars_lite_eta_k192=float(getattr(self.config, "mars_lite_eta_k192", 0.03)),
                mars_lite_protect_top_k192=float(getattr(self.config, "mars_lite_protect_top_k192", 0.40)),
                mars_lite_detail_protect_q=float(getattr(self.config, "mars_lite_detail_protect_q", 0.85)),
                mars_lite_ocr_protect_q=float(getattr(self.config, "mars_lite_ocr_protect_q", 0.85)),
                mars_lite_candidate_mult=float(getattr(self.config, "mars_lite_candidate_mult", 1.5)),
                mars_lite_eps_tag=float(getattr(self.config, "mars_lite_eps_tag", 0.006)),
                mars_lite_eps_detail=float(getattr(self.config, "mars_lite_eps_detail", 0.006)),
                mars_lite_eps_ocr=float(getattr(self.config, "mars_lite_eps_ocr", 0.006)),
                mars_lite_use_fallback=bool(getattr(self.config, "mars_lite_use_fallback", True)),
                veto_phi_k64=float(getattr(self.config, "veto_phi_k64", 0.68)),
                veto_phi_k128=float(getattr(self.config, "veto_phi_k128", 0.64)),
                veto_phi_k192=float(getattr(self.config, "veto_phi_k192", 0.60)),
                veto_protect_top_k64=float(getattr(self.config, "veto_protect_top_k64", 0.50)),
                veto_protect_top_k128=float(getattr(self.config, "veto_protect_top_k128", 0.45)),
                veto_protect_top_k192=float(getattr(self.config, "veto_protect_top_k192", 0.40)),
                veto_max_replace_k64=int(getattr(self.config, "veto_max_replace_k64", 6)),
                veto_max_replace_k128=int(getattr(self.config, "veto_max_replace_k128", 10)),
                veto_max_replace_k192=int(getattr(self.config, "veto_max_replace_k192", 14)),
                veto_detail_protect_q=float(getattr(self.config, "veto_detail_protect_q", 0.85)),
                veto_ocr_protect_q=float(getattr(self.config, "veto_ocr_protect_q", 0.85)),
                veto_quality_lambda_h=float(getattr(self.config, "veto_quality_lambda_h", 0.25)),
                veto_quality_eps=float(getattr(self.config, "veto_quality_eps", 0.10)),
                rank_veto_config=getattr(self.config, "rank_veto_config", "medium"),
                rank_veto_detail_protect_q=float(getattr(self.config, "rank_veto_detail_protect_q", 0.90)),
                rank_veto_ocr_protect_q=float(getattr(self.config, "rank_veto_ocr_protect_q", 0.90)),
                rank_veto_quality_lambda_h=float(getattr(self.config, "rank_veto_quality_lambda_h", 0.25)),
                rank_veto_quality_eps=float(getattr(self.config, "rank_veto_quality_eps", 0.15)),
                rank_veto_use_saturation=bool(getattr(self.config, "rank_veto_use_saturation", True)),
                qsent_text_features=holov_text_features,
                qsent_text_token_ids=holov_text_token_ids,
                qsent_stop_token_ids=getattr(self.config, "qsent_stop_token_ids", []),
                qsent_budget=int(getattr(self.config, "qsent_budget", 0)),
                qsent_budget_k64=int(getattr(self.config, "qsent_budget_k64", 1)),
                qsent_budget_k128=int(getattr(self.config, "qsent_budget_k128", 3)),
                qsent_budget_k192=int(getattr(self.config, "qsent_budget_k192", 4)),
                qsent_use_conf_gate=bool(getattr(self.config, "qsent_use_conf_gate", False)),
                qsent_conf_threshold=float(getattr(self.config, "qsent_conf_threshold", 0.03)),
                qsent_max_query_tokens=int(getattr(self.config, "qsent_max_query_tokens", 8)),
                qsent_query_mode=getattr(self.config, "qsent_query_mode", "subtoken_max"),
                qsent_drop_mode=getattr(self.config, "qsent_drop_mode", "drop_value"),
                qsent_bmax=int(getattr(self.config, "qsent_bmax", 3)),
                qsent_gap_lambda=float(getattr(self.config, "qsent_gap_lambda", 0.5)),
                qsent_protect_core=bool(getattr(self.config, "qsent_protect_core", True)),
                qsent_protect_ocr=bool(getattr(self.config, "qsent_protect_ocr", True)),
                qsent_protect_top_attention=float(getattr(self.config, "qsent_protect_top_attention", 0.20)),
                pact_mode=getattr(self.config, "pact_mode", "normal"),
                pact_component_threshold=float(getattr(self.config, "pact_component_threshold", 0.65)),
                pact_max_components=int(getattr(self.config, "pact_max_components", 8)),
                pact_relation_top_components=int(getattr(self.config, "pact_relation_top_components", 4)),
                pact_semantic_ratio=float(getattr(self.config, "pact_semantic_ratio", 0.30)),
                pact_entity_ratio=float(getattr(self.config, "pact_entity_ratio", 0.18)),
                pact_relation_ratio=float(getattr(self.config, "pact_relation_ratio", 0.08)),
                pact_detail_ratio=float(getattr(self.config, "pact_detail_ratio", 0.06)),
                pact_normal_semantic_ratio=float(getattr(self.config, "pact_normal_semantic_ratio", 0.30)),
                pact_normal_entity_ratio=float(getattr(self.config, "pact_normal_entity_ratio", 0.18)),
                pact_normal_relation_ratio=float(getattr(self.config, "pact_normal_relation_ratio", 0.08)),
                pact_normal_detail_ratio=float(getattr(self.config, "pact_normal_detail_ratio", 0.06)),
                pact_yesno_semantic_ratio=float(getattr(self.config, "pact_yesno_semantic_ratio", 0.36)),
                pact_yesno_entity_ratio=float(getattr(self.config, "pact_yesno_entity_ratio", 0.22)),
                pact_yesno_relation_ratio=float(getattr(self.config, "pact_yesno_relation_ratio", 0.08)),
                pact_yesno_detail_ratio=float(getattr(self.config, "pact_yesno_detail_ratio", 0.03)),
                pact_ocr_semantic_ratio=float(getattr(self.config, "pact_ocr_semantic_ratio", 0.25)),
                pact_ocr_entity_ratio=float(getattr(self.config, "pact_ocr_entity_ratio", 0.14)),
                pact_ocr_relation_ratio=float(getattr(self.config, "pact_ocr_relation_ratio", 0.06)),
                pact_ocr_detail_ratio=float(getattr(self.config, "pact_ocr_detail_ratio", 0.15)),
                pact_relation_mode_semantic_ratio=float(getattr(self.config, "pact_relation_mode_semantic_ratio", 0.30)),
                pact_relation_mode_entity_ratio=float(getattr(self.config, "pact_relation_mode_entity_ratio", 0.18)),
                pact_relation_mode_relation_ratio=float(getattr(self.config, "pact_relation_mode_relation_ratio", 0.12)),
                pact_relation_mode_detail_ratio=float(getattr(self.config, "pact_relation_mode_detail_ratio", 0.05)),
                pact_count_semantic_ratio=float(getattr(self.config, "pact_count_semantic_ratio", 0.34)),
                pact_count_entity_ratio=float(getattr(self.config, "pact_count_entity_ratio", 0.22)),
                pact_count_relation_ratio=float(getattr(self.config, "pact_count_relation_ratio", 0.08)),
                pact_count_detail_ratio=float(getattr(self.config, "pact_count_detail_ratio", 0.04)),
                pact_choice_semantic_ratio=float(getattr(self.config, "pact_choice_semantic_ratio", 0.28)),
                pact_choice_entity_ratio=float(getattr(self.config, "pact_choice_entity_ratio", 0.17)),
                pact_choice_relation_ratio=float(getattr(self.config, "pact_choice_relation_ratio", 0.10)),
                pact_choice_detail_ratio=float(getattr(self.config, "pact_choice_detail_ratio", 0.07)),
                prf_prior_dir=getattr(self.config, "prf_prior_dir", None),
                relres_prior_dir=getattr(self.config, "relres_prior_dir", None),
                relobj_prior_dir=getattr(self.config, "relobj_prior_dir", None),
                qattn_contexts=getattr(self, "_qattn_contexts", None),
                qattn_generic_bias_path=getattr(self.config, "qattn_generic_bias_path", None),
                qattn_heatmap_dir=getattr(self.config, "qattn_heatmap_dir", None),
                qattn_heatmap_limit=int(getattr(self.config, "qattn_heatmap_limit", 0)),
                qdh_generic_bias_path=getattr(self.config, "qdh_generic_bias_path", None),
                qdh_heatmap_dir=getattr(self.config, "qdh_heatmap_dir", None),
                qdh_heatmap_limit=int(getattr(self.config, "qdh_heatmap_limit", 0)),
                force_indices=getattr(self.config, "force_indices", None),
                force_indices_json=getattr(self.config, "force_indices_json", None),
            )

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
                embed_tokens_weight = mm_projector_weights['model.embed_tokens.weight']
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
