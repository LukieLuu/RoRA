import torch
import torch.nn as nn

from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False
        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, "mm_vision_select_feature", "patch")
        self.rora_visual_mode = getattr(args, "rora_visual_mode", "original")

        if not delay_load:
            self.load_model()
        elif getattr(args, "unfreeze_mm_vision_tower", False):
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print(f"{self.vision_tower_name} is already loaded, `load_model` called again, skipping.")
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(
            self.vision_tower_name, device_map=device_map, attn_implementation="eager"
        )
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        image_attentions = image_forward_outs.attentions[self.select_layer]
        if self.select_feature == "patch":
            image_features = image_features[:, 1:]
            image_attentions = image_attentions[:, :, 0, 1:]
        elif self.select_feature == "cls_patch":
            image_attentions = image_attentions[:, :, 0, :]
        else:
            raise ValueError(f"Unexpected select feature: {self.select_feature}")
        return image_features, image_attentions

    def feature_select_without_attentions(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            image_features = image_features[:, 1:]
        elif self.select_feature != "cls_patch":
            raise ValueError(f"Unexpected select feature: {self.select_feature}")
        token_count = image_features.shape[1]
        image_attentions = torch.full(
            (image_features.shape[0], 1, token_count),
            1.0 / max(1, int(token_count)),
            device=image_features.device,
            dtype=image_features.dtype,
        )
        return image_features, image_attentions

    @torch.no_grad()
    def forward(self, images):
        no_clip_attn = str(getattr(self, "rora_visual_mode", "original") or "original").lower() == "rora_prior_attention"
        if type(images) is list:
            image_features, image_attentions = [], []
            for image in images:
                image_forward_out = self.vision_tower(
                    image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                    output_attentions=not no_clip_attn,
                    output_hidden_states=True,
                )
                if no_clip_attn:
                    image_feature, image_attention = self.feature_select_without_attentions(image_forward_out)
                else:
                    image_feature, image_attention = self.feature_select(image_forward_out)
                image_features.append(image_feature.to(image.dtype))
                image_attentions.append(image_attention.to(image.dtype))
            return image_features, image_attentions

        image_forward_outs = self.vision_tower(
            images.to(device=self.device, dtype=self.dtype),
            output_attentions=not no_clip_attn,
            output_hidden_states=True,
        )
        if no_clip_attn:
            image_features, image_attentions = self.feature_select_without_attentions(image_forward_outs)
        else:
            image_features, image_attentions = self.feature_select(image_forward_outs)
        return image_features.to(images.dtype), image_attentions.to(images.dtype)

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        return self.vision_tower.config if self.is_loaded else self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2

