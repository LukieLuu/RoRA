import re

import torch
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')
        self.marc_attention_layers = getattr(args, 'marc_attention_layers', '-9:-5:-2')
        self.argh_attention_layers = getattr(args, 'argh_attention_layers', '-9:-5:-2')
        self.holov_mode = getattr(args, 'holov_mode', 'original')

        if not delay_load:
            self.load_model()
        elif getattr(args, 'unfreeze_mm_vision_tower', False):
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(
            self.vision_tower_name, device_map=device_map, attn_implementation="eager"
        )
        self.vision_tower.requires_grad_(False)

        self.is_loaded = True

    def _parse_layer_list(self, raw, default):
        if isinstance(raw, str):
            values = []
            for item in re.split(r'[:,;\s]+', raw):
                item = item.strip()
                if not item:
                    continue
                try:
                    values.append(int(item))
                except ValueError:
                    continue
            return values or list(default)
        if isinstance(raw, (list, tuple)):
            return [int(item) for item in raw]
        return list(default)

    def _parse_marc_layers(self):
        return self._parse_layer_list(getattr(self, 'marc_attention_layers', '-9:-5:-2'), [-9, -5, -2])

    def _parse_argh_layers(self):
        return self._parse_layer_list(getattr(self, 'argh_attention_layers', '-9:-5:-2'), [-9, -5, -2])

    def _needs_argh_routing(self):
        mode = str(getattr(self, 'holov_mode', 'original') or 'original').lower()
        return mode in {
            'argh', 'argh_holov',
            'argh_lite', 'argh_lite_holov',
            'argh_v1_fast', 'argh_v1_fast_holov',
            'argh_v1_fast_extreme', 'argh_v1_fast_extreme_holov',
            'argh_v1_fast_extream', 'argh_v1_fast_extream_holov',
            'argh_sparse_v1', 'argh_sparse_v1_holov',
            'argh_v1_fast_ultra', 'argh_v1_fast_ultra_holov',
            'argh_fast', 'argh_fast_holov',
            'argh_fast_renorm', 'argh_fast_renorm_holov',
            'argh_fast_cache', 'argh_fast_cache_holov',
        }

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        image_attentions = image_forward_outs.attentions[self.select_layer]
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
            image_attentions = image_attentions[:, :, 0, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
            image_attentions = image_attentions
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return image_features,image_attentions

    def feature_select_without_attentions(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        token_count = image_features.shape[1]
        image_attentions = torch.full(
            (image_features.shape[0], 1, token_count),
            1.0 / max(1, int(token_count)),
            device=image_features.device,
            dtype=image_features.dtype,
        )
        return image_features, image_attentions

    def marc_feature_select(self, image_forward_outs):
        hidden_states = image_forward_outs.hidden_states
        attentions = image_forward_outs.attentions
        if hidden_states is None or attentions is None:
            return None, None
        feature_layers = []
        attention_layers = []
        for layer in self._parse_marc_layers():
            try:
                layer_features = hidden_states[layer]
                layer_attention = attentions[layer]
            except IndexError:
                continue
            if self.select_feature == 'patch':
                layer_features = layer_features[:, 1:]
                layer_attention = layer_attention[:, :, 0, 1:].mean(dim=1)
            elif self.select_feature == 'cls_patch':
                layer_attention = layer_attention[:, :, 0, :].mean(dim=1)
            else:
                continue
            feature_layers.append(layer_features)
            attention_layers.append(layer_attention)
        if not feature_layers or not attention_layers:
            return None, None
        return torch.stack(feature_layers, dim=1), torch.stack(attention_layers, dim=1)

    def argh_routing_select(self, image_forward_outs):
        attentions = image_forward_outs.attentions
        if attentions is None:
            return None
        route_layers = []
        for layer in self._parse_argh_layers():
            try:
                layer_attention = attentions[layer]
            except IndexError:
                continue
            if self.select_feature == 'patch':
                if layer_attention.shape[-1] <= 1:
                    continue
                route = layer_attention[:, :, 1:, 1:].mean(dim=1)
            elif self.select_feature == 'cls_patch':
                route = layer_attention.mean(dim=1)
            else:
                continue
            route = route.float().clamp_min(0.0)
            route = route / route.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            route_layers.append(route)
        if not route_layers:
            return None
        return torch.stack(route_layers, dim=1)

    @torch.no_grad()
    def forward(self, images):
        no_clip_attn = str(getattr(self, 'holov_mode', 'original') or 'original').lower() == 'd2_avg_attention'
        if type(images) is list:
            image_features, image_attentions = [], []
            marc_features, marc_attentions = [], []
            argh_routings = []
            for image in images:
                image_forward_out = self.vision_tower(
                    image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                    output_attentions=not no_clip_attn,
                    output_hidden_states=True,
                )
                if no_clip_attn:
                    image_feature, image_attention = self.feature_select_without_attentions(image_forward_out)
                    marc_feature, marc_attention = None, None
                    argh_routing = None
                else:
                    image_feature, image_attention = self.feature_select(image_forward_out)
                    marc_feature, marc_attention = self.marc_feature_select(image_forward_out)
                    argh_routing = self.argh_routing_select(image_forward_out) if self._needs_argh_routing() else None
                image_features.append(image_feature.to(image.dtype))
                image_attentions.append(image_attention.to(image.dtype))
                if marc_feature is not None and marc_attention is not None:
                    marc_features.append(marc_feature.to(image.dtype))
                    marc_attentions.append(marc_attention.to(image.dtype))
                else:
                    marc_features.append(None)
                    marc_attentions.append(None)
                argh_routings.append(argh_routing.to(image.dtype) if argh_routing is not None else None)
        else:
            image_forward_outs = self.vision_tower(
                images.to(device=self.device, dtype=self.dtype),
                output_attentions=not no_clip_attn,
                output_hidden_states=True,
            )
            if no_clip_attn:
                image_features, image_attentions = self.feature_select_without_attentions(image_forward_outs)
                marc_features, marc_attentions = None, None
                argh_routings = None
            else:
                image_features, image_attentions = self.feature_select(image_forward_outs)
                marc_features, marc_attentions = self.marc_feature_select(image_forward_outs)
                argh_routings = self.argh_routing_select(image_forward_outs) if self._needs_argh_routing() else None
            image_features, image_attentions = image_features.to(images.dtype), image_attentions.to(images.dtype)
            if marc_features is not None and marc_attentions is not None:
                marc_features = marc_features.to(images.dtype)
                marc_attentions = marc_attentions.to(images.dtype)
            if argh_routings is not None:
                argh_routings = argh_routings.to(images.dtype)


        return image_features, image_attentions, marc_features, marc_attentions, argh_routings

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
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2



class CLIPVisionTowerS2(CLIPVisionTower):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__(vision_tower, args, delay_load)

        self.s2_scales = getattr(args, 's2_scales', '336,672,1008')
        self.s2_scales = list(map(int, self.s2_scales.split(',')))
        self.s2_scales.sort()
        self.s2_split_size = self.s2_scales[0]
        self.s2_image_size = self.s2_scales[-1]

        try:
            from s2wrapper import forward as multiscale_forward
        except ImportError:
            raise ImportError('Package s2wrapper not found! Please install by running: \npip install git+https://github.com/bfshi/scaling_on_scales.git')
        self.multiscale_forward = multiscale_forward

        # change resize/crop size in preprocessing to the largest image size in s2_scale
        if not delay_load or getattr(args, 'unfreeze_mm_vision_tower', False):
            self.image_processor.size['shortest_edge'] = self.s2_image_size
            self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(
            self.vision_tower_name, device_map=device_map, attn_implementation="eager"
        )
        self.vision_tower.requires_grad_(False)

        self.image_processor.size['shortest_edge'] = self.s2_image_size
        self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

        self.is_loaded = True

    @torch.no_grad()
    def forward_feature(self, images):
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        image_features = self.feature_select(image_forward_outs).to(images.dtype)
        return image_features

    @torch.no_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_feature = self.multiscale_forward(self.forward_feature, image.unsqueeze(0), img_sizes=self.s2_scales, max_split_size=self.s2_split_size)
                image_features.append(image_feature)
        else:
            image_features = self.multiscale_forward(self.forward_feature, images, img_sizes=self.s2_scales, max_split_size=self.s2_split_size)

        return image_features

    @property
    def hidden_size(self):
        return self.config.hidden_size * len(self.s2_scales)
