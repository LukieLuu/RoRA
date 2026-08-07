from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _install_transformers_compat_shims():
    try:
        import transformers.utils as transformers_utils
    except Exception:
        return

    if hasattr(transformers_utils, "TransformersKwargs"):
        return

    try:
        from typing_extensions import TypedDict
    except Exception:
        from typing import TypedDict

    class TransformersKwargs(TypedDict, total=False):
        pass

    transformers_utils.TransformersKwargs = TransformersKwargs


def _load_patched_modeling():
    _install_transformers_compat_shims()
    path = Path(__file__).resolve().with_name("modeling_qwen2_5_vl_self.py")
    name = "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl_self"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load patched Qwen2.5-VL modeling from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    _install_modeling_compat_shims(module)
    return module


def _install_modeling_compat_shims(module):
    def _text_get_input_embeddings(self):
        return self.embed_tokens

    def _text_set_input_embeddings(self, value):
        self.embed_tokens = value

    def _lm_get_output_embeddings(self):
        return self.lm_head

    def _lm_set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    original_rora_init = module.RoRA.__init__

    def _rora_init(self, config, *args, **kwargs):
        if not hasattr(config, "RoRA_config"):
            config.RoRA_config = None
        original_rora_init(self, config, *args, **kwargs)
        if not hasattr(self.config, "RoRA_config"):
            self.config.RoRA_config = None

    if getattr(module.Qwen2_5_VLPreTrainedModel, "config_class", None) is None:
        module.Qwen2_5_VLPreTrainedModel.config_class = module.Qwen2_5_VLConfig
    if getattr(module.Qwen2_5_VisionTransformerPretrainedModel, "config_class", None) is None:
        module.Qwen2_5_VisionTransformerPretrainedModel.config_class = module.Qwen2_5_VLVisionConfig
    if getattr(module.Qwen2_5_VLForConditionalGeneration, "config_class", None) is None:
        module.Qwen2_5_VLForConditionalGeneration.config_class = module.Qwen2_5_VLConfig
    for cls in (module.Qwen2_5_VLTextModel, module.RoRA):
        cls.get_input_embeddings = _text_get_input_embeddings
        cls.set_input_embeddings = _text_set_input_embeddings
    module.RoRA.__init__ = _rora_init
    module.Qwen2_5_VLForConditionalGeneration.get_output_embeddings = _lm_get_output_embeddings
    module.Qwen2_5_VLForConditionalGeneration.set_output_embeddings = _lm_set_output_embeddings


Qwen2_5_VLForConditionalGeneration = _load_patched_modeling().Qwen2_5_VLForConditionalGeneration
