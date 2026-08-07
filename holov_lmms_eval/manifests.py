from __future__ import annotations


def get_manifests():
    from lmms_eval.models.registry_v2 import ModelManifest

    return [
        ModelManifest(
            model_id="qwen2_5_vl_holov",
            simple_class_path="holov_lmms_eval.qwen2_5_vl_holov.Qwen2_5_VLHoloV",
            chat_class_path="holov_lmms_eval.qwen2_5_vl_holov_chat.Qwen2_5_VLHoloVChat",
        ),
        ModelManifest(
            model_id="llava15_holov",
            simple_class_path="holov_lmms_eval.llava15_holov.Llava15HoloV",
        ),
    ]
