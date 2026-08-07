from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def load_holov_qwen_class(repo_root: str | Path):
    repo_root = Path(repo_root).expanduser().resolve()
    model_dir = repo_root / "qwen-model-HoloV"
    utils_path = model_dir / "utils.py"
    model_path = model_dir / "modeling_qwen2_5_vl.py"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing HoloV Qwen model file: {model_path}")
    if not utils_path.exists():
        raise FileNotFoundError(f"Missing HoloV Qwen utils file: {utils_path}")

    package_name = "_holov_qwen_model"
    package = types.ModuleType(package_name)
    package.__path__ = [str(model_dir)]
    sys.modules[package_name] = package

    _load_module(f"{package_name}.utils", utils_path)
    model_module = _load_module(f"{package_name}.modeling_qwen2_5_vl", model_path)
    return model_module.Qwen2_5_VLForConditionalGeneration


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
