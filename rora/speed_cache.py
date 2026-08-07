from pathlib import Path

import torch


_RORA_PRIOR_SCORE_CACHE = {}


def clear_rora_prior_score_cache():
    _RORA_PRIOR_SCORE_CACHE.clear()


def _torch_load_tensor(path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, dict):
        tensors = [v for v in value.values() if torch.is_tensor(v)]
        if not tensors:
            raise ValueError(f"No tensor found in RoRA attention prior: {path}")
        value = tensors[0]
    if not torch.is_tensor(value):
        raise TypeError(f"Unsupported RoRA attention prior object type: {type(value)}")
    return value


def load_rora_prior_score(path, sys_length, image_token_length, device):
    resolved = str(Path(path).expanduser().resolve())
    sys_length = int(sys_length)
    image_token_length = int(image_token_length)
    key = (resolved, str(device), sys_length, image_token_length)
    cached = _RORA_PRIOR_SCORE_CACHE.get(key)
    if cached is not None:
        return cached

    prior = _torch_load_tensor(resolved)
    score = prior.mean(dim=1)[0][-1][sys_length : sys_length + image_token_length].float()
    if int(score.numel()) != image_token_length:
        raise ValueError(
            f"RoRA attention prior score length mismatch: got {score.numel()}, need {image_token_length} from {resolved}"
        )
    score = score.to(device=device)
    _RORA_PRIOR_SCORE_CACHE[key] = score
    return score
