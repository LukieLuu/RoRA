import torch


def isinstance_str(x: object, cls_name: str):
    """
    Checks whether x has any class named cls_name in its ancestry without
    requiring access to the class implementation.
    """
    for cls in x.__class__.__mro__:
        if cls.__name__ == cls_name:
            return True
    return False


def init_generator(device: torch.device, fallback: torch.Generator = None):
    """Fork the current default random generator for a device."""
    if device.type == "cpu":
        return torch.Generator(device="cpu").set_state(torch.get_rng_state())
    if device.type == "cuda":
        return torch.Generator(device=device).set_state(torch.cuda.get_rng_state())
    if fallback is None:
        return init_generator(torch.device("cpu"))
    return fallback
