import torch
from transformers import AutoConfig


def auto_upgrade(config):
    cfg = AutoConfig.from_pretrained(config)
    if "llava" in config and "llava" not in cfg.model_type:
        assert cfg.model_type == "llama"
        print("You are using newer LLaVA code base, while the checkpoint of v0 is from older code base.")
        print("You must upgrade the checkpoint to the new code base (this can be done automatically).")
        confirm = input("Please confirm that you want to upgrade the checkpoint. [Y/N]")
        if confirm.lower() in ["y", "yes"]:
            print("Upgrading checkpoint...")
            assert len(cfg.architectures) == 1
            setattr(cfg.__class__, "model_type", "llava")
            cfg.architectures[0] = "LlavaLlamaForCausalLM"
            cfg.save_pretrained(config)
            print("Checkpoint upgraded.")
        else:
            print("Checkpoint upgrade aborted.")
            exit(1)


def RoRAVisualAllocator(
    image_tokens,
    attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    **_,
):
    """Reference RoRA visual-token allocation baseline used by the LLaVA path.

    RoRA itself is implemented by `rora.patch`. This helper keeps the
    lightweight LLaVA baseline path available without shipping exploratory
    variants that are outside the paper.
    """
    if new_image_token_num is None or new_image_token_num <= 0:
        return image_tokens

    batch_size, token_count, hidden_size = image_tokens.shape
    keep = max(1, min(int(new_image_token_num), int(token_count)))
    if keep >= token_count:
        return image_tokens

    attention = attention.float()
    if attention.ndim == 1:
        attention = attention.unsqueeze(0)
    if attention.shape[0] != batch_size:
        attention = attention.expand(batch_size, -1)

    selected_batches = []
    for batch_idx in range(batch_size):
        scores = attention[batch_idx, :token_count]
        scores = torch.nan_to_num(scores, nan=-float("inf"))
        selected = torch.topk(scores, k=keep, largest=True, sorted=True).indices
        selected = selected.sort().values
        selected_batches.append(image_tokens[batch_idx, selected, :])

    return torch.stack(selected_batches, dim=0).reshape(batch_size, keep, hidden_size)
