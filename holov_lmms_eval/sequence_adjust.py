from __future__ import annotations


def adjust_2d_sequence_metadata(tensor, image_token_start, image_token_len, final_position):
    if tensor is None:
        return None
    pre = tensor[:, :image_token_start]
    post = tensor[:, image_token_start + image_token_len :]
    kept = tensor[:, image_token_start : image_token_start + image_token_len]
    kept = kept[:, final_position]
    return _cat_like(tensor, [pre, kept, post], dim=1)


def _cat_like(reference, parts, dim):
    return reference.new_empty(0) if not parts else __import__("torch").cat(parts, dim=dim)
