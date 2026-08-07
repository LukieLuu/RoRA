from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import shortuuid
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class PopeDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config, conv_templates, constants, conv_mode):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_templates = conv_templates
        self.constants = constants
        self.conv_mode = conv_mode

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        question = line["text"]
        default_image = self.constants["DEFAULT_IMAGE_TOKEN"]
        if self.model_config.mm_use_im_start_end:
            question = self.constants["DEFAULT_IM_START_TOKEN"] + default_image + self.constants["DEFAULT_IM_END_TOKEN"] + "\n" + question
        else:
            question = default_image + "\n" + question

        conv = self.conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(os.path.join(self.image_folder, image_file)).convert("RGB")
        image_tensor = self.constants["process_images"]([image], self.image_processor, self.model_config)[0]
        input_ids = self.constants["tokenizer_image_token"](
            prompt,
            self.tokenizer,
            self.constants["IMAGE_TOKEN_INDEX"],
            return_tensors="pt",
        )
        return input_ids, image_tensor, image.size, line

    def __len__(self):
        return len(self.questions)


def collate_fn(batch):
    input_ids, image_tensors, image_sizes, lines = zip(*batch)
    return torch.stack(input_ids, dim=0), torch.stack(image_tensors, dim=0), image_sizes, lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llava-next-root", default=".")
    parser.add_argument("--d2-root", default=".")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--answers-file", required=True)
    parser.add_argument("--conv-mode", default="vicuna_v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--method", choices=["upper", "d2", "oar"], default="upper")
    parser.add_argument("--keep-k", type=int, default=0)
    parser.add_argument("--image-token-length", type=int, default=2928)
    parser.add_argument("--sys-length", type=int, default=35)
    parser.add_argument("--d2-prior-path", default=None)
    parser.add_argument("--similarity-threshold", type=float, default=0.8)
    parser.add_argument("--pivot-ratio", type=float, default=0.7)
    parser.add_argument("--spatial-weight", type=float, default=0.0)
    args = parser.parse_args()

    sys.path.insert(0, args.d2_root)
    sys.path.insert(0, args.llava_next_root)

    import d2pruner
    from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path,
        None,
        model_name,
        attn_implementation="eager",
    )
    if args.method in {"d2", "oar"}:
        if not args.d2_prior_path:
            raise ValueError(f"--d2-prior-path is required for {args.method}")
        model = d2pruner.apply_patch(
            model,
            use_fast_v=True,
            use_graph_attn=True,
            use_relative_attn=False,
            use_dart=False,
            fast_v_sys_length=args.sys_length,
            fast_v_image_token_length=args.image_token_length,
            fast_v_keep_k=args.keep_k,
            fast_v_attention_ratio=float(args.keep_k) / float(args.image_token_length),
            fast_v_agg_layer=2,
            similarity_threshold=args.similarity_threshold,
            pivot_ratio=args.pivot_ratio,
            spatial_weight=args.spatial_weight,
            d2_prior_path=args.d2_prior_path,
            use_d3=args.method == "oar",
            d3_pivot_ratio=0.65,
            d3_use_graph_mask=True,
        )

    questions = [json.loads(line) for line in open(args.question_file, encoding="utf-8")]
    if args.limit > 0:
        questions = questions[: args.limit]
    dataset = PopeDataset(
        questions,
        args.image_folder,
        tokenizer,
        image_processor,
        model.config,
        conv_templates,
        {
            "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
            "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
            "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
            "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
            "tokenizer_image_token": tokenizer_image_token,
            "process_images": process_images,
        },
        args.conv_mode,
    )
    loader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False, collate_fn=collate_fn)

    answers_path = Path(args.answers_file)
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    with answers_path.open("w", encoding="utf-8") as ans_file:
        for input_ids, image_tensor, image_sizes, lines in tqdm(loader, total=len(dataset)):
            line = lines[0]
            input_ids = input_ids.to(device="cuda", non_blocking=True)
            images = image_tensor.to(dtype=torch.float16, device="cuda", non_blocking=True)
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=images,
                    image_sizes=image_sizes,
                    do_sample=False,
                    temperature=0,
                    top_p=None,
                    num_beams=1,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                )
            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            ans_file.write(
                json.dumps(
                    {
                        "question_id": line["question_id"],
                        "prompt": line["text"],
                        "text": outputs,
                        "answer_id": shortuuid.uuid(),
                        "model_id": model_name,
                        "metadata": {},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
