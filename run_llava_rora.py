import argparse
import torch
import os
import json
import time
from tqdm import tqdm
try:
    import shortuuid
except ImportError:
    import uuid

    class shortuuid:
        @staticmethod
        def uuid():
            return uuid.uuid4().hex

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from torch.utils.data import Dataset, DataLoader

from PIL import Image
import math
import rora


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(os.path.join(self.image_folder, image_file)).convert('RGB')
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor, image.size

    def __len__(self):
        return len(self.questions)


def collate_fn(batch):
    input_ids, image_tensors, image_sizes = zip(*batch)
    input_ids = torch.stack(input_ids, dim=0)
    image_tensors = torch.stack(image_tensors, dim=0)
    return input_ids, image_tensors, image_sizes


# DataLoader
def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, batch_size=1, num_workers=4):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    return data_loader


def build_generation_kwargs(args):
    do_sample = bool(args.temperature > 0)
    kwargs = {
        "do_sample": do_sample,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
    }
    if do_sample:
        kwargs["temperature"] = args.temperature
        if args.top_p is not None:
            kwargs["top_p"] = args.top_p
    return kwargs


def _timed_call_ms(callable_fn):
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = callable_fn()
        end.record()
        torch.cuda.synchronize()
        return result, float(start.elapsed_time(end))

    started = time.perf_counter()
    result = callable_fn()
    return result, (time.perf_counter() - started) * 1000.0


def _summarize_profile_values(values):
    values = sorted(float(value) for value in values)
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "p90_ms": None,
            "min_ms": None,
            "max_ms": None,
        }

    midpoint = len(values) // 2
    if len(values) % 2:
        median = values[midpoint]
    else:
        median = (values[midpoint - 1] + values[midpoint]) / 2.0
    p90_index = min(len(values) - 1, int(round((len(values) - 1) * 0.90)))
    return {
        "count": len(values),
        "mean_ms": sum(values) / len(values),
        "median_ms": median,
        "p90_ms": values[p90_index],
        "min_ms": values[0],
        "max_ms": values[-1],
    }


def _write_table4_profile(profile_path, profile):
    if not profile_path or profile is None:
        return
    output_path = os.path.expanduser(profile_path)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    try:
        import rora.patch as rora_patch

        get_patch_profile = getattr(rora_patch, "get_table4_patch_profile", None)
        if get_patch_profile is not None:
            for name, values in get_patch_profile().items():
                profile.setdefault(name, []).extend(values)
    except Exception as exc:
        profile.setdefault("hook_errors", []).append(f"rora_patch_profile:{type(exc).__name__}:{exc}")
    payload = {
        "summary": {
            name: _summarize_profile_values(values)
            for name, values in profile.items()
            if name.endswith("_ms")
        },
        "hook_errors": profile.get("hook_errors", []),
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def install_table4_profile_hooks(args):
    if not args.table4_profile_file:
        return None

    profile = {"rora_visual_ms": [], "rora_select_ms": [], "graph_select_ms": [], "hook_errors": []}

    try:
        import llava.model.llava_arch as llava_arch

        original_rora_visual = llava_arch.RoRAVisualAllocator

        def timed_rora_visual(*hook_args, **hook_kwargs):
            result, elapsed_ms = _timed_call_ms(lambda: original_rora_visual(*hook_args, **hook_kwargs))
            profile["rora_visual_ms"].append(elapsed_ms)
            return result

        llava_arch.RoRAVisualAllocator = timed_rora_visual
    except Exception as exc:
        profile["hook_errors"].append(f"rora_visual:{type(exc).__name__}:{exc}")

    try:
        import rora.patch as rora_patch

        original_rora_select = rora_patch._rora_select_indices

        def timed_rora_select(*hook_args, **hook_kwargs):
            result, elapsed_ms = _timed_call_ms(lambda: original_rora_select(*hook_args, **hook_kwargs))
            profile["rora_select_ms"].append(elapsed_ms)
            return result

        rora_patch._rora_select_indices = timed_rora_select
    except Exception as exc:
        profile["hook_errors"].append(f"rora:{type(exc).__name__}:{exc}")

    try:
        import rora.graph as rora_graph

        original_graph_select = rora_graph.select_diverse_tokens_with_core

        def timed_graph_select(*hook_args, **hook_kwargs):
            result, elapsed_ms = _timed_call_ms(lambda: original_graph_select(*hook_args, **hook_kwargs))
            profile["graph_select_ms"].append(elapsed_ms)
            return result

        rora_graph.select_diverse_tokens_with_core = timed_graph_select

        if hasattr(rora_graph, "select_diverse_tokens_with_core_fast"):
            original_fast_graph_select = rora_graph.select_diverse_tokens_with_core_fast

            def timed_fast_graph_select(*hook_args, **hook_kwargs):
                result, elapsed_ms = _timed_call_ms(lambda: original_fast_graph_select(*hook_args, **hook_kwargs))
                profile["graph_select_ms"].append(elapsed_ms)
                return result

            rora_graph.select_diverse_tokens_with_core_fast = timed_fast_graph_select
    except Exception as exc:
        profile["hook_errors"].append(f"graph:{type(exc).__name__}:{exc}")

    return profile


def configure_rora_visual_pruner(args, model):
    if not args.use_rora_visual_pruner:
        return
    if args.rora_visual_keep_k <= 0:
        raise ValueError("--rora-visual-keep-k must be positive when --use-rora-visual-pruner is set")
    model.config.rora_visual_enable = True
    model.config.rora_visual_keep_tokens = int(args.rora_visual_keep_k)
    model.config.rora_visual_keep_rate = float(args.rora_visual_keep_k) / float(args.fast_v_image_token_length)
    model.config.rora_visual_num_patches = int(args.rora_visual_num_patches)
    model.config.rora_visual_mode = str(args.rora_visual_mode)
    print(
        "[rora-visual] enabled "
        f"keep_k={args.rora_visual_keep_k} image_tokens={args.fast_v_image_token_length} "
        f"keep_rate={model.config.rora_visual_keep_rate:.6f} "
        f"num_patches={args.rora_visual_num_patches} mode={args.rora_visual_mode}",
        flush=True,
    )


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    # RoRA prunes with absolute kept positions; SDPA can trip CUDA index asserts
    # on that pruned-position path, so keep the supported eager backend.
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path,
        args.model_base,
        model_name,
        attn_implementation="eager",
    )
    table4_profile = install_table4_profile_hooks(args)
    configure_rora_visual_pruner(args, model)
    if args.use_rora_pruner:
        model = rora.apply_patch(
            model,
            use_fast_v=True,
            use_graph_attn=args.use_graph_attn,
            use_relative_attn=args.use_relative_attn,
            fast_v_sys_length=args.fast_v_sys_length,
            fast_v_image_token_length=args.fast_v_image_token_length,
            fast_v_keep_k=args.fast_v_keep_k,
            fast_v_attention_ratio=args.fast_v_attention_ratio,
            fast_v_agg_layer=args.fast_v_agg_layer,
            similarity_threshold=args.similarity_threshold,
            core_ratio=args.core_ratio,
            spatial_weight=args.spatial_weight,
            rora_prior_path=args.rora_prior_path,
            rora_object_prior_dir=args.rora_object_prior_dir,
            rora_object_prior_weight=args.rora_object_prior_weight,
            rora_detail_count=args.rora_detail_count,
            rora_detail_profile=args.rora_detail_profile,
            rora_detail_mode=args.rora_detail_mode,
            rora_detail_aar_gate=args.rora_detail_aar_gate,
            rora_context_mix_score=args.rora_context_mix_score,
            rora_context_mix=args.rora_context_mix,
            use_rora=args.use_rora,
            rora_core_ratio=args.rora_core_ratio,
            rora_aar_anchor_count=args.rora_aar_anchor_count,
            rora_aar_radius=args.rora_aar_radius,
            rora_aar_weight=args.rora_aar_weight,
            rora_aar_inside_value=args.rora_aar_inside_value,
            rora_aar_outside_value=args.rora_aar_outside_value,
            rora_use_graph_mask=args.rora_use_graph_mask,
            table4_profile_enabled=bool(args.table4_profile_file),
            save_pt=args.save_pt,
            save_path=args.save_path,
        )
        print(
            "[native-rora] enabled "
            f"graph={args.use_graph_attn} relative={args.use_relative_attn} "
            f"ratio={args.fast_v_attention_ratio:.6f} "
            f"agg_layer={args.fast_v_agg_layer} sys={args.fast_v_sys_length} "
            f"image_tokens={args.fast_v_image_token_length} keep_k={args.fast_v_keep_k} "
            f"sim={args.similarity_threshold} core={args.core_ratio} "
            f"spatial={args.spatial_weight} prior={args.rora_prior_path} fast_graph={args.use_fast_graph} "
            f"rora_prior={args.rora_object_prior_dir} rora_lambda={args.rora_object_prior_weight} "
            f"rora_detail={args.rora_detail_count}:{args.rora_detail_profile}:{args.rora_detail_mode} "
            f"detail_aar_gate={args.rora_detail_aar_gate} "
            f"context_mix={args.rora_context_mix_score}:{args.rora_context_mix} "
            f"rora={args.use_rora} core_ratio={args.rora_core_ratio} "
            f"aar=anchors{args.rora_aar_anchor_count}/r{args.rora_aar_radius}/"
            f"w{args.rora_aar_weight}/in{args.rora_aar_inside_value}/out{args.rora_aar_outside_value}/"
            f"graphmask{args.rora_use_graph_mask}"
        )

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    data_loader = create_data_loader(questions, args.image_folder, tokenizer, image_processor, model.config)
    generation_kwargs = build_generation_kwargs(args)

    for (input_ids, image_tensor, image_sizes), line in tqdm(zip(data_loader, questions), total=len(questions)):
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device='cuda', non_blocking=True)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True),
                image_sizes=image_sizes,
                **generation_kwargs)

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        # ans_file.flush()
    ans_file.close()
    _write_table4_profile(args.table4_profile_file, table4_profile)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--use-rora-visual-pruner", action="store_true")
    parser.add_argument("--rora-visual-keep-k", type=int, default=0)
    parser.add_argument("--rora-visual-num-patches", type=int, default=16)
    parser.add_argument("--rora-visual-mode", type=str, default="original")
    parser.add_argument("--table4-profile-file", type=str, default="")
    parser.add_argument("--use-rora-pruner", action="store_true")
    parser.add_argument("--use-rora", action="store_true")
    parser.add_argument("--use-graph-attn", action="store_true")
    parser.add_argument("--use-relative-attn", action="store_true")
    parser.add_argument("--use-fast-graph", action="store_true")
    parser.add_argument("--rora-prior-path", type=str, default=None)
    parser.add_argument("--fast-v-sys-length", type=int, default=35)
    parser.add_argument("--fast-v-image-token-length", type=int, default=576)
    parser.add_argument("--fast-v-keep-k", type=int, default=0)
    parser.add_argument("--fast-v-attention-ratio", type=float, default=0.5)
    parser.add_argument("--fast-v-agg-layer", type=int, default=2)
    parser.add_argument("--similarity-threshold", type=float, default=0.8)
    parser.add_argument("--core-ratio", type=float, default=0.7)
    parser.add_argument("--spatial-weight", type=float, default=0.5)
    parser.add_argument("--rora-object-prior-dir", type=str, default=None)
    parser.add_argument("--rora-object-prior-weight", type=float, default=0.0)
    parser.add_argument("--rora-detail-count", type=int, default=0)
    parser.add_argument("--rora-detail-profile", type=str, default="v1")
    parser.add_argument("--rora-detail-mode", type=str, default="reserve")
    parser.add_argument("--rora-detail-aar-gate", type=float, default=0.0)
    parser.add_argument("--rora-context-mix-score", type=str, default="graph", choices=["graph", "rora", "mix"])
    parser.add_argument("--rora-context-mix", type=float, default=0.5)
    parser.add_argument("--rora-core-ratio", type=float, default=0.7)
    parser.add_argument("--rora-aar-anchor-count", type=int, default=24)
    parser.add_argument("--rora-aar-radius", type=int, default=2)
    parser.add_argument("--rora-aar-weight", type=float, default=0.05)
    parser.add_argument("--rora-aar-inside-value", type=float, default=0.25)
    parser.add_argument("--rora-aar-outside-value", type=float, default=1.0)
    parser.add_argument("--rora-use-graph-mask", action="store_true")
    parser.add_argument("--save-pt", action="store_true")
    parser.add_argument("--save-path", type=str, default="")
    args = parser.parse_args()

    eval_model(args)
