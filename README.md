# RoRA: Role-Oriented Regional Allocation for Visual Token Pruning in MLLMs

This repository contains the official implementation of **RoRA**, a training-free
visual token pruning method for multimodal large language models (MLLMs).

RoRA performs pruning during inference by allocating the retained visual-token
budget across complementary roles:

- a semantic core selected from debiased attention;
- attention-anchored regional context;
- optional detail-repair tokens for fine-grained evidence.

The current release includes the LLaVA/LLaVA-NeXT implementation, utilities for
building D2-style attention priors, POPE evaluation helpers, and the Qwen2.5-VL
patch used in our experiments.

## News

- **2026-08-07**: Initial public release.

## Installation

```bash
git clone https://github.com/LukieLuu/RoRA.git
cd RoRA
conda create -n rora python=3.10 -y
conda activate rora
pip install -r requirements.txt
pip install -e .
```

Install PyTorch according to your CUDA version before running large-model
experiments. This repository does not include model weights or datasets.

## Repository Structure

```text
d2pruner/                       # D2/RoRA pruning patch and graph utilities
llava/                          # LLaVA-compatible inference modules
holov_lmms_eval/                # lmms-eval adapters used by the project
qwen_patch/                     # Qwen2.5-VL RoRA patch
tools/d2pruner/                 # prior construction tools
scripts/eval_pope_yesno_f1.py   # POPE yes/no accuracy and F1 evaluation
scripts/generate_pope_llava_next.py
native_model_vqa_loader_d2.py   # LLaVA VQA generation entry point
```

## Build a D2 Attention Prior

RoRA can use a D2-style positional attention prior. The script below builds an
average attention prior from a calibration JSONL file.

```bash
python tools/d2pruner/build_d2_avg_attention.py \
  --model-path /path/to/llava-v1.5-7b \
  --question-file /path/to/calibration.jsonl \
  --image-folder /path/to/images \
  --out-dir outputs/d2_prior
```

The resulting prior can be passed to RoRA with `--d2-prior-path`.

## Run LLaVA / LLaVA-1.5

```bash
python native_model_vqa_loader_d2.py \
  --model-path /path/to/llava-v1.5-7b \
  --question-file /path/to/questions.jsonl \
  --image-folder /path/to/images \
  --answers-file outputs/rora_answers.jsonl \
  --use-d2-pruner \
  --use-graph-attn \
  --use-d3 \
  --fast-v-sys-length 35 \
  --fast-v-image-token-length 576 \
  --fast-v-keep-k 192 \
  --fast-v-agg-layer 2 \
  --d2-prior-path outputs/d2_prior/avg_attn/layer_1.pt \
  --d3-pivot-ratio 0.7 \
  --d3-cluster-anchor-count 20 \
  --d3-cluster-radius 2 \
  --d3-cluster-weight 0.05 \
  --d3-use-graph-mask
```

For LLaVA-NeXT, use the same patching path with the appropriate visual-token
length and model loader. `scripts/generate_pope_llava_next.py` provides a
minimal POPE generation example.

## Evaluate POPE

```bash
python scripts/eval_pope_yesno_f1.py \
  --question-file /path/to/pope.jsonl \
  --result-file outputs/rora_answers.jsonl \
  --output-json outputs/rora_pope_f1.json
```

## Qwen2.5-VL

The Qwen2.5-VL implementation used in our experiments is provided in
`qwen_patch/`. It is intended to be applied to the corresponding Qwen2.5-VL
evaluation environment. In this path, RoRA is selected with `pruner_method=d3`.

## Citation

```bibtex
@article{lu2026rora,
  title={RoRA: Role-Oriented Regional Allocation for Visual Token Pruning in MLLMs},
  author={Lu, Qiyanhui and Wu, Han and Xu, Rongjian and Luo, Tingzhang and Fan, Cheng and Chen, Xinghao and Dong, Minjing and Yang, Jufeng and Guo, Jianyuan},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

This codebase builds on the LLaVA and HoloV ecosystems and follows the public
release style of recent training-free MLLM token-pruning projects such as
D2Pruner. We thank the authors of these projects for their open-source efforts.

## License

This project is released under the Apache-2.0 license.
