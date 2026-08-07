from __future__ import annotations

import argparse


def build_result_subdir(
    table: str,
    model_name: str,
    tasks: str,
    keep_rate: str,
    limit: str,
    num_patches: str | None = None,
    keep_tokens: str | None = None,
    method_suffix: str | None = None,
) -> str:
    method = _method_segment(model_name, keep_rate, keep_tokens, method_suffix)
    if keep_tokens and num_patches:
        method = f"{method}_c{num_patches}"
    task = tasks.replace(",", "-")
    limit_segment = "full" if limit in ("", "full", "none", "None") else f"l{limit}"
    return f"{table}/{method}/{task}_{limit_segment}"


def _method_segment(
    model_name: str,
    keep_rate: str,
    keep_tokens: str | None = None,
    method_suffix: str | None = None,
) -> str:
    if method_suffix:
        if keep_tokens:
            return f"{method_suffix}_k{keep_tokens}"
        return method_suffix
    if model_name.endswith("_holov"):
        if keep_tokens:
            return f"holov_k{keep_tokens}"
        return f"holov_k{_compact_rate(keep_rate)}"
    return "base"


def _compact_rate(keep_rate: str) -> str:
    normalized = str(keep_rate).strip()
    if normalized.startswith("0."):
        return "0" + normalized[2:]
    return normalized.replace(".", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--keep-rate", default="0.333")
    parser.add_argument("--limit", default="2")
    parser.add_argument("--num-patches", default=None)
    parser.add_argument("--keep-tokens", default=None)
    parser.add_argument("--method-suffix", default=None)
    args = parser.parse_args()
    print(
        build_result_subdir(
            args.table,
            args.model,
            args.tasks,
            args.keep_rate,
            args.limit,
            args.num_patches,
            args.keep_tokens,
            args.method_suffix,
        )
    )


if __name__ == "__main__":
    main()
