#!/usr/bin/env python3
"""Model ID registry for 23 evaluated systems. Checkpoint revisions must be verified before reproduction."""
from __future__ import annotations
import argparse
import json

MODEL_REGISTRY = {
    "llm-jp-4-33b-thinking": {"id": "llm-jp/llm-jp-4-33b-thinking", "family": "llm-jp", "size": "33B label / 33,219,548,160 total", "loader": "causal", "thinking": True, "trust_remote_code": True, "max_total_parameters": 33_219_548_160, "size_exception": "Nominal 33B checkpoint exceeds the general limit."},
    "llm-jp-4-32b-a3b-thinking": {"id": "llm-jp/llm-jp-4-32b-a3b-thinking", "family": "llm-jp", "size": "32,139,028,992 total / 3,827,476,992 active (MoE)", "loader": "causal", "thinking": True, "trust_remote_code": True},
    "llm-jp-4-8b-thinking": {"id": "llm-jp/llm-jp-4-8b-thinking", "family": "llm-jp", "size": "8,590,200,832 total", "loader": "causal", "thinking": True, "trust_remote_code": True},
    "llm-jp-4-8b-instruct": {"id": "llm-jp/llm-jp-4-8b-instruct", "family": "llm-jp", "size": "8,590,200,832 total", "loader": "causal", "thinking": False, "trust_remote_code": True},
    "qwen3.8-27b": {"id": "Qwen/Qwen3.8-27B", "family": "qwen", "size": "27B LM; about 28B including vision", "vintage": "2026", "loader": "multimodal", "thinking": True},
    "gemma4-31b-it": {"id": "google/gemma-4-31B-it", "family": "gemma", "size": "31B dense", "vintage": "2026", "loader": "multimodal", "thinking": True},
    "gemma4-26b-a4b-it": {"id": "google/gemma-4-26B-A4B-it", "family": "gemma", "size": "26B total / 4B active", "vintage": "2026", "loader": "multimodal", "thinking": True},
    "llama3.2-3b-instruct": {"id": "meta-llama/Llama-3.2-3B-Instruct", "family": "llama", "size": "3B", "vintage": "2024 (latest eligible text-only Llama generation verified)", "loader": "causal", "thinking": False},
    "llama3.1-8b-instruct": {"id": "meta-llama/Llama-3.1-8B-Instruct", "family": "llama", "size": "8B", "vintage": "2024 (additional size baseline, not latest generation)", "loader": "causal", "thinking": False},
    "swallow-8b-v0.5": {"id": "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5", "family": "japanese-llama", "size": "8B", "vintage": "Japanese-adapted Llama comparator", "loader": "causal", "thinking": False},
    "qwen3.6-27b": {"id": "Qwen/Qwen3.6-27B", "family": "qwen", "size": "27B LM; about 28B including vision", "vintage": "2026 (previous Qwen release comparator)", "loader": "multimodal", "thinking": True},
    "qwen3-8b": {"id": "Qwen/Qwen3-8B", "family": "qwen", "size": "8B", "vintage": "2025 (legacy judge comparator)", "loader": "causal", "thinking": True},
}

# Additional checkpoints in the 23-model paper evaluation.
MODEL_REGISTRY.update({
    "gemma4-12b-it": {"id": "google/gemma-4-12B-it", "family": "gemma", "size": "12B", "loader": "multimodal", "thinking": True},
    "qwen3.6-35b-a3b": {"id": "Qwen/Qwen3.6-35B-A3B", "family": "qwen", "size": "35B-A3B", "loader": "multimodal", "thinking": True, "max_total_parameters": 36_000_000_000},
    "gpt-oss-20b": {"id": "openai/gpt-oss-20b", "family": "gpt-oss", "size": "20B", "loader": "causal", "thinking": True},
    "llm-jp-4.1-8b-thinking": {"id": "llm-jp/llm-jp-4.1-8b-thinking", "family": "llm-jp", "size": "8B", "loader": "causal", "thinking": True, "trust_remote_code": True},
    "llm-jp-4.1-32b-a3b-thinking": {"id": "llm-jp/llm-jp-4.1-32b-a3b-thinking", "family": "llm-jp", "size": "32B-A3B", "loader": "causal", "thinking": True, "trust_remote_code": True},
    "llm-jp-4.1-33b-thinking": {"id": "llm-jp/llm-jp-4.1-33b-thinking", "family": "llm-jp", "size": "33B", "loader": "causal", "thinking": True, "trust_remote_code": True, "max_total_parameters": 33_219_548_160},
    "qwen3-swallow-8b-rl-v0.2": {"id": "tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2", "family": "japanese-qwen", "size": "8B", "loader": "causal", "thinking": True},
    "qwen3-swallow-30b-a3b-rl-v0.2": {"id": "tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2", "family": "japanese-qwen", "size": "30B-A3B", "loader": "causal", "thinking": True},
    "qwen3-swallow-32b-rl-v0.2": {"id": "tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2", "family": "japanese-qwen", "size": "32B", "loader": "causal", "thinking": True},
    "gpt-oss-swallow-20b-rl-v0.1": {"id": "tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1", "family": "japanese-gpt-oss", "size": "20B", "loader": "causal", "thinking": True},
    "abeja-qwq32b-reasoning-japanese-v1.0": {"id": "abeja/ABEJA-QwQ32b-Reasoning-Japanese-v1.0", "family": "japanese-qwq", "size": "32B", "loader": "causal", "thinking": True},
})

# Latest-family core plus optional older/Llama-Japanese baselines.
CORE_MODELS = ["qwen3.8-27b", "gemma4-31b-it", "gemma4-26b-a4b-it", "llama3.2-3b-instruct"]
DEFAULT_MODELS = CORE_MODELS + ["llama3.1-8b-instruct", "swallow-8b-v0.5"]
LLMJP_MODELS = ["llm-jp-4-33b-thinking", "llm-jp-4-32b-a3b-thinking",
                "llm-jp-4-8b-thinking", "llm-jp-4-8b-instruct"]
PAPER_MODELS = [
    "gemma4-12b-it", "gemma4-26b-a4b-it", "gemma4-31b-it",
    "qwen3-8b", "qwen3.6-27b", "qwen3.6-35b-a3b", "qwen3.8-27b",
    "gpt-oss-20b", "llama3.1-8b-instruct", "llama3.2-3b-instruct",
    "llm-jp-4-8b-instruct", "llm-jp-4-8b-thinking", "llm-jp-4-32b-a3b-thinking",
    "llm-jp-4-33b-thinking", "llm-jp-4.1-8b-thinking",
    "llm-jp-4.1-32b-a3b-thinking", "llm-jp-4.1-33b-thinking",
    "swallow-8b-v0.5", "qwen3-swallow-8b-rl-v0.2",
    "qwen3-swallow-30b-a3b-rl-v0.2", "qwen3-swallow-32b-rl-v0.2",
    "gpt-oss-swallow-20b-rl-v0.1", "abeja-qwq32b-reasoning-japanese-v1.0",
]
ALL_MODELS = PAPER_MODELS
DEFAULT_JUDGE = "google/gemma-4-31B-it"


def model_spec(value: str) -> tuple[str, dict]:
    if value in MODEL_REGISTRY:
        return value, MODEL_REGISTRY[value]
    for key, spec in MODEL_REGISTRY.items():
        if value == spec["id"]:
            return key, spec
    raise ValueError(f"Unregistered model {value!r}. Use model_registry.py list. Add a reviewed model to the registry explicitly.")


def parameter_limit(model: str) -> int:
    """Use total weights, never active MoE parameters; no global 34B relaxation."""
    _, spec = model_spec(model)
    return spec.get("max_total_parameters", 33_000_000_000)


def validate_parameter_count(model: str, total: int | None, limit_b: float | None = None) -> int:
    from decimal import Decimal
    import math
    limit = parameter_limit(model)
    if limit_b is not None:
        if not math.isfinite(limit_b) or limit_b <= 0:
            raise ValueError("max-total-params-b must be finite and positive")
        limit = min(limit, int(Decimal(str(limit_b)) * 1_000_000_000))
    if total is not None and total > limit:
        raise ValueError(f"{model}: {total:,} total parameters exceed the permitted {limit:,}")
    return limit


def default_thinking(model: str) -> str:
    _, spec = model_spec(model)
    return "on" if spec["family"] == "llm-jp" and spec["thinking"] else "off"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["list", "key", "id", "core", "default", "llmjp", "all", "paper", "default-thinking"])
    ap.add_argument("model", nargs="?")
    args = ap.parse_args()
    if args.action == "list":
        print(json.dumps(MODEL_REGISTRY, ensure_ascii=False, indent=2))
    elif args.action in ("core", "default", "llmjp", "all", "paper"):
        suites = dict(core=CORE_MODELS, default=DEFAULT_MODELS, llmjp=LLMJP_MODELS, all=ALL_MODELS, paper=PAPER_MODELS)
        print("\n".join(suites[args.action]))
    elif args.action == "default-thinking":
        print(default_thinking(args.model or ""))
    else:
        key, spec = model_spec(args.model or "")
        print(key if args.action == "key" else spec["id"])


if __name__ == "__main__":
    main()
