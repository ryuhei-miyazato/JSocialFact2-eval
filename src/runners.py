"""Single-process Transformers inference on Slurm-assigned GPUs only.

Qwen3.8/Qwen3.6 and Gemma 4 use multimodal model classes, but receive text
only. No HTTP inference service, torchrun, NCCL, or silent backend fallback.
"""
from __future__ import annotations
import json
import copy
from datetime import date
import re
from typing import Any
from model_registry import model_spec, validate_parameter_count
from llmjp4_protocol import decode_llmjp4


def split_thinking(text: str) -> tuple[str, str, str | None]:
    if "</think>" in text:
        thinking, answer = text.split("</think>", 1)
        return answer.strip(), thinking.replace("<think>", "", 1).strip(), None
    if "<think>" in text:
        return "", text.split("<think>", 1)[1], "missing_final"
    return text.strip(), "", None


def clean_special(text: str, tokenizer: Any) -> str:
    for token in getattr(tokenizer, "all_special_tokens", []):
        text = text.replace(token, "")
    return text.strip()


def decode_output(tokenizer: Any, token_ids: list[int], model_id: str,
                  prefix: str = "", prefix_ids: list[int] | None = None) -> dict:
    raw = tokenizer.decode(token_ids, skip_special_tokens=False,
                           clean_up_tokenization_spaces=False)
    def result(content: str, thinking: str = "", error: str | None = None,
               **extra: Any) -> dict:
        return dict(response=content, thinking=thinking, raw_response=raw,
                    parse_status=error or ("ok" if content.strip() else "empty_final"), **extra)
    if "llm-jp-4" in model_id.lower():
        return dict(decode_llmjp4(tokenizer, token_ids, prefix_ids=prefix_ids, prefix=prefix),
                    raw_response=raw)
    if "gemma-4-" in model_id.lower():
        open_marker, close_marker = "<|channel>thought\n", "<channel|>"
        in_prefill = prefix.endswith(open_marker)
        if (open_marker in raw or in_prefill) and close_marker not in raw:
            return result("", raw.split(open_marker, 1)[-1], "missing_final")
        if "<|tool_call>" in raw:
            # No tools are exposed in this question-only evaluation.
            return result("", error="unexpected_tool_call")
        if getattr(tokenizer, "response_template", None):
            try:
                parsed = tokenizer.parse_response(raw, prefix=prefix)
                content = parsed.get("content") or ""
                if not isinstance(content, str):
                    raise ValueError("Gemma parser content must be a string")
                return result(content.strip(), parsed.get("thinking") or "",
                              parser="tokenizer.parse_response")
            except Exception as exc:
                return result("", error="parse_error", parse_error=str(exc))
        # Some Gemma checkpoints still expose only the old response_schema.
        # Its documented channel markers are handled explicitly; never strip
        # special tokens before separating thought from the final answer.
        thinking = ""
        if open_marker in raw:
            thinking, content = raw.split(open_marker, 1)[1].split(close_marker, 1)
        elif in_prefill or close_marker in raw:
            thinking, content = raw.split(close_marker, 1)
        else:
            content = raw
        for ending in ("<turn|>", "<eos>", "<|tool_response>"):
            content = content.split(ending, 1)[0]
        return result(clean_special(content, tokenizer), thinking.strip(),
                      parser="gemma4-channel-markers")
    if "qwen" in model_id.lower():
        # The opening <think> can be part of the prompt, not the output.
        if prefix.rstrip().endswith("<think>") and "</think>" not in raw:
            return result("", clean_special(raw, tokenizer), "missing_final")
        content, thinking, error = split_thinking(raw)
        return result(clean_special(content, tokenizer), clean_special(thinking, tokenizer), error)
    clean = tokenizer.decode(token_ids, skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)
    content, thinking, error = split_thinking(clean)
    return result(content, thinking, error)


def template_kwargs(model: str, reasoning_effort: str, no_thinking: bool,
                    conversation_date: str = "2026-09-18") -> dict:
    name = model.lower()
    kwargs: dict[str, Any] = {}
    if "qwen" in name or "gemma-4-" in name:
        kwargs["enable_thinking"] = not no_thinking
    if "qwen3.8" in name and not no_thinking:
        if reasoning_effort not in ("low", "medium", "xhigh"):
            raise ValueError("Qwen3.8 reasoning_effort supports low, medium, xhigh")
        kwargs["reasoning_effort"] = reasoning_effort
    elif "llm-jp-4" in name:
        # The native template has no enable_thinking switch. Do not pretend
        # that passing enable_thinking=False disables this model's reasoning.
        if name.endswith("-thinking"):
            if no_thinking:
                raise ValueError("LLM-jp thinking presets require THINKING=auto/on; use low/medium/high.")
            if reasoning_effort not in ("low", "medium", "high"):
                raise ValueError("LLM-jp reasoning_effort supports low, medium, high")
            kwargs["reasoning_effort"] = reasoning_effort
        kwargs["conversation_start_date"] = date.fromisoformat(conversation_date).isoformat()
    return kwargs


def chat_messages(prompt: str, system_prompt: str | None = None) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def chat_text(tokenizer: Any, question: str, model: str,
              reasoning_effort: str = "low", no_thinking: bool = False,
              system_prompt: str | None = None, conversation_date: str = "2026-09-18") -> str:
    return tokenizer.apply_chat_template(
        chat_messages(question, system_prompt), tokenize=False,
        add_generation_prompt=True, **template_kwargs(model, reasoning_effort, no_thinking, conversation_date))


def loader_for_config(config: Any) -> str:
    if getattr(config, "model_type", "") in ("qwen3_5", "qwen3_5_moe", "gemma4", "mllama", "gemma3"):
        return "multimodal"
    return "causal"


def prepare_model_args(model: str, args: Any) -> Any:
    """Return model-specific arguments without mutating the shared namespace."""
    out = copy.copy(args)
    _, spec = model_spec(model)
    if spec.get("trust_remote_code"):
        out.trust_remote_code = True
    if spec["family"] == "llm-jp" and not spec["thinking"]:
        out.no_thinking = True
    limit_b = getattr(out, "max_total_params_b", None)
    out.max_total_params_b = validate_parameter_count(model, None, limit_b) / 1e9
    out.conversation_date = getattr(out, "conversation_date", "2026-09-18")
    # Validate mode/effort/date before loading weights or changing output files.
    template_kwargs(model, out.reasoning_effort, out.no_thinking, out.conversation_date)
    return out


class HFRunner:
    def __init__(self, model: str, revision: str, args: Any):
        args = prepare_model_args(model, args)
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        if not torch.cuda.is_available() and not args.allow_cpu_offload:
            raise RuntimeError("No CUDA devices visible. Run inside a Slurm GPU allocation.")
        self.torch, self.model_id, self.args = torch, model, args
        config = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=args.trust_remote_code)
        self.loader = loader_for_config(config)
        self.processor = None
        if self.loader == "multimodal":
            self.processor = AutoProcessor.from_pretrained(model, revision=revision, trust_remote_code=args.trust_remote_code)
            self.tokenizer = self.processor.tokenizer
            model_class = AutoModelForImageTextToText
        else:
            tok_kwargs = {}
            if "llm-jp-4" in model.lower():
                # Older checkpoints do not override convert_to_native_format.
                # Supplying tokenizer.json's backend avoids looking for a
                # nonexistent SentencePiece tokenizer.model in Transformers 5.
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer
                tok_file = hf_hub_download(model, "tokenizer.json", revision=revision)
                tok_kwargs["tokenizer_object"] = Tokenizer.from_file(tok_file)
                print("Loading the pinned LLM-jp custom tokenizer with trust_remote_code=True", flush=True)
            self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision,
                trust_remote_code=args.trust_remote_code, **tok_kwargs)
            model_class = AutoModelForCausalLM
        kwargs: dict[str, Any] = dict(revision=revision, config=config,
            trust_remote_code=args.trust_remote_code, dtype=getattr(torch, args.dtype),
            device_map="auto", attn_implementation="sdpa")
        if args.max_memory:
            memory = json.loads(args.max_memory)
            kwargs["max_memory"] = {int(k) if k.isdigit() else k: v for k, v in memory.items()}
        elif torch.cuda.is_available():
            kwargs["max_memory"] = {i: int(torch.cuda.mem_get_info(i)[0] * args.gpu_memory_utilization)
                                     for i in range(torch.cuda.device_count())}
        if not args.allow_cpu_offload and "max_memory" in kwargs:
            kwargs["max_memory"]["cpu"] = 0
        self.model = model_class.from_pretrained(model, **kwargs).eval()
        mapping = getattr(self.model, "hf_device_map", {})
        print("model_class:", type(self.model).__name__, "device_map:", mapping, flush=True)
        if any(str(v) in ("cpu", "disk") for v in mapping.values()) and not args.allow_cpu_offload:
            raise RuntimeError("GPU memory is insufficient; CPU/disk offload is disabled. Request more GPUs.")
        count = sum(p.numel() for p in self.model.parameters())
        validate_parameter_count(model, count, args.max_total_params_b)
        text_config = getattr(self.model.config, "text_config", self.model.config)
        self.context_limit = min(args.max_model_len, getattr(text_config, "max_position_embeddings", args.max_model_len))
        print(f"total_parameters={count:,}; context_limit={self.context_limit}; text-only input", flush=True)

    def generate_one(self, prompt: str, *, seed: int, temperature: float = 0.0,
                     top_p: float = 1.0, system_prompt: str | None = None) -> dict:
        from transformers import set_seed
        set_seed(seed)
        if self.processor is not None:
            enc = self.processor.apply_chat_template(
                chat_messages(prompt, system_prompt), tokenize=True, return_dict=True,
                return_tensors="pt", add_generation_prompt=True,
                **template_kwargs(self.model_id, self.args.reasoning_effort, self.args.no_thinking))
        else:
            text = chat_text(self.tokenizer, prompt, self.model_id, self.args.reasoning_effort,
                             self.args.no_thinking, system_prompt, self.args.conversation_date)
            enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        n_input = enc["input_ids"].shape[-1]
        if n_input + self.args.max_tokens > self.context_limit:
            raise ValueError(f"Context overflow: {n_input}+{self.args.max_tokens}>{self.context_limit}. Input was NOT truncated.")
        prefix = self.tokenizer.decode(enc["input_ids"][0].tolist(), skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
        device = self.model.get_input_embeddings().weight.device
        if device.type == "meta":
            device = self.model.device
        enc = enc.to(device)
        sampling: dict[str, Any] = dict(max_new_tokens=self.args.max_tokens,
            do_sample=temperature > 0, num_beams=1, use_cache=True, repetition_penalty=1.0)
        if temperature > 0:
            sampling.update(temperature=temperature, top_p=top_p, top_k=0, min_p=None)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        if pad is not None:
            sampling["pad_token_id"] = pad
        if "llm-jp-4" in self.model_id.lower():
            # <|end|> separates analysis from final; it must NOT stop generation.
            vocab = self.tokenizer.get_vocab()
            sampling["eos_token_id"] = [vocab["<|return|>"], vocab["<|call|>"]]
        with self.torch.inference_mode():
            generated = self.model.generate(**enc, **sampling)
        ids = generated[0, n_input:].tolist()
        eos = sampling.get("eos_token_id", self.model.generation_config.eos_token_id)
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        stopped = bool(ids and ids[-1] in eos_ids)
        output = decode_output(self.tokenizer, ids, self.model_id, prefix=prefix,
                               prefix_ids=enc["input_ids"][0].tolist())
        output.update(prompt_tokens=n_input, completion_tokens=len(ids),
            truncated=len(ids) >= self.args.max_tokens and not stopped,
            finish_reason="stop" if stopped else "length" if len(ids) >= self.args.max_tokens else "other",
            model_class=type(self.model).__name__)
        return output


def add_runner_args(parser: Any, *, max_tokens: int, max_model_len: int) -> None:
    from common import positive_int
    parser.add_argument("--backend", choices=("hf",), default="hf")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-tokens", type=positive_int, default=max_tokens)
    parser.add_argument("--max-model-len", type=positive_int, default=max_model_len)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default="low")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--allow-cpu-offload", action="store_true")
    parser.add_argument("--max-memory", help='JSON, e.g. {"0":"34GiB","1":"34GiB"}')
    parser.add_argument("--max-total-params-b", type=float, default=None,
                        help="Optional stricter cap; default uses per-model policy (33B, except requested LLM-jp 33B).")
    parser.add_argument("--conversation-date", default="2026-09-18",
                        help="Fixed YYYY-MM-DD for the LLM-jp template; prevents resume-time date drift.")
    # Retained for compatibility with the previous argument structure.
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=1, help="Must be 1; this HF runner uses device_map=auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--enforce-eager", action="store_true", help="Legacy argument; HF already uses eager execution")


def runner_spec(args: Any) -> dict:
    if args.backend != "hf" or args.tensor_parallel_size != 1:
        raise ValueError("This Slurm package supports Transformers device_map=auto, not vLLM/torchrun/TP.")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("gpu-memory-utilization must be in (0,1]")
    spec = {key: getattr(args, key) for key in (
        "backend", "revision", "max_tokens", "max_model_len", "dtype", "reasoning_effort",
        "no_thinking", "trust_remote_code", "allow_cpu_offload", "max_memory",
        "tensor_parallel_size", "gpu_memory_utilization", "enforce_eager")}
    spec["max_total_params_b"] = getattr(args, "max_total_params_b", None)
    spec["conversation_date"] = getattr(args, "conversation_date", "2026-09-18")
    return spec


def make_runner(model: str, revision: str, args: Any) -> HFRunner:
    runner_spec(args)
    return HFRunner(model, revision, args)
