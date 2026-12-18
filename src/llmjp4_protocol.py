"""Extract the generated assistant's final channel without scoring analysis.

Uses the model tokenizer's token IDs, not string replacements. Some reviewed
checkpoints provide parse_harmony_message; older ones expose only the obsolete
response_schema API. The small structural parser below is used for those older
checkpoints. Neither path depends on Transformers' changing parse_response API.
"""
from __future__ import annotations
from typing import Any

TOKENS = ("<|start|>", "<|channel|>", "<|constrain|>", "<|message|>",
          "<|end|>", "<|return|>", "<|call|>")


def _local_messages(ids: list[int], vocab: dict) -> list[dict]:
    fields = dict(zip((vocab[t] for t in TOKENS[:4]), ("role", "channel", "constrain", "content")))
    ends = {vocab["<|end|>"]: "END", vocab["<|return|>"]: "END", vocab["<|call|>"]: "CALL"}
    messages: list[dict] = []
    sections: dict[str, list[int]] = {}
    current = None
    for token in ids:
        if token in fields:
            field = fields[token]
            if field == "role" and sections:
                raise ValueError("New Harmony message without a message terminator")
            if field in sections or current == "content":
                raise ValueError("Unexpected Harmony header marker inside an existing section")
            sections[field] = []
            current = field
        elif token in ends:
            if sections:
                messages.append(dict(sections, end=ends[token]))
            sections, current = {}, None
        elif current is not None:
            sections[current].append(token)
        else:
            raise ValueError("Unframed tokens cannot be interpreted as a final answer")
    if sections:
        messages.append(dict(sections, end="INCOMPLETE"))
    return messages


def _assistant_prefix(tokenizer: Any, vocab: dict, prefix_ids: list[int] | None,
                      prefix: str) -> list[int]:
    ids = list(prefix_ids or [])
    if not ids and prefix:
        # Only a trailing assistant header is eligible. Never re-parse the
        # question (which could contain strings resembling protocol tokens).
        tail = prefix.rsplit("<|start|>", 1)[-1]
        if tail.startswith("assistant") and "<|end|>" not in tail:
            ids = tokenizer.encode("<|start|>" + tail, add_special_tokens=False)
    starts = [i for i, token in enumerate(ids) if token == vocab["<|start|>"]]
    if not starts:
        return []
    tail = ids[starts[-1]:]
    # Templates in the reviewed checkpoints prefill only the assistant role.
    # Also allow a future template that prefills an empty analysis/final header.
    if any(token in tail for token in (vocab["<|end|>"], vocab["<|return|>"], vocab["<|call|>"])):
        return []
    if vocab["<|message|>"] in tail and tail[-1] != vocab["<|message|>"]:
        raise ValueError("Assistant prefill contains content; refusing ambiguous output parsing")
    text = tokenizer.decode(tail, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not text.startswith("<|start|>assistant"):
        return []
    return tail


def decode_llmjp4(tokenizer: Any, token_ids: list[int], *,
                  prefix_ids: list[int] | None = None, prefix: str = "") -> dict:
    response, reasoning = "", []
    parser = "llmjp4-token-sections"
    def result(status: str, error: str | None = None) -> dict:
        out = dict(response=response, thinking="\n".join(reasoning), parse_status=status, parser=parser)
        if error is not None:
            out["parse_error"] = error
        return out
    try:
        vocab = tokenizer.get_vocab()
        if any(t not in vocab for t in TOKENS) or len({vocab[t] for t in TOKENS}) != len(TOKENS):
            raise ValueError("LLM-jp Harmony tokens are missing or not distinct")
        ids = list(token_ids)
        if not ids:
            return result("missing_final")
        # A full assistant header emitted by the model needs no extra prefill.
        if ids[0] != vocab["<|start|>"]:
            ids = _assistant_prefix(tokenizer, vocab, prefix_ids, prefix) + ids
        # Validate framing independently even when a bundled native parser is
        # permissive. Never let a header-looking token inside content change
        # an analysis message into an apparently valid final answer.
        structural_messages = _local_messages(ids, vocab)
        native = getattr(tokenizer, "parse_harmony_message", None)
        if callable(native):
            parser = "tokenizer.parse_harmony_message"
            messages = []
            for msg in native(ids):
                fields = {}
                for field in ("role", "channel", "constrain", "content"):
                    seq = getattr(msg, field, None)
                    if seq is not None:
                        fields[field] = list(seq.token_ids)
                fields["end"] = getattr(msg.end, "name", str(msg.end))
                messages.append(fields)
        else:
            messages = structural_messages
        found_final = False
        for index, msg in enumerate(messages):
            def text(field: str) -> str:
                return tokenizer.decode(msg.get(field, []), skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False).strip()
            role, channel, content = text("role"), text("channel"), text("content")
            if msg["end"] == "CALL" or "to=" in role or "to=" in channel:
                response = ""
                return result("unexpected_tool_call")
            # The generated suffix may start with a channel after an assistant
            # role that was already part of the prompt.
            if role and role != "assistant":
                response = ""
                return result("unexpected_role")
            if not role and index != 0:
                raise ValueError("Missing assistant role after the first message")
            if channel == "analysis":
                reasoning.append(content)
            elif channel == "final":
                if found_final:
                    response = ""
                    return result("ambiguous_final")
                response, found_final = content, True
            elif content and channel not in ("commentary",):
                raise ValueError("Missing or unknown Harmony channel")
        if not found_final:
            return result("missing_final")
        return result("ok" if response else "empty_final")
    except Exception as exc:
        response = ""
        return result("parse_error", str(exc))
