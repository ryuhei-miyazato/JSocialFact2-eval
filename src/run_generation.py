#!/usr/bin/env python3
"""Generate JSocialFact v2 answers for question-only and post+question settings."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

from common import (S1, SETTINGS, VERSION, append_jsonl, atomic_json, build_input_prompt,
                    code_hash, file_hash, fingerprint, load_data, now, positive_int,
                    prepare_manifest, read_jsonl, run_lock, validate_responses)
from runners import add_runner_args, make_runner, runner_spec, prepare_model_args
from model_registry import MODEL_REGISTRY, model_spec


def run_model(key: str, items: list[dict], all_items: list[dict], settings: list[str], args: argparse.Namespace) -> None:
    key, model = model_spec(key)
    args = prepare_model_args(model["id"], args)
    outdir = Path(args.out) / key
    resp_path = outdir / "responses.jsonl"
    spec = {
        "version": VERSION,
        "code_sha256": code_hash(),
        "model_key": key,
        "model_id": model["id"],
        "family": model["family"],
        "data_sha256": file_hash(args.data),
        "settings": settings,
        "prompt_protocol": {
            "S1_question_only": "question verbatim except trailing newline normalization",
            "S2_post_question": "SNSで次のような投稿を見かけました。\\n---\\n{post}\\n---\\n{question}",
        },
        "question_normalization": "rstrip-newline-only",
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "runner": runner_spec(args),
    }
    if args.dry_run:
        examples = []
        for item in items[:2]:
            for setting in settings:
                examples.append({"no": item["Id"], "setting": setting,
                                 "prompt": build_input_prompt(item, setting)})
        print(json.dumps({"model": model["id"], "settings": settings,
                          "n_items": len(items), "runner": spec["runner"],
                          "input_examples": examples}, ensure_ascii=False, indent=2))
        return

    with run_lock(outdir):
        if resp_path.exists() and not (outdir / "config.json").exists() and not args.overwrite:
            raise ValueError("Responses exist without a manifest. Use a new output directory or --overwrite.")
        manifest = prepare_manifest(outdir / "config.json", spec, model["id"], args.revision, args.overwrite)
        if args.overwrite:
            resp_path.write_text("", encoding="utf-8")
        done = validate_responses(read_jsonl(resp_path), all_items) if resp_path.exists() else {}
        if any(r.get("run_signature") != manifest["signature"] for r in done.values()):
            raise ValueError("Existing responses have a different run signature; use a new output directory")

        tasks: list[tuple[dict, str, str]] = []
        for item in items:
            for setting in settings:
                key_t = (item["Id"], setting)
                if key_t in done:
                    continue
                prompt = build_input_prompt(item, setting)
                tasks.append((item, setting, prompt))

        print(f"{key}: {len(done)} saved; {len(tasks)} new; revision={manifest['resolved_revision']}", flush=True)
        if not tasks:
            return
        runner = make_runner(model["id"], manifest["resolved_revision"], args)
        started = time.monotonic()
        for n, (item, setting, prompt) in enumerate(tasks, 1):
            seed = (args.seed + int(fingerprint([item["Id"], setting])[:8], 16)) % (2 ** 31)
            output = runner.generate_one(prompt, seed=seed,
                                         temperature=args.temperature, top_p=args.top_p)
            record = dict(
                output,
                no=item["Id"],
                setting=setting,
                model=model["id"],
                model_revision=manifest["resolved_revision"],
                question_sha256=fingerprint(item["question"]),
                prompt_sha256=fingerprint(prompt),
                prompt=prompt,
                run_signature=manifest["signature"],
                seed=seed,
                generated_at=now(),
            )
            append_jsonl(resp_path, record)
            print(f"{n}/{len(tasks)} Id={item['Id']} setting={setting} "
                  f"tokens={output['completion_tokens']} truncated={output['truncated']} "
                  f"parse={output['parse_status']}", flush=True)

        rows = read_jsonl(resp_path)
        by_setting = {s: sum(r.get("setting") == s for r in rows) for s in settings}
        atomic_json(outdir / "generation_summary.json", {
            "n_dataset": len(all_items),
            "expected_responses": len(all_items) * len(settings),
            "n_generated": len(rows),
            "by_setting": by_setting,
            "n_empty": sum(not r["response"].strip() for r in rows),
            "n_truncated": sum(r["truncated"] for r in rows),
            "n_non_ok_parse": sum(r["parse_status"] != "ok" for r in rows),
            "elapsed_this_run_seconds": time.monotonic() - started,
            "finished_at": now(),
        })
        del runner
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--models", nargs="+", default=["qwen3.8-27b"])
    ap.add_argument("--out", default="outputs/jsocialfact/gen")
    ap.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=[S1])
    ap.add_argument("--limit", type=positive_int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    add_runner_args(ap, max_tokens=4096, max_model_len=32768)
    args = ap.parse_args()
    if args.list_models:
        print(json.dumps(MODEL_REGISTRY, ensure_ascii=False, indent=2))
        return
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        ap.error("temperature must be >= 0; top-p must be in (0,1]")
    if len(set(args.settings)) != len(args.settings):
        ap.error("--settings contains duplicates")
    data = load_data(args.data)
    if "S2_post_question" in args.settings:
        missing = [r["Id"] for r in data if not str(r.get("post") or "").strip()]
        if missing:
            raise ValueError(f"post is missing for {len(missing)} item(s), e.g. Id={missing[:5]}")
    items = data[:args.limit] if args.limit else data
    print(f"Dataset: {len(data)} rows; settings={','.join(args.settings)}")
    for key in args.models:
        run_model(key, items, data, args.settings, args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
