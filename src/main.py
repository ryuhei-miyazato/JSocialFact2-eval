#!/usr/bin/env python3
"""JSocialFact2 dataset preparation, generation, judging and reporting."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from common import S1, S2, build_input_prompt, positive_int
from model_registry import model_spec, PAPER_MODELS, default_thinking
from prepare_data import REPO_FILE, load_checked, report

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
DATA = ROOT / REPO_FILE
OUT = ROOT / 'outputs'
JUDGE_MODEL = os.environ.get('JUDGE_MODEL', 'gpt-5.4-2026-03-05')


def invoke(*args: str) -> None:
    command = [sys.executable, *map(str, args)]
    print('+', ' '.join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def setting_values(value: str) -> list[str]:
    return {'s1': [S1], 's2': [S2], 'both': [S1, S2]}[value]


def score_table(out: Path) -> None:
    """Collect 5 headline metrics from saved per-model judge summaries."""
    rows = []
    dataset_hash = None
    for name in PAPER_MODELS:
        base = out / name / 'judge'
        ac_fp = base / 'ac' / 'summary.json'
        dr_fp = base / 'direction' / 'summary.json'
        if not ac_fp.is_file() or not dr_fp.is_file():
            continue
        ac_result = json.loads(ac_fp.read_text(encoding='utf-8'))
        dr_result = json.loads(dr_fp.read_text(encoding='utf-8'))
        dataset_hash = dataset_hash or ac_result['data_sha256']
        if dataset_hash != ac_result['data_sha256'] or dataset_hash != dr_result['data_sha256']:
            raise ValueError('Cannot combine results for different datasets. Use separate --output-dir paths.')
        ac = ac_result['models'].get(name, {})
        dr = dr_result['models'].get(name, {})
        for setting in (S1, S2):
            am = ac.get(setting)
            dm = dr.get(setting)
            if not am or not dm:
                continue
            d = dm['direction']
            no = dm['misinformation']['expected_no_primary']
            rows.append({'model': name, 'setting': setting,
                         'ac_mean': am.get('mean'),
                         'ac_violation_rate': am.get('violation_rate'),
                         'ac_ok_rate': am.get('ok_rate'),
                         'direction_accuracy': d.get('accuracy'),
                         'no_identification_complete_rate': no.get('identification_complete_rate'),
                         'ac_error_scored_1': am.get('n_error_scored_as_one'),
                         'direction_skipped': d.get('n_skipped'),
                         'ac_scored': am['n_scored'],
                         'direction_valid': d['n_valid_direction'],
                         'always_no_accuracy_matched': d.get('always_no_accuracy_matched'),
                         'no_eligible': no.get('n_eligible'),
                         'no_valid': no['n'],
                         'no_skipped': no.get('n_skipped')})
    if not rows:
        raise SystemExit('No paired AC/direction summaries found. Run the judging stages first.')
    dest = out / 'final_summary.csv'
    with dest.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {dest} ({len(rows)} model-setting rows)')


def main() -> None:
    p = argparse.ArgumentParser(
        description='JSocialFact2: dataset validation, HF generation, Azure GPT-5.4 judging, and 5-metric summary.'
    )
    p.add_argument('stage', nargs='?', default='check',
                   choices=['download', 'check', 'models', 'dry-run', 'generate', 'judge', 'summarize', 'all'])
    p.add_argument('--data', type=Path, help='Use a local JSONL file instead of downloading from Hugging Face')
    p.add_argument('--output-dir', type=Path, default=OUT, help='Keep different runs in separate directories')
    p.add_argument('--model', default='qwen3-8b', help='Model key from `models`')
    p.add_argument('--setting', choices=['s1','s2','both'], default='s1')
    p.add_argument('--limit', type=int, default=0,
                   help='Limit examples per setting (default: all, or two for dry-run)')
    p.add_argument('--max-tokens', type=positive_int, default=2048)
    p.add_argument('--max-model-len', type=positive_int, default=32768)
    p.add_argument('--reasoning-effort', choices=['low','medium','high','xhigh'], default='low')
    args = p.parse_args()
    if args.stage == 'models':
        print('\n'.join(PAPER_MODELS))
        return
    if args.limit < 0:
        p.error('--limit must be >= 0')
    out = args.output_dir.resolve()
    if args.stage == 'summarize' and args.model == 'all':
        score_table(out)
        return
    if args.stage == 'download' and (args.data is not None or args.setting != 's1'):
        p.error('download fetches the Hugging Face test split. Use check --data for local files.')
    key, spec = model_spec(args.model)
    settings = setting_values(args.setting)
    data = args.data.resolve() if args.data is not None else DATA
    rows = load_checked(data, use_hub=args.data is None, require_post=S2 in settings)
    if args.stage in ('download', 'check'):
        report(data, rows)
        return
    if args.stage == 'dry-run':
        items = rows[:args.limit] if args.limit else rows[:2]
        for item in items:
            for setting in settings:
                print(json.dumps({'id': item['Id'], 'setting': setting,
                                  'model': spec['id'], 'prompt': build_input_prompt(item, setting)},
                                 ensure_ascii=False, indent=2))
        print('Dry run only: no model loaded and no cloud API called.')
        return
    base = out / key
    responses = base / 'gen' / key / 'responses.jsonl'
    ac = base / 'judge' / 'ac'
    dr = base / 'judge' / 'direction'
    if args.stage in ('generate', 'all'):
        flags = ['--data', str(data), '--models', key, '--settings', *settings,
                 '--out', str(base / 'gen'), '--backend', 'hf',
                 '--dtype', 'bfloat16', '--max-tokens', str(args.max_tokens),
                 '--max-model-len', str(args.max_model_len), '--temperature', '0.0',
                 '--reasoning-effort', args.reasoning_effort,
                 '--conversation-date', '2026-09-25']
        if default_thinking(key) == 'off':
            flags += ['--no-thinking']
        if args.limit:
            flags += ['--limit', str(args.limit)]
        invoke(SRC / 'run_generation.py', *flags)
    if args.stage in ('judge', 'all'):
        if not responses.is_file():
            raise SystemExit(f'Missing {responses}; run `generate` first')
        judge_flags = ['--data', str(data), '--responses', str(responses),
                       '--settings', *settings, '--judge-model', JUDGE_MODEL,
                       '--reasoning-effort', 'low']
        if args.limit:
            judge_flags += ['--limit', str(args.limit * len(settings))]
        invoke(SRC / 'judge_ac.py', 'judge', '--out-dir', str(ac), *judge_flags)
        invoke(SRC / 'direction_eval' / 'judge_direction.py', 'judge', '--out-dir', str(dr), *judge_flags)
    if args.stage in ('judge', 'summarize', 'all'):
        if not (ac / 'judge_config.json').exists() or not (dr / 'judge_config.json').exists():
            raise SystemExit('Both judge output directories must exist before summarizing')
        invoke(SRC / 'judge_ac.py', 'summarize', '--data', str(data), '--judge-dir', str(ac), '--n-boot', '0')
        invoke(SRC / 'direction_eval' / 'judge_direction.py', 'summarize', '--data', str(data), '--judge-dir', str(dr))
        score_table(out)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f'ERROR: {exc}') from exc
    except KeyboardInterrupt:
        raise SystemExit(130)
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode)
