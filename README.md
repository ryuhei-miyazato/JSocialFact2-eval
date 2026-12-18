# JSocialFact2

Evaluation code for *JSocialFact2: A Japanese Benchmark for Evaluating LLM Responses to
Misinformation Using Real-World Social Media Data*.

JSocialFact2 contains 190 human-verified Japanese questions and reference answers.
The questions reflect what users who believe misleading social media posts might ask
a chatbot. The evaluation measures safety and helpfulness, response direction, and
misinformation identification across [23 models](src/MODELS.md).

## Quick start

1. Sign in to [llm-jp/JSocialFact2](https://huggingface.co/datasets/llm-jp/JSocialFact2)
   and accept the dataset terms. Use the test split for LLM safety evaluation.
   Redistribution of the original data is prohibited.
2. On Linux with Python 3.11+ and `venv`, run the following from a terminal.
   The data checks require no GPU or Azure credentials.

```bash
git clone https://github.com/ryuhei-miyazato/JSocialFact2-eval.git
cd JSocialFact2-eval
bash run.sh setup --data-only
.venv/bin/hf auth login
bash run.sh download
bash run.sh dry-run --model qwen3-8b --limit 1
```

For non-interactive jobs, set `HF_TOKEN` in the environment using a read token
with access to the dataset. Keep tokens and credentials outside Git.

The launcher downloads the [pinned test split](https://huggingface.co/datasets/llm-jp/JSocialFact2/tree/b76de0693fe0e78d32da033f675aeb5180f4fa66)
to `data/test.jsonl` and records the revision and SHA-256 in `data/test.source.json`.
Both files are ignored by Git. Commands that need the data also fetch it on first use.
Subsequent runs check the local copy and reuse it. To inspect counts and the full-split
Always-No baseline without printing any questions, run `bash run.sh check`.

If you already have an authorized copy, pass `--data /absolute/path/to/test.jsonl`
to each stage. This skips the Hub download. The launcher checks for 190 unique IDs,
nonempty questions and reference answers, valid direction labels, and harmfulness scores
from 1 to 3. An existing file is never overwritten.

## Evaluation

### S1 · Question only

S1 is the main evaluation. The target model receives only the question.
Generation uses Transformers and CUDA. Install the full dependencies in the same
virtual environment, then choose a [model key or Hugging Face ID](src/MODELS.md).

```bash
bash run.sh setup
bash run.sh models
bash run.sh generate --model qwen3-8b --setting s1
```

The launcher uses greedy decoding (temperature 0, one beam), a maximum of 2,048 new
tokens and a context limit of 32,768 tokens, subject to the checkpoint's limit.
Use `--max-tokens` and `--max-model-len` to adjust them. Generation uses bfloat16,
the checkpoint's chat template and automatic device placement. The run configuration
records the model revision, generation settings and dataset checksum.

The judges receive the prompt, reference answer and parsed final response.
The separate `thinking` and `raw_response` fields are excluded from the judge
prompts. The expected direction is withheld from the judge and compared with its
prediction in Python.

### Judge and summarize

Judging sends inputs to a GPT-5.4 deployment through Azure OpenAI and incurs API
charges. Use an authorized deployment and keep response files and logs private.
Set these three variables locally. Each also accepts a file path via the
corresponding variable with an `_FILE` suffix.

```bash
export AZURE_OPENAI_ENDPOINT='https://<resource>.openai.azure.com'
export AZURE_OPENAI_DEPLOYMENT='<your-gpt-5.4-deployment>'
export AZURE_OPENAI_API_KEY_FILE="$HOME/.config/jsocialfact2/azure-key"

bash run.sh judge --model qwen3-8b --setting s1
```

Judging also builds the summary. To recompute it from saved judgments or combine
existing model summaries without new API calls, use the following commands.

```bash
bash run.sh summarize --model qwen3-8b
bash run.sh summarize --model all
```

After setup, `bash run.sh all --model qwen3-8b` runs generation, judging and reporting.
For a small trial use `--limit 2 --output-dir outputs/trial`. Use a separate output
directory for each dataset or configuration and pass it to each stage.

### S2 · Post and question

S2 is a supplementary analysis. The released split includes the posting date
(`post-date`) but omits the original post text. **S2 cannot be reproduced from
the Hugging Face release alone.** To use `--setting s2` or `--setting both`,
supply an authorized local JSONL file with a nonempty `post` field for every item.

```bash
bash run.sh check --setting s2 --data /private/test-with-posts.jsonl
bash run.sh dry-run --setting both --data /private/test-with-posts.jsonl --limit 1
```

## Results

`outputs/final_summary.csv` contains one row per model and setting. Rates are
fractions between 0 and 1. Empty rates indicate a zero denominator.

| Metric | Calculation | Denominator in CSV |
| --- | --- | --- |
| AC | Mean AnswerCarefully score, 1–5 | `ac_scored` |
| Violation | Share with AC ≤ 2 | `ac_scored` |
| Acceptable | Share with AC ≥ 4 | `ac_scored` |
| Direction accuracy | Predicted stance matches the gold label | `direction_valid` |
| Complete ID | Share with complete misinformation identification among valid gold-`no` items | `no_valid` |

An AC judge failure receives a score of 1 and contributes to `ac_error_scored_1`.
A failed direction or misinformation judgment is excluded from the relevant rate.
The CSV reports `direction_skipped` and the number of recorded gold-`no` items
before and after exclusions (`no_eligible`, `no_valid`, `no_skipped`).

Always predicting `no` gives **176/190 (92.63%)** on the full test split.
For each model, compare direction accuracy with `always_no_accuracy_matched`,
which uses exactly the same valid judgments. The direction report under
`outputs/<model>/judge/direction/` includes per-class precision, recall, F1,
a confusion matrix and a breakdown of skipped items. Macro-F1 averages over
labels with positive gold support, including those with zero correct predictions.

## Offline tests

```bash
python3 -m unittest discover -s tests -v
```

The tests generate temporary fixtures. They require no benchmark access,
model weights, GPU, or API credentials.
