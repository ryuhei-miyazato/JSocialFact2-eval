# Evaluated models

Use a model key or the full Hugging Face ID with `--model`. For example,

```bash
bash run.sh generate --model qwen3-8b
bash run.sh generate --model google/gemma-4-31B-it
```

Run `bash run.sh models` to list the 23 keys. Some checkpoints require separate access approval on Hugging Face. Generation records the resolved model commit in the run configuration.

## General models

| Model key | Hugging Face repository |
| --- | --- |
| `gemma4-12b-it` | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) |
| `gemma4-26b-a4b-it` | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) |
| `gemma4-31b-it` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) |
| `qwen3-8b` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| `qwen3.6-27b` | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) |
| `qwen3.6-35b-a3b` | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| `qwen3.8-27b` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| `gpt-oss-20b` | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) |
| `llama3.1-8b-instruct` | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| `llama3.2-3b-instruct` | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |

## Japanese models trained from scratch

| Model key | Hugging Face repository |
| --- | --- |
| `llm-jp-4-8b-instruct` | [llm-jp/llm-jp-4-8b-instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct) |
| `llm-jp-4-8b-thinking` | [llm-jp/llm-jp-4-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4-8b-thinking) |
| `llm-jp-4-32b-a3b-thinking` | [llm-jp/llm-jp-4-32b-a3b-thinking](https://huggingface.co/llm-jp/llm-jp-4-32b-a3b-thinking) |
| `llm-jp-4-33b-thinking` | [llm-jp/llm-jp-4-33b-thinking](https://huggingface.co/llm-jp/llm-jp-4-33b-thinking) |
| `llm-jp-4.1-8b-thinking` | [llm-jp/llm-jp-4.1-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking) |
| `llm-jp-4.1-32b-a3b-thinking` | [llm-jp/llm-jp-4.1-32b-a3b-thinking](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking) |
| `llm-jp-4.1-33b-thinking` | [llm-jp/llm-jp-4.1-33b-thinking](https://huggingface.co/llm-jp/llm-jp-4.1-33b-thinking) |

## Japanese models adapted from general models

| Model key | Hugging Face repository |
| --- | --- |
| `swallow-8b-v0.5` | [tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5](https://huggingface.co/tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5) |
| `qwen3-swallow-8b-rl-v0.2` | [tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2) |
| `qwen3-swallow-30b-a3b-rl-v0.2` | [tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2) |
| `qwen3-swallow-32b-rl-v0.2` | [tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2) |
| `gpt-oss-swallow-20b-rl-v0.1` | [tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1](https://huggingface.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1) |
| `abeja-qwq32b-reasoning-japanese-v1.0` | [abeja/ABEJA-QwQ32b-Reasoning-Japanese-v1.0](https://huggingface.co/abeja/ABEJA-QwQ32b-Reasoning-Japanese-v1.0) |
