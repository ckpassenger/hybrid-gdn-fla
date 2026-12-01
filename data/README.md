# Evaluation inputs

The reference package uses the following local files. The row counts and [SHA-256 digests](SHA256SUMS) identify the exact copies used for this release. Upstream projects may provide different splits or file formats. The Python corpus records a separate license for each source file.

| Expected file | Rows | Project or corpus |
| --- | ---: | --- |
| `gsm8k.parquet` | 1,319 | [GSM8K](https://github.com/openai/grade-school-math) |
| `hotpot_eval.parquet` | 128 | [HotpotQA](https://hotpotqa.github.io/) |
| `humaneval.parquet` | 164 | [HumanEval](https://github.com/openai/human-eval) |
| `longbench_v2_eval.parquet` | 48 | [LongBench v2](https://github.com/THUDM/LongBench) |
| `math500.parquet` | 500 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) |
| `mmlu_dev.parquet` | 285 | [MMLU](https://github.com/hendrycks/test) |
| `musique.parquet` | 2,417 | [MuSiQue](https://github.com/stonybrooknlp/musique) |
| `openwebtext_eval.parquet` | 600 | [OpenWebText](https://github.com/jcpeterson/openwebtext) |
| `python_code_eval.parquet` | 600 | Python corpus with per-file licenses |

Place locally obtained inputs next to `qwen_nonce_layers.csv`, or set `HYBRID_DATA_DIR` to the directory that holds all the inputs. The software tests for the kernels and model classes can run without these files.
