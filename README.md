# snuh_ReferralLetterGeneration

Code for experiments on generating Korean ophthalmology referral-back letters from outpatient records.

## Pipeline

**Two-stage generation**

1. **Stage 1 – extraction:** an outpatient record is converted into structured JSON. The extractor is fine-tuned with LoRA.
2. **Stage 2 – generation:** the JSON is used to generate a referral letter with a prompted language model.

**Single-stage baselines**

- `single_stage_compact`: generates a referral letter directly from the record.
- `single_stage`: extracts JSON and writes the letter in the same model response.

Stage 1 extracts diagnoses, procedures, medications, visual acuity, intraocular pressure and measurement method, the referring doctor, and the referral reason.

The repository contains code and prompts, but no patient data, trained adapters, or experiment outputs. The study records are de-identified and cannot be distributed. See [`data/README.md`](data/README.md) for the required CSV formats.

## Repository layout

| Path | Description |
|---|---|
| `train.py` | LoRA fine-tuning for Stage 1 |
| `run.py` | Stage 1, Stage 2, and single-stage inference |
| `evaluate.py` | Automatic evaluation for extraction and letter generation |
| `prompts/` | Prompts for each stage and evaluation |
| `scripts/` | Environment setup, training, and inference scripts |
| `stats/bootstrap_ci.py` | Bootstrap confidence intervals and paired comparisons |
| `judge/` | LLM-as-a-judge scoring and score summaries |

## Setup

Create the environment and install the dependencies:

```bash
./scripts/setup_env.sh
conda activate referral_pipeline
```

Set `HF_TOKEN` before using gated models such as Gemma or MedGemma:

```bash
export HF_TOKEN=hf_...
```

Training and generation use NVIDIA GPUs with CUDA. The experiments were run on up to four RTX 4090 GPUs (24 GB each).

## Models

The experiments include:

- **General-purpose:** Qwen2.5-3B/7B/14B/32B-Instruct and Gemma-2-9B/27B-it
- **Medical-domain:** MedGemma-4B-it and MedGemma-27B-text-it

Any chat model with a compatible Hugging Face chat template can be used.

## Training

Place the training file at `data/train.csv`. The default input and target columns are `referral_input` and `referral_json`.

For example, to train the Stage 1 extractor on 900 records:

```bash
./scripts/train.sh google/gemma-2-9b-it 900
```

No validation split is created; all selected records are used for training. The default settings are LoRA rank 16, alpha 32, 3 epochs, learning rate 2e-4, batch size 1, gradient accumulation 8, maximum sequence length 4096, and seed 777. See `scripts/train.sh` and `train.py --help` for options.

## Inference and evaluation

Place evaluation files named `test_<tag>.csv` in `data/`. By default, `scripts/run.sh` uses `data/test_guided.csv` and the `oph_record` input column. Unless `SKIP_EVAL=1` is set, the script runs `evaluate.py` after inference.

Set the model once, then choose a run type:

```bash
export MODEL=google/gemma-2-9b-it

# Stage 1: record -> JSON
./scripts/run.sh stage1

# Stage 1 with a trained LoRA adapter
STAGE1_LORA=results/train/stage1/google_gemma-2-9b-it/900 \
STAGE1_TAG=lora900 ./scripts/run.sh stage1

# Stage 2 using existing Stage 1 predictions
STAGE1_TAG=lora900 ./scripts/run.sh stage2-from-stage1

# Stage 2 using the reference JSON
./scripts/run.sh stage2-from-gt

# Run both stages in sequence
./scripts/run.sh both

# Single-stage baseline (direct generation; default)
./scripts/run.sh single_stage

# Single-stage baseline with JSON extraction before letter generation
SINGLE_STAGE_VER=single_stage ./scripts/run.sh single_stage
```

Use `STAGE2_VER=stage2_unguided` to select the unguided Stage 2 prompt. The default is `stage2_guided`. Set `SKIP_EVAL=1` to skip automatic scoring. Outputs are written under `results/`.

## Evaluation

`evaluate.py --stage 1` compares extracted JSON fields with `gt_json`. `evaluate.py --stage 2` compares generated letters with `gt_final` in the available test files.

The automatic metrics are ROUGE-L, BLEU, BERTScore-F1, token-F1, and token recall. Bootstrap confidence intervals are calculated from the test samples. The optional LLM judge evaluates completeness, referral relevance, factual accuracy and safety, and usability; it requires `OPENAI_API_KEY`.
