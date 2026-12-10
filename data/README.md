# Data files

No study data are included in this repository. The outpatient records used in the study are de-identified and cannot be distributed. Place your own CSV files in this directory; CSV files are excluded by `.gitignore`.

## Training data

Use `train.csv` for Stage 1 fine-tuning.

| Column | Description |
|---|---|
| `referral_input` | Outpatient record text |
| `referral_json` | Reference JSON string using the schema below |

The column names can be changed with `--input_col` and `--target_col` in `train.py`.

## Evaluation data

Use one or more files named `test_<tag>.csv`. Each file can contain a different reference letter for the same samples.

| Column | Description |
|---|---|
| `index` | Sample identifier used to match predictions and references |
| `patient_id` | Patient identifier (optional) |
| `oph_record` | Outpatient record text used for inference |
| `gt_json` | Reference JSON used for Stage 1 evaluation |
| `gt_final` | Reference letter used for Stage 2 evaluation |

The default inference input column is `oph_record`. Set `INPUT_COL` when using a different column name.

## Stage 1 JSON schema

```json
{
  "DIAGNOSIS": [],
  "PROC": [],
  "MEDS": [],
  "VA": "",
  "IOP_OD": "",
  "IOP_OD_METHOD": "",
  "IOP_OS": "",
  "IOP_OS_METHOD": "",
  "REFERRING_DOCTOR": "",
  "REFERRAL_REASON": ""
}
```

`DIAGNOSIS`, `PROC`, and `MEDS` are arrays of strings. Preserve laterality markers (`R)`, `L)`, `B)`) and format dates as `YYYY-MM-DD`. IOP methods are `Tn`, `Treb`, or `Ta`. See `prompts/stage1/stage1.txt` for the extraction rules.

## LLM judge input

`judge/llm_judge.py` expects a CSV with these columns:

- `record`: medical record
- `gt`: reference letter
- `prediction`: generated letter to evaluate
