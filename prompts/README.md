# Prompts

Prompt versions are named after the text files, without the `.txt` extension. The prompts are loaded by `prompts/__init__.py`.

| File | Description | Selection |
|---|---|---|
| `stage1/stage1.txt` (+ `system.txt`) | Extracts the 10-field JSON representation from an outpatient record | `STAGE1_VER=stage1` |
| `stage2/stage2_guided.txt` (+ `system.txt`) | Generates a letter in the guided reference style | `STAGE2_VER=stage2_guided` |
| `stage2/stage2_unguided.txt` | Generates a letter in the unguided reference style | `STAGE2_VER=stage2_unguided` |
| `single_stage/single_stage_compact.txt` | Generates a letter directly from the record, without an intermediate JSON | Default: `SINGLE_STAGE_VER=single_stage_compact` |
| `single_stage/single_stage.txt` | Extracts JSON and generates the letter in one response | `SINGLE_STAGE_VER=single_stage` |
| `judge/eval_judge.txt` | LLM-judge criteria: completeness, referral relevance, factual accuracy and safety, and usability | Used by `judge/llm_judge.py` |
