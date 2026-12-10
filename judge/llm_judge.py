"""LLM-as-a-judge scoring of referral letters

    export OPENAI_API_KEY=...
    python judge/llm_judge.py --input_csv in.csv --output_csv results/judge/score_x.csv --model gpt-5.4 \\
        --record_col record --gt_col gt --letter_col prediction
    python judge/judge_stats.py results/judge/score_x.csv [results/judge/score_y.csv]
"""
import argparse, os, time

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TEMPLATE = open(os.path.join(ROOT, "prompts", "judge", "eval_judge.txt"), encoding="utf-8").read()


def build_prompt(record, gt, letter):
    f = lambda v: str(v) if pd.notna(v) else ""
    return TEMPLATE.replace("{medical_record}", f(record)).replace("{ground_truth}", f(gt)).replace("{referral_letter}", f(letter))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True); ap.add_argument("--output_csv", required=True)
    ap.add_argument("--model", default="gpt-5.4"); ap.add_argument("--reasoning_effort", default="low", help="low / medium / high, or '' to disable")
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--record_col", default="record"); ap.add_argument("--gt_col", default="gt"); ap.add_argument("--letter_col", default="prediction")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--save_every", type=int, default=20)
    ap.add_argument("--skip_existing", action="store_true", help="resume: skip rows that already have a json_score")
    a = ap.parse_args()

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("Set OPENAI_API_KEY in the environment.")
    client = OpenAI(api_key=key)
    df = pd.read_csv(a.input_csv)
    missing = [c for c in (a.record_col, a.gt_col, a.letter_col) if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns {missing}; available: {list(df.columns)}")
    if a.limit:
        df = df.head(a.limit).copy()
    df["json_score"] = df["json_score"].fillna("").astype(str) if "json_score" in df.columns else ""
    os.makedirs(os.path.dirname(a.output_csv) or ".", exist_ok=True)

    n = 0
    try:
        for idx in tqdm(df.index, desc="judge"):
            if a.skip_existing and df.at[idx, "json_score"].strip():
                continue
            kw = dict(model=a.model, input=build_prompt(df.at[idx, a.record_col], df.at[idx, a.gt_col], df.at[idx, a.letter_col]), max_output_tokens=a.max_tokens)
            if a.reasoning_effort:
                kw["reasoning"] = {"effort": a.reasoning_effort}
            try:
                text = (client.responses.create(**kw).output_text or "").strip()
            except Exception as e:  # keep going, mark the row
                print(f"[ERROR idx={idx}] {e}", flush=True); text = f"__ERROR__: {e}"
            df.at[idx, "json_score"] = text; n += 1
            if a.save_every and n % a.save_every == 0:
                df.to_csv(a.output_csv, index=False, encoding="utf-8-sig")
    finally:
        df.to_csv(a.output_csv, index=False, encoding="utf-8-sig")
        print(f"saved {a.output_csv} (scored {n}/{len(df)})")


if __name__ == "__main__":
    main()
