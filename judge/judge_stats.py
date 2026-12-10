"""Summarize judge scores

    python judge/judge_stats.py score_a.csv                 # mean score per dimension (+ overall = mean of the four)
    python judge/judge_stats.py score_a.csv score_b.csv     # also paired bootstrap of (b - a); rows must be the same samples in the same order
Options: --boot 1000 --seed 777 --out comparison.csv. p-values are two-sided bootstrap p-values (floor 1/B), uncorrected.
"""
import argparse, json, re

import numpy as np
import pandas as pd

DIMS = ["completeness", "referral_relevance", "factual_accuracy_and_safety", "usability"]


def extract_json(text):
    """First valid {...} object in the text (code fences and surrounding text tolerated), else None."""
    if not isinstance(text, str) or not text.strip():
        return None
    s = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", text.strip()))
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            c = s[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except Exception:
                        break
        start = s.find("{", start + 1)
    return None


def score_of(obj, dim):
    v = obj.get(dim) if isinstance(obj, dict) else None
    v = v.get("score") if isinstance(v, dict) else v
    try:
        return float(v)
    except Exception:
        return np.nan


def load(path):
    d = pd.read_csv(path)
    m = np.array([[score_of(extract_json(t), k) for k in DIMS] for t in d["json_score"]])
    return np.column_stack([m, m.mean(axis=1)])           # + overall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+"); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=777); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = DIMS + ["overall"]
    runs = [load(p) for p in a.csv]
    for p, m in zip(a.csv, runs):
        print(f"{p}: n={len(m)}, rows with a parse failure={int(np.isnan(m).any(axis=1).sum())}")
        print("  " + "  ".join(f"{k}={np.nanmean(m[:, j]):.3f}" for j, k in enumerate(names)))
    if len(runs) == 2:
        A, B = runs
        if len(A) != len(B):
            raise SystemExit("The two files must contain the same samples in the same order.")
        idx = np.random.default_rng(a.seed).integers(0, len(A), size=(a.boot, len(A)))     # same indices for both -> paired
        rows = []
        for j, k in enumerate(names):
            ok = ~(np.isnan(A[:, j]) | np.isnan(B[:, j])); d = (B[ok, j] - A[ok, j])
            bs = d[np.random.default_rng(a.seed).integers(0, len(d), size=(a.boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5]); p = min(1.0, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / a.boot))
            rows.append({"dimension": k, "mean_a": A[ok, j].mean(), "mean_b": B[ok, j].mean(), "diff_b_minus_a": d.mean(), "ci_low": lo, "ci_high": hi, "p": p,
                         "b_better": int((d > 0).sum()), "tie": int((d == 0).sum()), "a_better": int((d < 0).sum())})
        t = pd.DataFrame(rows); print(t.round(3).to_string(index=False))
        if a.out:
            t.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
