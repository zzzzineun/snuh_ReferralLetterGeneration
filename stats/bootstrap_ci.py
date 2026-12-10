"""Bootstrap confidence intervals and paired comparisons between runs (e.g. different LoRA training sizes).

Each run is a per-sample score table written by evaluate.py --stage 1 (eval/metric_detail.csv, rows with group == "overall")
or evaluate.py --stage 2 (<annotator>/metric_detail.csv). The *same* resampled indices are used for every run, so the
differences between runs are paired. p-values are two-sided bootstrap p-values (floor 1/B), not corrected for multiple comparisons.

Usage:
    python stats/bootstrap_ci.py --runs base=results/stage1/<model>/stage1_base/eval/metric_detail.csv \\
        100=results/stage1/<model>/stage1_lora100/eval/metric_detail.csv 900=... --out results/bootstrap.json
Pairs compared: base->first, consecutive runs, and first->last.  Options: --boot 1000 --seed 777.
"""
import argparse, json
import numpy as np, pandas as pd

METRICS = ["rougeL", "bleu", "bertscore_f1", "token_f1", "token_recall"]


def load_vec(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    if "group" in d.columns:
        d = d[d.group == "overall"]
    d = d.sort_values("sample_idx")
    return d[METRICS].mean(axis=1).to_numpy() if all(m in d.columns for m in METRICS) else d["overall"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=metric_detail.csv", help="ordered runs (e.g. base 100 300 ...)")
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = {r.split("=", 1)[0]: load_vec(r.split("=", 1)[1]) for r in a.runs}
    n = {len(v) for v in runs.values()}
    if len(n) != 1:
        raise SystemExit(f"runs must have the same number of samples, got {sorted(n)}")
    n = n.pop(); rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, n, size=(a.boot, n))          # shared resampling -> paired differences
    boots = {k: v[idx].mean(axis=1) for k, v in runs.items()}
    out = {"n": n, "boot": a.boot, "seed": a.seed, "ci": {}, "diff": {}}
    for k, v in runs.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5]); out["ci"][k] = [float(v.mean()), float(lo), float(hi)]
    names = list(runs)
    pairs = list(zip(names, names[1:])) + ([(names[0], names[-1])] if len(names) > 2 else [])
    for x, y in pairs:
        d = boots[y] - boots[x]; lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / a.boot))
        out["diff"][f"{x}->{y}"] = [float(runs[y].mean() - runs[x].mean()), float(lo), float(hi), float(p)]
    print({k: f"{m:.3f} [{l:.3f}, {h:.3f}]" for k, (m, l, h) in out["ci"].items()})
    for k, (d, l, h, p) in out["diff"].items():
        print(f"{k}: {d:+.3f} [{l:+.3f}, {h:+.3f}] p={p:.3f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
