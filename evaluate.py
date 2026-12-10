"""Evaluate predictions written by run.py (stage 1, stage 2 or one-stage).

  --stage 1  record -> JSON:  per-field and overall scores against `gt_json` (values only, keys ignored)
  --stage 2  JSON -> letter:  overall score against `gt_final` of every reference file (one file per annotator)

Metrics: ROUGE-L, BLEU, BERTScore-F1, token-F1, token-recall (overall = their mean) + 95% bootstrap CI (1000 resamples).
predictions.csv is overwritten with extra columns (reference text, per-sample scores); tables go to <predictions dir>/eval/.

  python evaluate.py --stage 1 --predictions results/stage1/<model>/stage1/predictions.csv --gt_data data/test_guided.csv
  python evaluate.py --stage 2 --predictions results/stage2/<model>/stage2_guided/from_gt_json/predictions.csv   # all data/test_*.csv
  python evaluate.py --stage 1 --predictions <predictions.csv> --parse_check                            # count malformed JSON
"""
import argparse, glob, json, os, re
from collections import Counter

import numpy as np
import pandas as pd

METRICS = ["rougeL", "bleu", "bertscore_f1", "token_f1", "token_recall"]
FIELDS = ["DIAGNOSIS", "PROC", "MEDS", "VA", "IOP_OD", "IOP_OD_METHOD", "IOP_OS", "IOP_OS_METHOD", "REFERRING_DOCTOR", "REFERRAL_REASON"]
LIST_FIELDS = {"DIAGNOSIS", "PROC", "MEDS"}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---------------- JSON parsing ----------------
def _brace_match(text):
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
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
                return text[start:i + 1]
    return None


def parse_json(text):
    """Parse a JSON object from model output and fill missing fields with empty values."""
    empty = {f: ([] if f in LIST_FIELDS else "") for f in FIELDS}
    if not isinstance(text, str) or not text.strip():
        return empty
    cands = [text.strip()]
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        cands.append(m.group(1).strip())
    b = _brace_match(text)
    if b:
        cands += [b, re.sub(r",\s*([}\]])", r"\1", b)]
    for c in cands:
        try:
            d = json.loads(c)
            if isinstance(d, dict):
                return {**empty, **d}
        except Exception:
            pass
    return empty


def value_text(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return "; ".join(str(x).strip() for x in v if str(x).strip())
    return str(v).strip()


# ---------------- metrics ----------------
class _WS:
    def tokenize(self, t):
        return t.split()


_rouge = None


def _tok(s):
    return re.sub(r"\s+", " ", str(s).strip().lower()).split()


def score_pair(pred, gt):
    """Compute ROUGE-L, BLEU, token-F1, and token recall for one pair."""
    global _rouge
    pred, gt = (pred or "").strip(), (gt or "").strip()
    if not pred and not gt:
        return {"rougeL": 1.0, "bleu": 1.0, "token_f1": 1.0, "token_recall": 1.0}
    if not pred or not gt:
        return {"rougeL": 0.0, "bleu": 0.0, "token_f1": 0.0, "token_recall": 0.0}
    if _rouge is None:
        from rouge_score import rouge_scorer
        _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False, tokenizer=_WS())
    import sacrebleu
    pc, gc = Counter(_tok(pred)), Counter(_tok(gt))
    common = sum((pc & gc).values())
    p, r = common / max(sum(pc.values()), 1), common / max(sum(gc.values()), 1)
    return {"rougeL": _rouge.score(gt, pred)["rougeL"].fmeasure, "bleu": sacrebleu.sentence_bleu(pred, [gt]).score / 100.0,
            "token_f1": 2 * p * r / (p + r) if common else 0.0, "token_recall": r}


def bertscore(preds, gts, device="cpu"):
    """Compute BERTScore-F1; empty pairs receive 1.0 or 0.0."""
    out, todo = [None] * len(preds), []
    for i, (p, g) in enumerate(zip(preds, gts)):
        p, g = (p or "").strip(), (g or "").strip()
        if not p and not g:
            out[i] = 1.0
        elif not p or not g:
            out[i] = 0.0
        else:
            todo.append(i)
    if todo:
        from bert_score import BERTScorer
        _, _, f1 = BERTScorer(lang="other", device=device, rescale_with_baseline=False).score([preds[i].strip() for i in todo], [gts[i].strip() for i in todo])
        for i, v in zip(todo, f1.tolist()):
            out[i] = float(v)
    return out


def bootstrap_ci(values, n_boot=1000, seed=42):
    v = np.asarray(values, dtype=float)
    if not len(v):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def pack(d, keys):
    return "\n".join(f"{k}: {round(d[k], 4)}" for k in keys)


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


# ---------------- stage 1 ----------------
def eval_stage1(a, out_dir):
    ref = a.gt_data[0] if a.gt_data else (sorted(glob.glob(os.path.join(DATA_DIR, "test_*.csv"))) or [None])[0]
    if not ref:
        raise SystemExit("No reference file: put data/test_*.csv in place or pass --gt_data.")
    pred, gt = read_csv(a.predictions), read_csv(ref)
    gt_map = dict(zip(gt[a.index_col].astype(str), gt["gt_json"]))
    idx = pred["index"].tolist()
    gt_raw = [gt_map.get(str(i), "") for i in idx]
    rows, bp, bg, field_f1 = [], [], [], []
    for i, pt, gtx in zip(idx, pred["prediction"], gt_raw):
        pj, gj = parse_json(pt), parse_json(gtx)
        f1s = {}
        for f in FIELDS:
            p, g = value_text(pj[f]), value_text(gj[f])
            s = score_pair(p, g)
            rows.append({"group": "field", "field": f, "sample_idx": i, **s}); f1s[f] = s["token_f1"]; bp.append(p); bg.append(g)
        field_f1.append(f1s)
        p, g = "\n".join(value_text(pj[f]) for f in FIELDS), "\n".join(value_text(gj[f]) for f in FIELDS)
        rows.append({"group": "overall", "field": None, "sample_idx": i, **score_pair(p, g)}); bp.append(p); bg.append(g)
    for r, v in zip(rows, bertscore(bp, bg, a.bertscore_device)):
        r["bertscore_f1"] = v
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out_dir, "metric_detail.csv"), index=False, encoding="utf-8-sig")
    fm = d[d.group == "field"].groupby("field")[METRICS].mean().reindex(FIELDS).reset_index(); fm["n"] = len(idx)
    fm.to_csv(os.path.join(out_dir, "field_metrics.csv"), index=False, encoding="utf-8-sig")
    ov = d[d.group == "overall"]
    o = ov[METRICS].mean().to_frame("value").reset_index().rename(columns={"index": "metric"})
    o["ci_low"], o["ci_high"] = zip(*[bootstrap_ci(ov[m].tolist()) for m in o["metric"]])
    o.to_csv(os.path.join(out_dir, "overall_metrics.csv"), index=False, encoding="utf-8-sig")
    pred["gt"] = gt_raw; pred["field_token_f1"] = [pack(x, FIELDS) for x in field_f1]
    pred.to_csv(a.predictions, index=False, encoding="utf-8-sig")
    print(fm.to_string(index=False)); print(o.to_string(index=False))


# ---------------- stage 2 ----------------
def eval_stage2(a, out_dir):
    refs = a.gt_data or sorted(glob.glob(os.path.join(DATA_DIR, "test_*.csv")))
    if not refs:
        raise SystemExit("No reference files: put data/test_*.csv in place or pass --gt_data.")
    pred = read_csv(a.predictions); idx, preds = pred["index"].tolist(), pred["prediction"].tolist()
    summary, extra = [], {}
    for ref in refs:
        tag = os.path.splitext(os.path.basename(ref))[0].rsplit("_", 1)[-1]   # test_guided.csv -> guided
        gt = read_csv(ref); gm = dict(zip(gt[a.index_col].astype(str), gt["gt_final"]))
        gts = [gm.get(str(i), "") for i in idx]
        rows = [{"sample_idx": i, **score_pair(p, g)} for i, p, g in zip(idx, preds, gts)]
        for r, v in zip(rows, bertscore(preds, gts, a.bertscore_device)):
            r["bertscore_f1"] = v; r["overall"] = (r["rougeL"] + r["bleu"] + v + r["token_f1"] + r["token_recall"]) / 5
        d = pd.DataFrame(rows); os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
        d.to_csv(os.path.join(out_dir, tag, "metric_detail.csv"), index=False, encoding="utf-8-sig")
        row = {"annotator": tag, "gt_data": ref, "n": len(idx), "n_missing": sum(1 for g in gts if not g)}
        for m in METRICS + ["overall"]:
            row[m] = d[m].mean(); row[m + "_ci_low"], row[m + "_ci_high"] = bootstrap_ci(d[m].tolist())
        summary.append(row); extra[f"gt_{tag}"] = gts; extra[f"scores_{tag}"] = [pack(r, METRICS + ["overall"]) for r in rows]
    s = pd.DataFrame(summary); s.to_csv(os.path.join(out_dir, "eval_summary.csv"), index=False, encoding="utf-8-sig")
    for k, v in extra.items():
        pred[k] = v
    pred.to_csv(a.predictions, index=False, encoding="utf-8-sig")
    print(s[["annotator", "n", "n_missing"] + METRICS + ["overall", "overall_ci_low", "overall_ci_high"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--gt_data", nargs="+", default=None, help="reference CSV(s); default: data/test_*.csv")
    ap.add_argument("--index_col", default="index")
    ap.add_argument("--output_dir", default=None, help="default: eval/ next to predictions.csv")
    ap.add_argument("--bertscore_device", default="cpu")
    ap.add_argument("--parse_check", action="store_true", help="stage 1: only count predictions whose JSON cannot be parsed")
    a = ap.parse_args()
    if a.parse_check:
        p = read_csv(a.predictions)
        print(sum(not any(parse_json(x).values()) for x in p.prediction), "of", len(p), "unparsable")
        return
    out = a.output_dir or os.path.join(os.path.dirname(os.path.abspath(a.predictions)), "eval")
    os.makedirs(out, exist_ok=True)
    (eval_stage1 if a.stage == 1 else eval_stage2)(a, out)


if __name__ == "__main__":
    main()
