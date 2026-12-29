#!/usr/bin/env python3
"""
eval_model.py — Evaluate the fine-tuned RoBERTa model on the
held-out validation set and write metrics to the model dir.

Scores every labelled row in ``finetune_validation`` with the model in
``ft_model_roberta`` and reports:

* ROC AUC over the raw scores (threshold-free);
* accuracy / precision / recall / F1 and the confusion matrix at two decision
  rules: roberta_score >= 0 (P_slang >= 0.5) and the paper's counting threshold
  roberta_score >= OPERATING_THRESHOLD (0.99, i.e. P_slang >= 0.995), the value
  peak_year.py and word_rate_plotter.py use; each overall, per word, and split
  by source (synthetic vs. real);
* the same overall metrics restricted to validation contexts whose text does
  not also appear in ``finetune_annotations`` (unseen-only), as a leakage check.

Writes ``metrics.json`` next to this script.

Usage (run from anywhere):
    python FineWebAnalysis/finetuning/eval_model.py
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # FineWebAnalysis/
from roberta_filtering.roberta_filter import TransformerSlangClassifier  # noqa: E402

MODEL_DIR = HERE / "ft_model_roberta"
VAL_DIR = HERE / "finetune_validation"
TRAIN_DIR = HERE / "finetune_annotations"
OUTPUT = HERE / "metrics.json"
# The paper's counting threshold on roberta_score (= 2 * P_slang - 1); keep in
# step with THRESHOLD in peak_year.py and visualization/word_rate_plotter.py.
OPERATING_THRESHOLD = 0.99


def load_labeled(d: Path) -> list[dict]:
    rows: list[dict] = []
    for f in sorted(glob.glob(str(d / "*.csv"))):
        with open(f, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                v = (r.get("is_slang") or "").strip()
                if v in ("0", "1"):
                    rows.append({
                        "target": (r.get("target") or "").strip(),
                        "target_context": r.get("target_context") or "",
                        "is_slang": int(v),
                        "uri": r.get("uri") or "",
                    })
    return rows


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {"n": len(y_true), "n_slang": int(sum(y_true)),
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(float(p), 4), "recall": round(float(r), 4),
            "f1": round(float(f), 4)}


def _norm(text: str) -> str:
    """Whitespace-collapsed, case-folded context, for train/validation overlap."""
    return " ".join(text.split()).casefold()


def evaluate(rows: list[dict], scores: list[float], threshold: float) -> dict:
    """Overall (with confusion matrix), by-source and per-word metrics at one threshold."""
    y_true = [r["is_slang"] for r in rows]
    y_pred = [1 if sc >= threshold else 0 for sc in scores]

    overall = metrics(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    overall["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    def by_mask(mask: list[bool]) -> dict | None:
        yt = [t for t, m in zip(y_true, mask) if m]
        yp = [p for p, m in zip(y_pred, mask) if m]
        return metrics(yt, yp) if yt else None

    is_syn = ["synthetic" in r["uri"] for r in rows]
    by_source = {"synthetic": by_mask(is_syn), "real": by_mask([not s for s in is_syn])}

    buckets: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for r, p in zip(rows, y_pred):
        buckets[r["target"]][0].append(r["is_slang"])
        buckets[r["target"]][1].append(p)
    per_word = {w: metrics(yt, yp) for w, (yt, yp) in sorted(buckets.items())}
    return {"threshold": threshold, "overall": overall, "by_source": by_source,
            "per_word": per_word}


def auc(rows: list[dict], scores: list[float]) -> float | None:
    y = [r["is_slang"] for r in rows]
    return round(float(roc_auc_score(y, scores)), 4) if len(set(y)) == 2 else None


def main() -> None:
    if not MODEL_DIR.exists():
        sys.exit(f"Model dir not found: {MODEL_DIR}")
    rows = load_labeled(VAL_DIR)
    if not rows:
        sys.exit(f"No labelled validation rows in {VAL_DIR}.")

    clf = TransformerSlangClassifier(device=None)
    clf.load(MODEL_DIR)
    scores = clf.score_rows(rows, batch_size=64)

    p50 = evaluate(rows, scores, 0.0)  # score = 2P-1 >= 0  <=>  P >= 0.5
    operating = evaluate(rows, scores, OPERATING_THRESHOLD)

    # Leakage check: drop validation contexts whose text also occurs in training.
    seen = {_norm(r["target_context"]) for r in load_labeled(TRAIN_DIR)}
    keep = [i for i, r in enumerate(rows) if _norm(r["target_context"]) not in seen]
    u_rows, u_scores = [rows[i] for i in keep], [scores[i] for i in keep]
    unseen = {
        "n": len(u_rows), "n_overlapping": len(rows) - len(u_rows),
        "roc_auc": auc(u_rows, u_scores),
        "p50": evaluate(u_rows, u_scores, 0.0)["overall"],
        "operating": evaluate(u_rows, u_scores, OPERATING_THRESHOLD)["overall"],
    }

    out = {
        "model_dir": MODEL_DIR.name,
        "base_model": "roberta-base",
        "eval_set": VAL_DIR.name,
        "n_terms": len({r["target"] for r in rows}),
        "roc_auc": auc(rows, scores),
        "decision_rules": {
            "p50": "predict slang if roberta_score >= 0 (P_slang >= 0.5)",
            "operating": f"predict slang if roberta_score >= {OPERATING_THRESHOLD} "
                         f"(P_slang >= {(1 + OPERATING_THRESHOLD) / 2:g}); the paper's counting rule",
        },
        "p50": p50,
        "operating": operating,
        "unseen_only": unseen,
    }
    OUTPUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"roc_auc": out["roc_auc"], "p50": p50["overall"],
                      "operating": operating["overall"], "unseen_only": unseen}, indent=2))
    print(f"\nWrote {OUTPUT}")


if __name__ == "__main__":
    main()
