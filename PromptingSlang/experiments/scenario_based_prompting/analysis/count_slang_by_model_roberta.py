#!/usr/bin/env python3
"""Count slang-sense word usage per model, filtered by the fine-tuned RoBERTa.

Same matching and output schema as ``count_slang_by_model.py``, with one extra
step: every match is cut into a ±K-token context window (the same shape as the
FineWeb contexts the classifier was trained on) and scored by the fine-tuned
sense classifier from ``FineWebAnalysis/roberta_filtering/roberta_filter.py``.
Only matches scored as slang (roberta_score >= --threshold, i.e. P(slang) >= 0.5
at the default 0) are counted. So for every model and word, the count here is
at most the regex count from ``count_slang_by_model.py``.

Unlike roberta_filter.py, no word is left unscored for being rare: every match
is scored.

The output JSON has exactly the same keys as ``slang_counts_by_model.json``, so
it can be passed to any script that reads that file. Use ``--scored-csv`` to
also write every match with its context and score, for spot-checking.

Usage (run from anywhere):
    python experiments/scenario_based_prompting/analysis/count_slang_by_model_roberta.py
    python .../count_slang_by_model_roberta.py --threshold 0.2 --scored-csv scored.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]           # PromptingSlang
PROJECT_ROOT = REPO_ROOT.parent                            # SlangShift
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "FineWebAnalysis"))
from src.analysis_utils import load_vocab, word_pattern  # noqa: E402
from src.response_utils import read_responses  # noqa: E402

EXP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESPONSES = EXP_DIR / "responses"
WORD_FILES = [PROJECT_ROOT / "FineWebAnalysis" / "target_terms.txt"]
DEFAULT_OUTPUT = EXP_DIR / "slang_counts_by_model_roberta.json"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "FineWebAnalysis" / "finetuning" / "ft_model_roberta"
# Same default window as FineWebAnalysis/fineweb_extraction/fineweb_context.py.
DEFAULT_WINDOW = 20

_TOKEN_RE = re.compile(r"\S+")


def context_window(text: str, start: int, end: int, k: int) -> str:
    """±k whitespace tokens around the match text[start:end], sliced from the original.

    Mirrors fineweb_context.extract_contexts: the tokens touched by the match plus
    k tokens on each side, with original casing, punctuation and spacing kept.
    """
    spans = [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
    hit = [i for i, (s, e) in enumerate(spans) if s < end and e > start]
    if not hit:  # match is pure whitespace (should not happen); fall back to raw text
        return text[start:end]
    lo = max(0, hit[0] - k)
    hi = min(len(spans), hit[-1] + 1 + k)
    return text[spans[lo][0]:spans[hi - 1][1]]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Count slang-sense word usage per model, filtered by the fine-tuned RoBERTa.")
    p.add_argument("responses", nargs="?", default=str(DEFAULT_RESPONSES),
                   help=f"Response JSONL file or directory (default: {DEFAULT_RESPONSES}).")
    p.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"Output JSON path (default: {DEFAULT_OUTPUT.name}).")
    p.add_argument("--roberta-model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                   help="Fine-tuned model directory from finetune_roberta.py "
                        f"(default: {DEFAULT_MODEL_DIR.relative_to(PROJECT_ROOT)}).")
    p.add_argument("--threshold", type=float, default=0.0,
                   help="Min roberta_score (2*P(slang)-1) for a match to count (default: 0.0).")
    p.add_argument("--context-window", type=int, default=DEFAULT_WINDOW, dest="context_window",
                   help=f"Tokens of context on each side of a match (default: {DEFAULT_WINDOW}).")
    p.add_argument("--batch-size", type=int, default=32, dest="batch_size",
                   help="Inference batch size (default: 32).")
    p.add_argument("--device", default=None, help="cpu, cuda or mps (default: auto-detect).")
    p.add_argument("--scored-csv", type=Path, default=None, dest="scored_csv",
                   help="Also write every match with its context and score to this CSV.")
    args = p.parse_args()

    if not args.roberta_model_dir.exists():
        sys.exit(f"Model directory not found: {args.roberta_model_dir}")

    vocab = load_vocab(WORD_FILES)
    pats = {w: word_pattern(w) for w in vocab}

    # 1. Find every match (same matcher as count_slang_by_model.py) and cut its context.
    records = read_responses(args.responses)
    n_resp: Counter = Counter()
    matches: list[dict] = []
    for rec in records:
        text = rec.get("response") or ""
        if not text:
            continue
        model = rec.get("model", "unknown")
        n_resp[model] += 1
        uri = f"{model}/{rec.get('prompt_id', '')}/sample{rec.get('sample', '')}"
        if rec.get("variables"):
            uri += "/" + json.dumps(rec["variables"], sort_keys=True, ensure_ascii=False)
        for w, pat in pats.items():
            for m in pat.finditer(text):
                matches.append({
                    "model": model,
                    "target": w,
                    "uri": uri,
                    "target_context": context_window(text, m.start(), m.end(),
                                                     args.context_window),
                })
    print(f"{len(matches)} matches in {sum(n_resp.values())} responses "
          f"from {len(n_resp)} model(s)")

    # 2. Score every match with the fine-tuned classifier.
    from roberta_filtering.roberta_filter import TransformerSlangClassifier  # noqa: E402
    clf = TransformerSlangClassifier(device=args.device)
    clf.load(args.roberta_model_dir)
    scores = clf.score_rows(matches, args.batch_size)
    for row, s in zip(matches, scores):
        row["roberta_score"] = s

    # 3. Count only the matches scored as slang.
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in matches:
        if row["roberta_score"] >= args.threshold:
            counts[row["model"]][row["target"]] += 1

    models = {}
    for model in sorted(counts | Counter({m: 0 for m in n_resp})):
        c = counts.get(model, Counter())
        models[model] = {
            "responses": n_resp[model],
            "total_slang_hits": sum(c.values()),
            "words": dict(c.most_common()),  # word -> count, descending
        }

    out = {
        "sources": [str(f.relative_to(PROJECT_ROOT)) for f in WORD_FILES],
        "vocabulary_size": len(vocab),
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output}")

    if args.scored_csv:
        args.scored_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.scored_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "target", "uri",
                                               "target_context", "roberta_score"])
            w.writeheader()
            for row in sorted(matches, key=lambda r: (r["model"], r["target"], -r["roberta_score"])):
                w.writerow({**row, "roberta_score": f"{row['roberta_score']:.4f}"})
        print(f"Wrote {args.scored_csv}")

    total_raw = Counter(r["model"] for r in matches)
    for m, d in models.items():
        print(f"  {m.split('/')[-1]:32} {d['total_slang_hits']:>4} slang / "
              f"{total_raw[m]:>4} matched, {d['responses']} responses")


if __name__ == "__main__":
    main()
