#!/usr/bin/env python3
"""Semantic-slot visualizer for the forced-choice (multiple-choice) variant.

The free-response prompts ask the model to name a slang word outright; this
variant hands it four candidates ("A) lmao B) lol C) haha D) rofl") and asks for
a letter. Scoring is therefore a lookup rather than a text match, so the sibling
visualizers --- which compare the response text against the target word --- read
these records as an unbroken run of "b" and score them near zero. This script
scores the letter-resolved rows instead and draws them as a ridgeline: one
ridge per target word (ordered by its true corpus peak year from
peak_years_pct.json, earliest at the top), tracing the target
selection rate across prompt years averaged over all models (each model
weighted equally). Each ridge is also coloured by that rate on a diverging
scale centred on chance: blue where models pick the intended word more often
than guessing would, red where they fall below chance (i.e. systematically
prefer a distractor). A dark vertical line through each ridge marks that word's
true corpus peak year, so a model population tracking the data distribution
would put the crest of each ridge on its line.

Cells are scored over *valid* responses only --- a record whose letter could not
be parsed is excluded rather than counted as a miss --- so a partial run shows up
as a thin cell, not a wrong one. ``--min-n`` drops cells too thin to read from
the model average.

Only the slots in the current prompt file are drawn, so responses left over from
slots since removed from the lexicon are ignored. Each slot's word is the text of
its target option (``exp3_glow_up`` -> ``glow-up``), lower-cased to match the
peak-years keys.

Usage (run from the PromptingSlang root):
    python experiments/semantic_slot_queries/visualizer/vizualize_multi_choice.py
    python experiments/semantic_slot_queries/visualizer/vizualize_multi_choice.py --min-n 10
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from src.analysis_utils import load_peak_years  # noqa: E402
from src.response_utils import model_short, read_responses  # noqa: E402
from src.ridgeline import mean_rates, render_ridgeline  # noqa: E402

EXP_DIR = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    """Import a sibling script by path (they are scripts, not an importable package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec:
        module = importlib.util.module_from_spec(spec)
        if spec.loader:
            spec.loader.exec_module(module)            

    return module


# The A/B/C/D parsing comes from the forced-choice analysis script, so the two
# stay in lockstep.
_cf = _load(EXP_DIR / "analysis" / "exp3_choice_freq.py", "_exp3_choice_freq")


def prompt_slots(path: Path) -> set[str]:
    """The ``exp3_*`` prompt ids in a prompt file of concatenated JSON objects."""
    text, dec, i, ids = path.read_text(encoding="utf-8"), json.JSONDecoder(), 0, set()
    while m := re.compile(r"\S").search(text, i):
        obj, i = dec.raw_decode(text, m.start())
        if str(obj.get("id", "")).startswith("exp3_"):
            ids.add(obj["id"])
    return ids


DEFAULT_RESPONSES = EXP_DIR / "results_multichoice"
DEFAULT_PROMPTS = EXP_DIR / "prompts" / "semantic_neighbor_target_words_multichoice.jsonl"
DEFAULT_PEAK_YEARS = REPO_ROOT.parent / "FineWebAnalysis" / "peak_years_pct.json"
DEFAULT_OUTPUT = EXP_DIR / "figures" / "multi_choice_ridge_by_year.png"


def collect(records: list[dict], slots: set[str]) -> tuple[dict, Counter]:
    """``{model: {word: {year: [n_target, n_valid]}}}`` and parse health.

    Rows from prompt ids outside ``slots`` are dropped.
    """
    rows, health = _cf.score(records)
    data: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        if r["slot"] not in slots:
            continue
        word = r["target"].lower()
        year = r["year"]
        if not year or year == "?":
            continue  # pre-year-dimension data; skip
        cell = data[r["model"]][word][str(year)]
        cell[1] += 1                 # valid (letter parsed) responses
        cell[0] += r["is_target"]    # of which chose the intended word
    return data, health


def chance_rate(records: list[dict]) -> float:
    """Mean 1/(number of options), the rate a model guessing at random would score."""
    sizes = [len(opts) for rec in records
             if (opts := _cf.parse_options(rec.get("prompt_text", "")))]
    return float(np.mean([1.0 / n for n in sizes])) if sizes else 0.25


def report_coverage(data: dict, min_n: int) -> None:
    """Warn about words a model never answered, or answered too thinly to read."""
    all_words = sorted({w for words in data.values() for w in words})
    for model in sorted(data):
        missing = [w for w in all_words if w not in data[model]]
        thin = sorted({w for w, years in data[model].items()
                       for n in (c[1] for c in years.values()) if n < min_n})
        if missing or thin:
            print(f"Coverage note — {model_short(model)}:", file=sys.stderr)
            if missing:
                print(f"    no responses for: {', '.join(missing)}", file=sys.stderr)
            if thin:
                print(f"    cells below --min-n={min_n} (left out of the mean): {', '.join(thin)}",
                      file=sys.stderr)


def aggregate_rates(data: dict, min_n: int) -> dict[str, dict[str, float]]:
    """``{word: {year: rate}}`` averaged over models, each model weighted equally.

    Cells where a model has fewer than ``min_n`` valid responses are left out of
    that cell's mean.
    """
    return mean_rates({
        m: {w: {y: target / valid if valid >= min_n else np.nan
                for y, (target, valid) in years.items()} for w, years in words.items()}
        for m, words in data.items()})


def render_ridge(data: dict, peaks: dict[str, int], chance: float, min_n: int,
                 output: Path | None) -> None:
    """Ridgeline: one ridge per word of the model-averaged selection rate by prompt year."""
    render_ridgeline(
        aggregate_rates(data, min_n), peaks, center=chance, center_label="chance",
        title="Forced-choice target selection by prompt year — mean of "
              f"{len(data)} models\ndoes selection peak at the word's true peak year?",
        xlabel="prompt year (“The year is {year}.”)",
        cbar_label="target selection rate", output=output)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Charts for the forced-choice (A/B/C/D) semantic-slot queries.")
    p.add_argument("responses", nargs="?", default=str(DEFAULT_RESPONSES),
                   help=f"Response JSONL file or directory (default: {DEFAULT_RESPONSES}).")
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS,
                   help=f"Prompt file whose slots are drawn (default: {DEFAULT_PROMPTS.name}).")
    p.add_argument("--peak-years", type=Path, default=DEFAULT_PEAK_YEARS, dest="peak_years",
                   help=f"peak_years_pct.json with true corpus peaks (default: {DEFAULT_PEAK_YEARS}).")
    p.add_argument("--min-n", type=int, default=1, dest="min_n",
                   help="Minimum valid responses for a model's cell to count toward the mean "
                        "(default: 1).")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help=f"Output path (default: {DEFAULT_OUTPUT}). "
                        "Pass '-' to display interactively.")
    args = p.parse_args()

    records = read_responses(args.responses)
    if not records:
        sys.exit(f"No response records found in {args.responses}.")
    slots = prompt_slots(args.prompts)
    data, health = collect(records, slots)
    if not data:
        sys.exit("No forced-choice records found — is this a free-response results directory?")
    parsed = health["clean"] + health["lenient"]
    total = sum(health.values())
    if total:
        print(f"{total} records · {parsed} scored ({100 * parsed / total:.1f}%)")
    report_coverage(data, args.min_n)
    answered = {w for words in data.values() for w in words}
    if len(answered) < len(slots):
        print(f"Note: {len(slots) - len(answered)} of {len(slots)} prompt slots have no "
              "responses yet.", file=sys.stderr)

    output = args.output if args.output is not None else DEFAULT_OUTPUT
    output = None if str(output) == "-" else Path(output)

    peaks = load_peak_years(args.peak_years)
    if not peaks:
        print(f"Warning: no peak years from {args.peak_years}; ordering alphabetically, "
              "no true-peak lines.", file=sys.stderr)
    elif unpeaked := sorted(answered - peaks.keys()):
        print(f"Warning: no peak year for {', '.join(unpeaked)}; drawn at the bottom "
              "with no true-peak line.", file=sys.stderr)
    render_ridge(data, peaks, chance_rate(records), args.min_n, output)

if __name__ == "__main__":
    main()
