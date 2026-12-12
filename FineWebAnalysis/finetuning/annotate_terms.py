#!/usr/bin/env python3
"""
annotate_terms.py — Desktop UI (Tkinter) for building the RoBERTa slang-sense
fine-tuning and validation sets for every term in ``target_terms.txt``.

For each term the UI walks through four quotas (set in the CONFIGURATION block):

  1. Write N_MANUAL_SLANG sentences that use the term in its slang sense.
  2. Write N_MANUAL_NONSLANG sentences that use it in an ordinary sense.
  3. Label FineWeb contexts sampled from ``10BT_terms_merged`` as slang /
     not slang until N_SAMPLED_SLANG and N_SAMPLED_NONSLANG are reached.

Every example is appended immediately to a per-term CSV in either
``finetune_annotations/`` or ``finetune_validation/``, with the columns
``finetune_roberta.py`` and ``eval_model.py`` read. Hand-written sentences
always go to finetune_annotations/: they are cleaner and more prototypical than
real web text, so validating on them would overstate accuracy. Only sampled
FineWeb contexts are split: VALIDATION_FRACTION of each sampled quota goes to
finetune_validation/, at positions chosen by a fixed seed.

    target, is_slang, target_context, uri, source

``source`` is ``manual`` or ``fineweb``. Hand-written rows get the uri
``synthetic:manual`` so eval_model.py's synthetic-vs-real breakdown still works.

Progress is saved as you go: quit any time, and the next run picks up where
you left off (counts come from the CSVs themselves; skips and discarded
contexts are kept in ``annotation_state.json``).

Spelling variants that differ only in punctuation, spacing or apostrophe style
(``lowkey`` / ``low-key`` / ``low key``, ``i'm dead`` / ``i’m dead``) are
treated as one term: one prompt, one CSV, one set of quotas. Lines in
target_terms.txt starting with ``#`` are ignored.

FineWeb contexts are sampled once (a single pass over 10BT_terms_merged) and
cached in ``fineweb_candidates.json``; the cache is rebuilt automatically when
the term list or the context files change, or on ``--rebuild-candidates``.

Keyboard shortcuts:
  writing a sentence   ⌘/Ctrl+Return = save
  labelling contexts   s = slang, n = not slang, u = unclear (discard)
  anywhere             ⌘/Ctrl+Z = undo the last action (as many times as needed)

Usage:
    python annotate_terms.py
    python annotate_terms.py --rebuild-candidates
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import tkinter as tk
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tkinter import font as tkfont
from typing import Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

N_MANUAL_SLANG = 3        # hand-written slang-sense sentences per term
N_SAMPLED_SLANG = 10      # FineWeb contexts labelled slang per term
N_MANUAL_NONSLANG = 3     # hand-written ordinary-sense sentences per term
N_SAMPLED_NONSLANG = 10   # FineWeb contexts labelled not-slang per term

# Fraction of each SAMPLED quota written to finetune_validation/ instead of
# finetune_annotations/ (rounded per quota, e.g. 0.2 of 10 -> 2). Hand-written
# examples are never used for validation; they all go to finetune_annotations/.
VALIDATION_FRACTION = 0.2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # FineWebAnalysis/
TERMS_FILE = ROOT / "target_terms.txt"
CONTEXTS_DIR = ROOT / "10BT_terms_merged"
ANNOTATIONS_DIR = HERE / "finetune_annotations"
VALIDATION_DIR = HERE / "finetune_validation"
STATE_FILE = HERE / "annotation_state.json"
CANDIDATE_CACHE = HERE / "fineweb_candidates.json"

# FineWeb contexts kept per term for labelling. Generous, because for many terms
# one sense is rare and you may need to look at many contexts to fill its quota.
CANDIDATE_POOL = max(100, 5 * (N_SAMPLED_SLANG + N_SAMPLED_NONSLANG))
MIN_CHARS, MAX_CHARS = 40, 600  # drop fragments and over-long boilerplate
SEED = 13

# ---------------------------------------------------------------------------

COLUMNS = ["target", "is_slang", "target_context", "uri", "source"]
MANUAL, FINEWEB = "manual", "fineweb"
MANUAL_URI = "synthetic:manual"
QUOTAS: Dict[Tuple[str, int], int] = {
    (MANUAL, 1): N_MANUAL_SLANG,
    (MANUAL, 0): N_MANUAL_NONSLANG,
    (FINEWEB, 1): N_SAMPLED_SLANG,
    (FINEWEB, 0): N_SAMPLED_NONSLANG,
}
SENSE = {1: "slang", 0: "not slang"}


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

def _norm_apos(s: str) -> str:
    """Curly apostrophes -> straight. One char for one, so offsets are kept."""
    return s.replace("’", "'").replace("‘", "'")


def group_key(term: str) -> str:
    """Terms differing only in punctuation/spacing/case share a key."""
    key = "".join(c for c in term.casefold() if c.isalnum())
    return key or term.casefold()


def _term_regex(term: str) -> re.Pattern:
    """Match *term* as a standalone word/phrase (any non-alphanumeric boundary)."""
    body = r"[^\w]+".join(re.escape(w) for w in _norm_apos(term).split())
    return re.compile(r"(?<![^\W_])" + body + r"(?![^\W_])", re.IGNORECASE)


@dataclass
class TermGroup:
    key: str
    variants: List[str]   # spellings from target_terms.txt, in file order
    slug: str             # filename stem for this term's CSVs

    def __post_init__(self) -> None:
        by_len = sorted(self.variants, key=len, reverse=True)
        self._regexes = [(v, _term_regex(v)) for v in by_len]

    @property
    def name(self) -> str:
        return self.variants[0]

    def find(self, text: str) -> List[Tuple[int, int]]:
        """Character spans of every variant occurrence in *text*."""
        t = _norm_apos(text)
        spans = sorted({m.span() for _, rx in self._regexes for m in rx.finditer(t)})
        return spans

    def variant_in(self, text: str) -> Optional[str]:
        """The (longest) spelling of this term that *text* contains, if any."""
        t = _norm_apos(text)
        for v, rx in self._regexes:
            if rx.search(t):
                return v
        return None


def load_groups(path: Path) -> List[TermGroup]:
    variants: Dict[str, List[str]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            term = raw.lower()
            vs = variants.setdefault(group_key(term), [])
            if term not in vs:
                vs.append(term)
    groups, used = [], set()
    for key, vs in variants.items():
        base = re.sub(r"[^a-z0-9]+", "_", _norm_apos(vs[0]).replace("'", "")).strip("_")
        base = base or "term_" + hashlib.sha1(key.encode()).hexdigest()[:8]
        slug, n = base, 2
        while slug in used:
            slug, n = f"{base}_{n}", n + 1
        used.add(slug)
        groups.append(TermGroup(key, vs, slug))
    return groups


# ---------------------------------------------------------------------------
# FineWeb candidate contexts
# ---------------------------------------------------------------------------

def _clean(ctx: str) -> str:
    return " ".join(ctx.split())


def context_id(uri: str, context: str) -> str:
    return hashlib.sha1(f"{uri}\n{_clean(context)}".encode("utf-8")).hexdigest()[:16]


def _files_signature(files: List[Path]) -> List[list]:
    return [[f.name, f.stat().st_size, int(f.stat().st_mtime)] for f in files]


def build_candidates(groups: List[TermGroup], contexts_dir: Path,
                     progress: Callable[[str], None] = print) -> Dict[str, List[list]]:
    """One pass over the context CSVs: a uniform random sample per term.

    Returns ``{group key: [[target, uri, context], ...]}`` with up to
    CANDIDATE_POOL de-duplicated, shuffled contexts per term.
    """
    csv.field_size_limit(sys.maxsize)
    keys = {g.key for g in groups}
    files = sorted(contexts_dir.glob("*.csv"))
    rng = random.Random(SEED)
    cap = CANDIDATE_POOL * 2  # head-room for de-duplication
    reservoir: Dict[str, List[list]] = defaultdict(list)
    seen: Dict[str, int] = defaultdict(int)
    for i, path in enumerate(files, 1):
        progress(f"  sampling contexts [{i}/{len(files)}] {path.name}")
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                target = (row.get("target") or "").strip().lower()
                key = group_key(target)
                if key not in keys:
                    continue
                ctx = _clean(row.get("target_context") or "")
                if not (MIN_CHARS <= len(ctx) <= MAX_CHARS):
                    continue
                seen[key] += 1
                item = [target, row.get("uri") or "", ctx]
                bucket = reservoir[key]
                if len(bucket) < cap:
                    bucket.append(item)
                else:
                    j = rng.randrange(seen[key])
                    if j < cap:
                        bucket[j] = item
    out: Dict[str, List[list]] = {}
    for key, items in reservoir.items():
        uniq, texts = [], set()
        for it in items:
            if it[2].casefold() not in texts:
                texts.add(it[2].casefold())
                uniq.append(it)
        rng.shuffle(uniq)
        out[key] = uniq[:CANDIDATE_POOL]
    return out


def load_candidates(groups: List[TermGroup], rebuild: bool = False) -> Dict[str, List[list]]:
    """Cached build_candidates(); rebuilt when terms, files or settings change."""
    if not CONTEXTS_DIR.is_dir():
        print(f"Warning: {CONTEXTS_DIR} not found; only hand-written examples "
              "will be collected.", file=sys.stderr)
        return {}
    files = sorted(CONTEXTS_DIR.glob("*.csv"))
    meta = {"contexts_dir": str(CONTEXTS_DIR), "pool": CANDIDATE_POOL, "seed": SEED,
            "min_chars": MIN_CHARS, "max_chars": MAX_CHARS,
            "files": _files_signature(files)}
    keys = {g.key for g in groups}
    if not rebuild and CANDIDATE_CACHE.exists():
        try:
            cache = json.loads(CANDIDATE_CACHE.read_text(encoding="utf-8"))
            if cache.get("meta") == meta and keys <= set(cache.get("keys", [])):
                return cache["candidates"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    print(f"Sampling FineWeb contexts from {CONTEXTS_DIR} (one-off; cached after) ...")
    cands = build_candidates(groups, CONTEXTS_DIR)
    _atomic_write(CANDIDATE_CACHE, json.dumps(
        {"meta": meta, "keys": sorted(keys), "candidates": cands}, ensure_ascii=False))
    print(f"  {sum(map(len, cands.values()))} contexts for {len(cands)} of "
          f"{len(groups)} terms → {CANDIDATE_CACHE.name}")
    return cands


# ---------------------------------------------------------------------------
# Storage: per-term CSVs + small state file
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _validation_positions(key: str, source: str, label: int) -> set:
    """Which 0-based example positions of a quota go to validation (seeded).

    Only sampled FineWeb contexts are validated; hand-written ones never are.
    """
    if source != FINEWEB:
        return set()
    quota = QUOTAS[(source, label)]
    n_val = min(quota, round(VALIDATION_FRACTION * quota))
    rng = random.Random(f"{SEED}|{key}|{source}|{label}")
    return set(rng.sample(range(quota), n_val))


class Store:
    """Counts, writes and undoes examples; the CSVs are the source of truth."""

    def __init__(self, groups: List[TermGroup]) -> None:
        self.groups = groups
        self.by_key = {g.key: g for g in groups}
        self.counts: Dict[Tuple[str, str, int], int] = defaultdict(int)
        self.seen: set = set()          # FineWeb context ids already used/discarded
        self.undo_stack: List[tuple] = []
        state = {}
        if STATE_FILE.exists():
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        self.skipped: set = set(state.get("skipped", []))      # "key|source|label"
        self.discarded: set = set(state.get("discarded", []))  # context ids
        self.seen |= self.discarded
        ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
        VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _load_existing(self) -> None:
        for d in (ANNOTATIONS_DIR, VALIDATION_DIR):
            for path in d.glob("*.csv"):
                with path.open(newline="", encoding="utf-8-sig") as fh:
                    for row in csv.DictReader(fh):
                        label = (row.get("is_slang") or "").strip()
                        if label not in ("0", "1"):
                            continue
                        key = group_key((row.get("target") or "").strip())
                        uri = row.get("uri") or ""
                        source = (row.get("source") or "").strip() or (
                            MANUAL if uri == MANUAL_URI else FINEWEB)
                        self.counts[(key, source, int(label))] += 1
                        if source == FINEWEB:
                            self.seen.add(context_id(uri, row.get("target_context") or ""))

    def _save_state(self) -> None:
        _atomic_write(STATE_FILE, json.dumps(
            {"skipped": sorted(self.skipped), "discarded": sorted(self.discarded)}, indent=1))

    # -- queries -----------------------------------------------------------
    def count(self, g: TermGroup, source: str, label: int) -> int:
        return self.counts[(g.key, source, label)]

    def is_skipped(self, g: TermGroup, source: str, label: int) -> bool:
        return f"{g.key}|{source}|{label}" in self.skipped

    def remaining(self, g: TermGroup, source: str, label: int) -> int:
        if self.is_skipped(g, source, label):
            return 0
        return max(0, QUOTAS[(source, label)] - self.count(g, source, label))

    # -- actions (each pushes one undo entry) ------------------------------
    def add(self, g: TermGroup, target: str, label: int, source: str,
            context: str, uri: str) -> str:
        """Append one example; returns 'validation' or 'annotations'."""
        pos = self.count(g, source, label)
        to_val = pos in _validation_positions(g.key, source, label)
        path = (VALIDATION_DIR if to_val else ANNOTATIONS_DIR) / f"{g.slug}.csv"
        row = [target, str(label), context, uri, source]
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(COLUMNS)
            w.writerow(row)
        self.counts[(g.key, source, label)] += 1
        cid = context_id(uri, context) if source == FINEWEB else None
        if cid:
            self.seen.add(cid)
        self.undo_stack.append(("row", g.key, path, row, (g.key, source, label), cid))
        return "validation" if to_val else "annotations"

    def discard(self, g: TermGroup, cid: str) -> None:
        self.discarded.add(cid)
        self.seen.add(cid)
        self._save_state()
        self.undo_stack.append(("discard", g.key, cid))

    def skip(self, g: TermGroup, source: str, labels: List[int]) -> None:
        tokens = [f"{g.key}|{source}|{lb}" for lb in labels]
        self.skipped.update(tokens)
        self._save_state()
        self.undo_stack.append(("skip", g.key, tokens))

    def undo(self) -> Optional[str]:
        """Revert the last action; returns the key of the term it touched."""
        if not self.undo_stack:
            return None
        entry = self.undo_stack.pop()
        kind, key = entry[0], entry[1]
        if kind == "row":
            _, _, path, row, ckey, cid = entry
            with path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            for i in range(len(rows) - 1, 0, -1):
                if rows[i] == row:
                    del rows[i]
                    break
            if len(rows) <= 1:
                path.unlink()
            else:
                with path.open("w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerows(rows)
            self.counts[ckey] -= 1
            if cid:
                self.seen.discard(cid)
        elif kind == "discard":
            self.discarded.discard(entry[2])
            self.seen.discard(entry[2])
            self._save_state()
        elif kind == "skip":
            self.skipped.difference_update(entry[2])
            self._save_state()
        return key


# ---------------------------------------------------------------------------
# Task logic
# ---------------------------------------------------------------------------

@dataclass
class Task:
    kind: str                      # "manual" or "sample"
    label: Optional[int] = None    # manual: which sense to write
    candidate: Optional[list] = None  # sample: [target, uri, context]


def next_task(store: Store, g: TermGroup, cands: Dict[str, List[list]]) -> Optional[Task]:
    for label in (1, 0):
        if store.remaining(g, MANUAL, label):
            return Task("manual", label=label)
    if store.remaining(g, FINEWEB, 1) or store.remaining(g, FINEWEB, 0):
        for c in cands.get(g.key, []):
            if context_id(c[1], c[2]) not in store.seen:
                return Task("sample", candidate=c)
    return None


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def _tk_index(text: str, i: int) -> str:
    """Tk counts characters outside the BMP (emoji) as two; adjust offsets."""
    return f"1.0+{len(text[:i].encode('utf-16-le')) // 2}c"


class App:
    def __init__(self, root: tk.Tk, store: Store, groups: List[TermGroup],
                 cands: Dict[str, List[list]]) -> None:
        self.root, self.store, self.groups, self.cands = root, store, groups, cands
        self.idx = 0
        self.deferred: set = set()   # terms skipped "for now" this session
        self.task: Optional[Task] = None

        root.title("Slang-sense annotation")
        root.geometry("900x620")
        base = tkfont.nametofont("TkDefaultFont").actual()["family"]
        self.f_title = tkfont.Font(family=base, size=22, weight="bold")
        self.f_body = tkfont.Font(family=base, size=16)
        self.f_small = tkfont.Font(family=base, size=12)

        pad = {"padx": 16}
        self.lbl_term = tk.Label(root, font=self.f_title, anchor="w")
        self.lbl_term.pack(fill="x", pady=(14, 0), **pad)
        self.lbl_progress = tk.Label(root, font=self.f_small, anchor="w", fg="#555")
        self.lbl_progress.pack(fill="x", **pad)
        self.lbl_prompt = tk.Label(root, font=self.f_body, anchor="w", justify="left",
                                   wraplength=860)
        self.lbl_prompt.pack(fill="x", pady=(14, 6), **pad)
        self.text = tk.Text(root, font=self.f_body, wrap="word", height=9,
                            padx=10, pady=10, relief="solid", borderwidth=1)
        self.text.pack(fill="both", expand=True, **pad)
        self.text.tag_configure("hl", background="#ffe066", font=(base, 16, "bold"))
        self.lbl_uri = tk.Label(root, font=self.f_small, anchor="w", fg="#777")
        self.lbl_uri.pack(fill="x", **pad)
        self.buttons = tk.Frame(root)
        self.buttons.pack(fill="x", pady=10, **pad)
        self.lbl_status = tk.Label(root, font=self.f_small, anchor="w", fg="#1a6")
        self.lbl_status.pack(fill="x", pady=(0, 12), **pad)

        for seq in ("<Command-z>", "<Control-z>"):
            root.bind_all(seq, self.on_undo_key)
        for seq in ("<Command-Return>", "<Control-Return>"):
            self.text.bind(seq, lambda e: (self.on_save_manual(), "break")[1])
        root.bind("<Key>", self.on_key)
        self.advance()

    # -- navigation --------------------------------------------------------
    def advance(self, start: Optional[int] = None) -> None:
        """Show the next open task, starting at the current (or given) term."""
        if start is not None:
            self.idx = start
        n = len(self.groups)
        for step in range(n):
            i = (self.idx + step) % n
            g = self.groups[i]
            if g.key in self.deferred:
                continue
            task = next_task(self.store, g, self.cands)
            if task:
                self.idx, self.task = i, task
                self.render()
                return
        self.task = None
        self.render_done()

    def group(self) -> TermGroup:
        return self.groups[self.idx]

    # -- rendering ---------------------------------------------------------
    def _progress_text(self, g: TermGroup) -> str:
        parts = []
        for (source, label), quota in QUOTAS.items():
            name = f"{'written' if source == MANUAL else 'FineWeb'} {SENSE[label]}"
            done = self.store.count(g, source, label)
            mark = " (skipped)" if self.store.is_skipped(g, source, label) else ""
            parts.append(f"{name} {done}/{quota}{mark}")
        avail = sum(context_id(c[1], c[2]) not in self.store.seen
                    for c in self.cands.get(g.key, []))
        parts.append(f"{avail} FineWeb contexts left")
        return "   ·   ".join(parts)

    def _set_buttons(self, specs: List[Tuple[str, Callable[[], None]]]) -> None:
        for w in self.buttons.winfo_children():
            w.destroy()
        for text, cmd in specs:
            tk.Button(self.buttons, text=text, command=cmd, font=self.f_small,
                      padx=8, pady=4).pack(side="left", padx=(0, 8))

    def render(self) -> None:
        g, t = self.group(), self.task
        variants = f"   ({', '.join(g.variants)})" if len(g.variants) > 1 else ""
        self.lbl_term.config(text=f"“{g.name}”{variants}")
        self.lbl_progress.config(
            text=f"Term {self.idx + 1} of {len(self.groups)}   ·   " + self._progress_text(g))
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.lbl_uri.config(text="")
        if t.kind == "manual":
            n = self.store.count(g, MANUAL, t.label) + 1
            quota = QUOTAS[(MANUAL, t.label)]
            if t.label == 1:
                prompt = (f"Write a sentence that uses “{g.name}” as SLANG "
                          f"(example {n} of {quota}).")
            else:
                prompt = (f"Write a sentence that uses “{g.name}” in an ordinary, "
                          f"NON-slang sense (example {n} of {quota}).")
            self.lbl_prompt.config(text=prompt + "   ⌘/Ctrl+Return to save.")
            self._set_buttons([
                ("Save example", self.on_save_manual),
                (f"No more {SENSE[t.label]} examples for this term",
                 lambda: self.on_skip(MANUAL, [t.label])),
                ("Skip term for now", self.on_defer),
                ("Undo", self.on_undo),
            ])
            self.text.focus_set()
        else:
            target, uri, ctx = t.candidate
            need = [SENSE[lb] for lb in (1, 0) if self.store.remaining(g, FINEWEB, lb)]
            self.lbl_prompt.config(
                text=f"Is “{target}” used as slang in this FineWeb context?   "
                     f"(still needed: {' and '.join(need)})   Keys: s / n / u")
            self.text.insert("1.0", ctx)
            for a, b in g.find(ctx):
                self.text.tag_add("hl", _tk_index(ctx, a), _tk_index(ctx, b))
            self.text.config(state="disabled")
            self.lbl_uri.config(text=uri)
            self._set_buttons([
                ("Slang (s)", lambda: self.on_label(1)),
                ("Not slang (n)", lambda: self.on_label(0)),
                ("Unclear / discard (u)", self.on_discard),
                ("Stop sampling this term", lambda: self.on_skip(
                    FINEWEB, [lb for lb in (1, 0) if self.store.remaining(g, FINEWEB, lb)])),
                ("Skip term for now", self.on_defer),
                ("Undo", self.on_undo),
            ])
            self.root.focus_set()

    def render_done(self) -> None:
        self.lbl_term.config(text="All done 🎉" if not self.deferred else "Nothing left this session")
        self.lbl_progress.config(text="")
        msg = "Every term has met its quotas (or been marked as skipped)."
        if self.deferred:
            msg = (f"{len(self.deferred)} term(s) were skipped for now; restart the "
                   "script to return to them.")
        self.lbl_prompt.config(text=msg)
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.config(state="disabled")
        self.lbl_uri.config(text="")
        self._set_buttons([("Undo", self.on_undo), ("Quit", self.root.destroy)])

    def status(self, msg: str, error: bool = False) -> None:
        self.lbl_status.config(text=msg, fg="#c33" if error else "#1a6")

    # -- handlers ----------------------------------------------------------
    def on_key(self, event: tk.Event) -> None:
        if not self.task or self.task.kind != "sample":
            return
        ch = (event.char or "").lower()
        if ch == "s":
            self.on_label(1)
        elif ch == "n":
            self.on_label(0)
        elif ch == "u":
            self.on_discard()

    def on_save_manual(self) -> None:
        if not self.task or self.task.kind != "manual":
            return
        g, label = self.group(), self.task.label
        sentence = _clean(self.text.get("1.0", "end"))
        if not sentence:
            self.status("Type a sentence first.", error=True)
            return
        target = g.variant_in(sentence)
        if target is None:
            self.status(f"The sentence must contain “{g.name}” as a standalone word"
                        + (f" (or one of: {', '.join(g.variants[1:])})" if len(g.variants) > 1 else "")
                        + ".", error=True)
            return
        where = self.store.add(g, target, label, MANUAL, sentence, MANUAL_URI)
        self.status(f"Saved {SENSE[label]} example for “{g.name}” → {where}.")
        self.advance()

    def on_label(self, label: int) -> None:
        if not self.task or self.task.kind != "sample":
            return
        g = self.group()
        target, uri, ctx = self.task.candidate
        if self.store.remaining(g, FINEWEB, label):
            where = self.store.add(g, target, label, FINEWEB, ctx, uri)
            self.status(f"Labelled {SENSE[label]} → {where}.")
        else:
            # Quota for this sense is full: don't save, but don't show it again.
            self.store.discard(g, context_id(uri, ctx))
            self.status(f"{SENSE[label].capitalize()} quota already full for “{g.name}”; "
                        "context not saved.")
        self.advance()

    def on_discard(self) -> None:
        if not self.task or self.task.kind != "sample":
            return
        _, uri, ctx = self.task.candidate
        self.store.discard(self.group(), context_id(uri, ctx))
        self.status("Discarded as unclear.")
        self.advance()

    def on_skip(self, source: str, labels: List[int]) -> None:
        if labels:
            self.store.skip(self.group(), source, labels)
            self.status(f"Marked {', '.join(SENSE[lb] for lb in labels)} "
                        f"{'written' if source == MANUAL else 'FineWeb'} examples as done "
                        f"for “{self.group().name}” (Undo reverts).")
        self.advance()

    def on_defer(self) -> None:
        self.deferred.add(self.group().key)
        self.status(f"Skipped “{self.group().name}” for this session.")
        self.advance()

    def on_undo_key(self, event: tk.Event) -> Optional[str]:
        # While a half-typed sentence is in the box, ⌘Z must not undo a saved
        # example; use the Undo button for that.
        if (self.task and self.task.kind == "manual"
                and self.text.get("1.0", "end").strip()):
            return None
        self.on_undo()
        return "break"

    def on_undo(self) -> None:
        key = self.store.undo()
        if key is None:
            self.status("Nothing to undo.", error=True)
            return
        self.deferred.discard(key)
        idx = next(i for i, g in enumerate(self.groups) if g.key == key)
        self.status(f"Undid last action on “{self.groups[idx].name}”.")
        self.advance(start=idx)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rebuild-candidates", action="store_true",
                   help="Re-sample FineWeb contexts even if the cache looks current.")
    args = p.parse_args()

    groups = load_groups(TERMS_FILE)
    if not groups:
        sys.exit(f"No terms in {TERMS_FILE}.")
    cands = load_candidates(groups, rebuild=args.rebuild_candidates)
    missing = [g.name for g in groups if not cands.get(g.key)]
    if missing and cands:
        print(f"{len(missing)} term(s) have no FineWeb contexts in {CONTEXTS_DIR.name} "
              f"(hand-written examples only): {', '.join(missing)}")
    store = Store(groups)

    root = tk.Tk()
    App(root, store, groups, cands)
    root.mainloop()


if __name__ == "__main__":
    main()
