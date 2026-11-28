#!/usr/bin/env python3
"""
Classifier-independent check of the Explorations gap.

The EPITOME classifiers read only the first 64 tokens of a reply, and GPT-5's
replies are much longer than that. If models tended to put their follow-up
questions at the END of a reply, the classifier would miss them and the
Explorations gap would be partly a truncation artifact.

This script counts question marks on the FULL, untruncated text and asks:
  1. Does the real-vs-AI gap in question-asking hold on full text?
  2. How many question-asking replies have their question only AFTER the
     truncation point (i.e. invisible to the classifier)?

The sample matches the paper: replies from layperson / unverified flairs are
dropped, then threads left with no real reply are dropped. AI replies are
weighted min(1, r / n) per thread-model-strategy cell, as in the paper's models.

Usage:
    python question_mark_check.py
    python question_mark_check.py --cutoff-words 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = ["gemini", "openai", "grok"]
STRATEGIES = ["dg", "sag", "sagii"]

# 64 RoBERTa tokens, minus 2 special tokens, at roughly 1.3 tokens per English
# word is about 48 words. 45 is a deliberately conservative stand-in; rerun with
# --cutoff-words to see that the conclusion does not depend on the exact value.
DEFAULT_CUTOFF_WORDS = 45


def is_unverified(flair: str | None) -> bool:
    f = (flair or "").lower()
    return "layperson" in f or "not yet been verified" in f


def asks(text: str) -> bool:
    return "?" in text


def asks_within(text: str, n_words: int) -> bool:
    """True if a question mark appears in the first n_words words."""
    return "?" in " ".join(text.split()[:n_words])


def load(path: Path):
    """Return a list of threads: {'real': [texts], 'ai': {(model, strat): [texts]}}."""
    threads = []
    n_dropped_replies = n_dropped_threads = 0
    for line in open(path):
        r = json.loads(line)
        real = []
        for c in r["real_comments"]:
            if not c["body"].strip():
                continue
            if is_unverified(c.get("author_flair_text")):
                n_dropped_replies += 1
                continue
            real.append(c["body"])
        if not real:
            n_dropped_threads += 1
            continue
        ai = {}
        for m in MODELS:
            for s in STRATEGIES:
                ai[(m, s)] = [
                    c["body"] for c in r["synthetic"][m][s] if c["body"].strip()
                ]
        threads.append({"real": real, "ai": ai})
    return threads, n_dropped_replies, n_dropped_threads


def summarise(threads, fns):
    """
    Precompute, once, the weighted numerator for every (thread, group, measure)
    and the weighted denominator for every (thread, group). Everything else,
    including the bootstrap, then works on these small arrays.

    Returns num[measure][group] and den[group], each an array over threads.
    """
    groups = ["real"] + [(m, s) for m in MODELS for s in STRATEGIES]
    n = len(threads)
    num = {name: {g: np.zeros(n) for g in groups} for name in fns}
    den = {g: np.zeros(n) for g in groups}
    for i, t in enumerate(threads):
        for g in groups:
            texts = t["real"] if g == "real" else t["ai"][g]
            if not texts:
                continue
            w = 1.0 if g == "real" else min(1.0, len(t["real"]) / len(texts))
            den[g][i] = w * len(texts)
            for name, fn in fns.items():
                num[name][g][i] = w * sum(fn(x) for x in texts)
    return num, den


def rate(num, den, measure, group, idx=None):
    """Weighted share of replies in `group` for which the measure is true."""
    a, b = num[measure][group], den[group]
    if idx is not None:
        a, b = a[idx], b[idx]
    return a.sum() / b.sum()


def pooled_rate(num, den, measure, groups, idx=None):
    """Equal-weight mean of the group rates (the paper's pooling rule)."""
    return sum(rate(num, den, measure, g, idx) for g in groups) / len(groups)


def odds(p):
    return p / (1 - p)


def boot_or(num, den, measure, groups, n_boot=2000, seed=42):
    """AI-vs-real odds ratio with a thread-level bootstrap interval."""
    rng = np.random.default_rng(seed)
    n = len(den["real"])
    point = odds(pooled_rate(num, den, measure, groups)) / odds(rate(num, den, measure, "real"))
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        pa = pooled_rate(num, den, measure, groups, idx)
        pr = rate(num, den, measure, "real", idx)
        if 0 < pa < 1 and 0 < pr < 1:
            draws.append(odds(pa) / odds(pr))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../output/corpora/analysis_dataset_6600.jsonl")
    ap.add_argument("--cutoff-words", type=int, default=DEFAULT_CUTOFF_WORDS)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    k = args.cutoff_words

    threads, dropped_r, dropped_t = load(Path(args.data))
    n_real = sum(len(t["real"]) for t in threads)
    n_ai = sum(len(v) for t in threads for v in t["ai"].values())
    print(f"Dropped {dropped_r} unverified replies and {dropped_t} threads left without a real reply.")
    print(f"Sample: {len(threads):,} threads, {n_real:,} real replies, {n_ai:,} AI replies")
    print("(paper: 6,453 threads, 8,247 real, 126,259 AI)\n")

    groups = [(m, s) for m in MODELS for s in STRATEGIES]
    fns = {
        "full": asks,
        "early": lambda x: asks_within(x, k),
        "long": lambda x: len(x.split()) > k,
        "late_only": lambda x: asks(x) and not asks_within(x, k),
    }
    num, den = summarise(threads, fns)

    # ---- 1. question rate on full text, per group ----
    print(f"1. Share of replies containing a question mark (full text vs first {k} words)")
    print(f"{'group':16}{'full text':>11}{'first ' + str(k) + 'w':>12}{'longer than ' + str(k) + 'w':>18}{'late-only':>11}")
    print("-" * 68)
    rows = [("real", "real")] + [(f"{m}/{s}", (m, s)) for m, s in groups]
    for label, g in rows:
        print(
            f"{label:16}{100 * rate(num, den, 'full', g):>10.1f}%"
            f"{100 * rate(num, den, 'early', g):>11.1f}%"
            f"{100 * rate(num, den, 'long', g):>17.1f}%"
            f"{100 * rate(num, den, 'late_only', g):>10.2f}%"
        )
    print("\n'late-only' = replies whose only question marks come after the cutoff,")
    print("i.e. questions the truncated classifier could not have seen.\n")

    # ---- 2. odds ratios per model, full text vs truncated ----
    print("2. AI-vs-real odds ratio of asking a question [95% thread-bootstrap interval]")
    print(f"{'':10}{'full text':>26}{'first ' + str(k) + ' words only':>28}")
    print("-" * 64)
    for m in MODELS + ["all AI"]:
        gs = groups if m == "all AI" else [(m, s) for s in STRATEGIES]
        f = boot_or(num, den, "full", gs, args.n_boot)
        e = boot_or(num, den, "early", gs, args.n_boot)
        print(
            f"{m:10}{f[0]:>10.3f} [{f[1]:.3f}-{f[2]:.3f}]"
            f"{e[0]:>12.3f} [{e[1]:.3f}-{e[2]:.3f}]"
        )
    print("\nIf truncation were hiding the models' questions, the full-text odds ratio")
    print("would sit well above the truncated one. Paper's classifier-based Explorations")
    print("gap for comparison: Gemini 0.16, OpenAI 0.023, Grok 0.030, pooled 0.053.\n")

    # ---- 3. upper bound on what truncation could hide ----
    print("3. Worst case: count EVERY late-only question as a missed Exploration")
    print(f"{'model':10}{'seen by classifier':>20}{'+ late-only':>14}{'real (full)':>13}")
    print("-" * 57)
    real_full = rate(num, den, "full", "real")
    for m in MODELS:
        gs = [(m, s) for s in STRATEGIES]
        seen = pooled_rate(num, den, "early", gs)
        full = pooled_rate(num, den, "full", gs)
        print(f"{m:10}{100 * seen:>19.1f}%{100 * full:>13.1f}%{100 * real_full:>12.1f}%")

if __name__ == "__main__":
    main()
