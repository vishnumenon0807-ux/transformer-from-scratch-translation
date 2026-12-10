"""
Step 1: look at the IIT Bombay English-Hindi corpus before building anything.

Run:  python explore_data.py
Writes a summary to the console and to data/explore_report.txt,
plus random samples to data/samples.txt (easier to read Hindi there
than in the Windows console).
"""

import os
import random
import re
import statistics
import sys
from collections import Counter

from datasets import load_dataset

# The Windows console often can't print Devanagari without this.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

SEED = 0
N_SAMPLES = 50
DATA_DIR = "data"

LATIN = re.compile(r"[A-Za-z]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
URL_OR_PATH = re.compile(r"(https?://|www\.|\.com|\.org|/usr/|\\|%[sd]|\{\d\}|<[^>]+>)")

report_lines = []


def log(line=""):
    print(line)
    report_lines.append(line)


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]


def length_stats(name, lengths):
    s = sorted(lengths)
    log(
        f"  {name:<12} mean {statistics.mean(s):6.1f}   median {percentile(s, 0.5):4d}   "
        f"90th {percentile(s, 0.9):4d}   95th {percentile(s, 0.95):4d}   "
        f"99th {percentile(s, 0.99):4d}   max {s[-1]}"
    )


def length_histogram(lengths, edges=(1, 3, 6, 11, 21, 41, 81, 161)):
    counts = Counter()
    for n in lengths:
        for lo, hi in zip(edges, list(edges[1:]) + [10**9]):
            if lo <= n < hi:
                counts[(lo, hi)] += 1
                break
        else:
            counts[(0, 1)] += 1
    total = len(lengths)
    for (lo, hi), c in sorted(counts.items()):
        label = f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+"
        bar = "#" * int(50 * c / total)
        log(f"  {label:>8} words  {c:9d}  ({100 * c / total:5.1f}%)  {bar}")


def main():
    random.seed(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)

    ds = load_dataset("cfilt/iitb-english-hindi")
    log("Splits:")
    for split in ds:
        log(f"  {split:<11} {len(ds[split]):,} pairs")
    log()

    train = ds["train"]["translation"]
    en = [ex["en"] or "" for ex in train]
    hi = [ex["hi"] or "" for ex in train]
    n = len(en)

    # ---- random samples, written to a file ----
    idx = random.sample(range(n), N_SAMPLES)
    with open(os.path.join(DATA_DIR, "samples.txt"), "w", encoding="utf-8") as f:
        for i in idx:
            f.write(f"[{i}]\nEN: {en[i]}\nHI: {hi[i]}\n\n")
    log(f"Wrote {N_SAMPLES} random pairs to {DATA_DIR}/samples.txt")
    log()
    log("First 5 random pairs:")
    for i in idx[:5]:
        log(f"  EN: {en[i]}")
        log(f"  HI: {hi[i]}")
        log()

    # ---- lengths ----
    en_words = [len(s.split()) for s in en]
    hi_words = [len(s.split()) for s in hi]
    en_chars = [len(s) for s in en]
    hi_chars = [len(s) for s in hi]

    log("Sentence lengths (train):")
    length_stats("en words", en_words)
    length_stats("hi words", hi_words)
    length_stats("en chars", en_chars)
    length_stats("hi chars", hi_chars)
    log()
    log("English length distribution:")
    length_histogram(en_words)
    log()

    # ---- junk and suspicious pairs ----
    empty = [i for i in range(n) if not en[i].strip() or not hi[i].strip()]
    identical = [i for i in range(n) if en[i].strip() and en[i].strip() == hi[i].strip()]
    bad_ratio = [
        i for i in range(n)
        if en_words[i] and hi_words[i]
        and max(en_words[i], hi_words[i]) / min(en_words[i], hi_words[i]) > 3
        and max(en_words[i], hi_words[i]) > 5
    ]
    hi_no_devanagari = [i for i in range(n) if hi[i].strip() and not DEVANAGARI.search(hi[i])]
    en_has_devanagari = [i for i in range(n) if DEVANAGARI.search(en[i])]
    hi_has_latin = [i for i in range(n) if LATIN.search(hi[i])]
    looks_like_code = [i for i in range(n) if URL_OR_PATH.search(en[i])]
    very_short = [i for i in range(n) if 0 < en_words[i] <= 2]

    pair_counts = Counter(zip(en, hi))
    dup_pairs = sum(c - 1 for c in pair_counts.values() if c > 1)
    en_counts = Counter(en)
    dup_en = sum(c - 1 for c in en_counts.values() if c > 1)

    def pct(k):
        return f"{k:9,d}  ({100 * k / n:5.2f}%)"

    log("Possible problems (train):")
    log(f"  empty on either side            {pct(len(empty))}")
    log(f"  identical en and hi (untranslated) {pct(len(identical))}")
    log(f"  word-count ratio > 3            {pct(len(bad_ratio))}")
    log(f"  hi side has no Devanagari       {pct(len(hi_no_devanagari))}")
    log(f"  en side has Devanagari          {pct(len(en_has_devanagari))}")
    log(f"  hi side contains Latin letters  {pct(len(hi_has_latin))}")
    log(f"  en looks like code/URL/format   {pct(len(looks_like_code))}")
    log(f"  en is 1-2 words                 {pct(len(very_short))}")
    log(f"  exact duplicate pairs           {pct(dup_pairs)}")
    log(f"  duplicate en with any hi        {pct(dup_en)}")
    log()

    def show(title, indices, k=3):
        log(f"Examples: {title}")
        for i in random.sample(indices, min(k, len(indices))):
            log(f"  EN: {en[i]}")
            log(f"  HI: {hi[i]}")
        log()

    show("word-count ratio > 3", bad_ratio)
    show("hi side has no Devanagari", hi_no_devanagari)
    show("hi side contains Latin letters", hi_has_latin)
    show("en looks like code/URL/format", looks_like_code)
    show("en is 1-2 words", very_short)

    log("Most repeated English sentences:")
    for s, c in en_counts.most_common(10):
        log(f"  {c:6d}  {s[:80]}")
    log()

    # ---- validation / test sets, for comparison ----
    for split in ("validation", "test"):
        rows = ds[split]["translation"]
        w = [len((ex["en"] or "").split()) for ex in rows]
        log(f"{split} en words:")
        length_stats("en words", w)
    log()

    with open(os.path.join(DATA_DIR, "explore_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"Saved report to {DATA_DIR}/explore_report.txt")


if __name__ == "__main__":
    main()
