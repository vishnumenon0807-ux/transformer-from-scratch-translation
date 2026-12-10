"""
Step 2: clean the IITB English-Hindi corpus, train a SentencePiece tokenizer,
and save everything as token ids ready for training.

Run:  python prepare_data.py
      python prepare_data.py --vocab-size 16000 --max-tokens 128

Outputs (all in data/):
  clean/train.en, clean/train.hi      cleaned training text, one sentence per line
  clean/valid.*, clean/test.*         normalised but NOT filtered (see below)
  spm.model, spm.vocab                shared English+Hindi tokenizer
  train.npz, valid.npz, test.npz      token ids (see save_ids for the format)
  prepare_report.txt                  what was dropped and why, token stats

The validation and test sets are only normalised, never filtered. If you
drop hard test sentences your BLEU goes up but stops being comparable with
anyone else's number on this test set.
"""

import argparse
import os
import random
import re
import sys
from collections import Counter

import numpy as np
import sentencepiece as spm
from datasets import load_dataset

from text_utils import normalise

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# Special token ids. The model code will import these numbers, so don't change
# them once you've trained a tokenizer.
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
CODE_LIKE = re.compile(r"(https?://|www\.|%[sdif]|%\(\w+\)|\{\d*\}|<[^>]+>|_\w+_|\\n|&\w+;)")

report_lines = []


def log(line=""):
    print(line)
    report_lines.append(line)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--max-words", type=int, default=80,
                   help="drop training pairs where either side has more words")
    p.add_argument("--max-tokens", type=int, default=128,
                   help="drop training pairs where either side has more tokens (after BOS/EOS)")
    p.add_argument("--max-ratio", type=float, default=2.5,
                   help="drop pairs whose character-length ratio is above this")
    p.add_argument("--keep-code", action="store_true",
                   help="keep software strings with %%s, URLs, tags etc.")
    p.add_argument("--spm-sentences", type=int, default=2_000_000,
                   help="max sentences sampled to train the tokenizer")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def why_drop(en, hi, args):
    """Return a reason string if the pair should be dropped, else None."""
    if not en or not hi:
        return "empty"
    if en == hi:
        return "identical (untranslated)"
    if not DEVANAGARI.search(hi):
        return "hi has no Devanagari"
    if DEVANAGARI.search(en):
        return "en contains Devanagari"
    if not LATIN.search(en):
        return "en has no Latin letters"
    if not args.keep_code and (CODE_LIKE.search(en) or CODE_LIKE.search(hi)):
        return "code / format string / URL"
    if len(en.split()) > args.max_words or len(hi.split()) > args.max_words:
        return f"more than {args.max_words} words"
    short, long_ = sorted((len(en), len(hi)))
    if long_ > 20 and long_ / max(short, 1) > args.max_ratio:
        return f"length ratio > {args.max_ratio}"
    return None


def clean_train(pairs, args):
    reasons = Counter()
    seen = set()
    kept_en, kept_hi = [], []
    examples = {}
    for ex in pairs:
        en, hi = normalise(ex["en"]), normalise(ex["hi"])
        r = why_drop(en, hi, args)
        if r is None:
            if (en, hi) in seen:
                r = "duplicate pair"
            else:
                seen.add((en, hi))
        if r:
            reasons[r] += 1
            examples.setdefault(r, (en, hi))
            continue
        kept_en.append(en)
        kept_hi.append(hi)
    return kept_en, kept_hi, reasons, examples


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def train_tokenizer(en, hi, args):
    """One shared vocab for both languages, like the paper's shared BPE.
    Sharing lets us tie the encoder embedding, decoder embedding and output
    layer, and lets names and numbers copy straight across."""
    rng = random.Random(args.seed)
    tmp = os.path.join(args.data_dir, "spm_input.txt")
    lines = en + hi
    if len(lines) > args.spm_sentences:
        lines = rng.sample(lines, args.spm_sentences)
    else:
        rng.shuffle(lines)
    write_lines(tmp, lines)

    prefix = os.path.join(args.data_dir, "spm")
    spm.SentencePieceTrainer.train(
        input=tmp,
        model_prefix=prefix,
        vocab_size=args.vocab_size,
        model_type="bpe",
        character_coverage=1.0,  # keep every Devanagari character
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>",
        normalization_rule_name="identity",  # we already normalised to NFC
        split_digits=True,
        byte_fallback=True,  # unseen characters become bytes instead of <unk>
        num_threads=os.cpu_count() or 1,
        minloglevel=2,
    )
    os.remove(tmp)
    return spm.SentencePieceProcessor(model_file=prefix + ".model")


def encode(sp, lines):
    """Token ids with BOS and EOS added on both sides."""
    ids = sp.encode(lines, out_type=int)
    return [[BOS_ID] + x + [EOS_ID] for x in ids]


def save_ids(path, src, tgt):
    """Store variable-length sequences as one flat uint16 array plus offsets.
    Sequence i is tokens[offsets[i]:offsets[i+1]]. This uses far less memory
    than a list of Python lists, and loads in a second."""
    def flatten(seqs):
        lengths = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
        offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        tokens = np.fromiter((t for s in seqs for t in s), dtype=np.uint16, count=int(offsets[-1]))
        return tokens, offsets
    s_tok, s_off = flatten(src)
    t_tok, t_off = flatten(tgt)
    np.savez(path, src_tokens=s_tok, src_offsets=s_off, tgt_tokens=t_tok, tgt_offsets=t_off)


def pct_line(name, lengths):
    s = np.sort(np.asarray(lengths))
    q = lambda p: int(s[min(len(s) - 1, int(len(s) * p))])
    log(f"  {name:<10} mean {s.mean():6.1f}   median {q(0.5):4d}   95th {q(0.95):4d}   "
        f"99th {q(0.99):4d}   max {s[-1]}")


def main():
    args = parse_args()
    assert args.vocab_size < 65536, "uint16 storage needs vocab < 65536"
    clean_dir = os.path.join(args.data_dir, "clean")
    os.makedirs(clean_dir, exist_ok=True)

    log("Settings: " + ", ".join(f"{k}={v}" for k, v in vars(args).items()))
    log()

    ds = load_dataset("cfilt/iitb-english-hindi")

    # ---- 1. clean training data ----
    train_pairs = ds["train"]["translation"]
    en, hi, reasons, examples = clean_train(train_pairs, args)
    total = len(train_pairs)
    log(f"Training pairs: {total:,} -> {len(en):,} kept ({100 * len(en) / total:.1f}%)")
    log("Dropped by reason (first matching rule wins):")
    for r, c in reasons.most_common():
        log(f"  {r:<32} {c:9,d}  ({100 * c / total:5.2f}%)")
        ex_en, ex_hi = examples[r]
        log(f"      e.g. EN: {ex_en[:90]}")
        log(f"           HI: {ex_hi[:90]}")
    log()

    # ---- 2. normalise (but don't filter) valid and test ----
    splits = {"train": (en, hi)}
    for name, hf_name in (("valid", "validation"), ("test", "test")):
        rows = ds[hf_name]["translation"]
        splits[name] = ([normalise(r["en"]) for r in rows], [normalise(r["hi"]) for r in rows])
    for name, (e, h) in splits.items():
        write_lines(os.path.join(clean_dir, f"{name}.en"), e)
        write_lines(os.path.join(clean_dir, f"{name}.hi"), h)
    log(f"Wrote cleaned text to {clean_dir}/")
    log()

    # ---- 3. tokenizer ----
    log(f"Training SentencePiece BPE, vocab {args.vocab_size} (this takes a few minutes)...")
    sp = train_tokenizer(en, hi, args)
    log(f"Saved {args.data_dir}/spm.model")
    log()

    # ---- 4. encode, apply token-length filter to train only ----
    for name, (e, h) in splits.items():
        src, tgt = encode(sp, e), encode(sp, h)
        if name == "train":
            keep = [i for i in range(len(src))
                    if len(src[i]) <= args.max_tokens and len(tgt[i]) <= args.max_tokens]
            dropped = len(src) - len(keep)
            src, tgt = [src[i] for i in keep], [tgt[i] for i in keep]
            log(f"train: dropped {dropped:,} pairs longer than {args.max_tokens} tokens, "
                f"{len(src):,} left")
        else:
            over = sum(1 for a, b in zip(src, tgt) if len(a) > args.max_tokens or len(b) > args.max_tokens)
            log(f"{name}: {len(src):,} pairs, {over} longer than {args.max_tokens} tokens "
                f"(kept; the model must handle them at test time)")
        save_ids(os.path.join(args.data_dir, f"{name}.npz"), src, tgt)
        pct_line("en tokens", [len(x) for x in src])
        pct_line("hi tokens", [len(x) for x in tgt])
        log()

    # ---- 5. how well does the tokenizer fit each language? ----
    sample_idx = random.Random(args.seed).sample(range(len(en)), min(20000, len(en)))
    for lang, lines in (("en", en), ("hi", hi)):
        words = sum(len(lines[i].split()) for i in sample_idx)
        toks = sum(len(sp.encode(lines[i])) for i in sample_idx)
        log(f"{lang}: {toks / max(words, 1):.2f} tokens per word")
    unk = sum(x.count(UNK_ID) for x in sp.encode([en[i] for i in sample_idx] + [hi[i] for i in sample_idx]))
    log(f"<unk> tokens in sample: {unk}")
    log()

    log("Example tokenisations:")
    for i in sample_idx[:4]:
        for lang, line in (("EN", en[i]), ("HI", hi[i])):
            log(f"  {lang}: {line}")
            log(f"      {' '.join(sp.encode(line, out_type=str))}")
        log()

    with open(os.path.join(args.data_dir, "prepare_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"Saved report to {args.data_dir}/prepare_report.txt")


if __name__ == "__main__":
    main()
