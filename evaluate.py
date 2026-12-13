"""
Step 4: score a checkpoint on the IITB test set (2,507 sentences).

    python evaluate.py
    python evaluate.py --checkpoint checkpoints/last.pt --greedy
    python evaluate.py --split valid --limit 200        # quick check

Writes the model's translations to checkpoints/<split>_hyp.txt and the
scores to checkpoints/<split>_scores.json, so you can compare checkpoints
and read through the actual output.

About the numbers: BLEU depends heavily on how the Hindi is tokenised before
scoring. sacrebleu's default (13a) is what we report here, and chrF (which
works on characters, so it suits Hindi better) alongside it. Papers on this
test set often tokenise with the Indic NLP library first, so their BLEU is
not directly comparable with ours. Compare your own checkpoints with each
other using the same script.
"""

import argparse
import json
import os
import sys
import time

import sacrebleu

from translate import Translator

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join("checkpoints", "best.pt"))
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", choices=["test", "valid"], default="test")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.6)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only the first N sentences (0 = all)")
    p.add_argument("--show", type=int, default=5, help="example translations to print")
    return p.parse_args()


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def main():
    args = parse_args()
    src = read_lines(os.path.join(args.data_dir, "clean", f"{args.split}.en"))
    ref = read_lines(os.path.join(args.data_dir, "clean", f"{args.split}.hi"))
    assert len(src) == len(ref), "source and reference files differ in length"
    if args.limit:
        src, ref = src[:args.limit], ref[:args.limit]

    tr = Translator(args.checkpoint, os.path.join(args.data_dir, "spm.model"),
                    beam=args.beam, alpha=args.alpha, greedy=args.greedy)
    method = "greedy" if args.greedy else f"beam {args.beam}, alpha {args.alpha}"
    print(f"{args.checkpoint} (step {tr.step}) on {tr.device}, {method}")
    print(f"translating {len(src)} {args.split} sentences...")

    t0 = time.time()
    hyp = []
    for i, s in enumerate(src, 1):
        hyp.append(tr.translate(s))
        if i % 250 == 0:
            rate = i / (time.time() - t0)
            print(f"  {i}/{len(src)}  ({rate:.1f} sentences/s)")
    elapsed = time.time() - t0

    bleu_metric, chrf_metric = sacrebleu.BLEU(), sacrebleu.CHRF()
    bleu = bleu_metric.corpus_score(hyp, [ref])
    chrf = chrf_metric.corpus_score(hyp, [ref])
    empty = sum(1 for h in hyp if not h.strip())

    print()
    print(f"BLEU  {bleu.score:.2f}   ({bleu})")
    print(f"chrF  {chrf.score:.2f}")
    print(f"empty outputs: {empty}   time: {elapsed:.0f}s")
    print()

    for i in range(min(args.show, len(src))):
        print(f"EN:  {src[i]}")
        print(f"REF: {ref[i]}")
        print(f"OUT: {hyp[i]}")
        print()

    out_dir = os.path.dirname(args.checkpoint) or "."
    hyp_path = os.path.join(out_dir, f"{args.split}_hyp.txt")
    with open(hyp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(hyp) + "\n")
    scores = {
        "checkpoint": args.checkpoint, "step": tr.step, "split": args.split,
        "sentences": len(src), "decoding": method,
        "bleu": round(bleu.score, 2), "bleu_signature": str(bleu_metric.get_signature()),
        "chrf": round(chrf.score, 2), "chrf_signature": str(chrf_metric.get_signature()), "empty_outputs": empty, "seconds": round(elapsed),
    }
    with open(os.path.join(out_dir, f"{args.split}_scores.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)
    print(f"saved {hyp_path} and {args.split}_scores.json")


if __name__ == "__main__":
    main()
