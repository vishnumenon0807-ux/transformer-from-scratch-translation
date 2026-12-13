"""
Translate English to Hindi with a trained checkpoint.

One sentence:
    python translate.py --text "The weather is nice today."

Type sentences one at a time (empty line or Ctrl+C to quit):
    python translate.py

A whole file, one sentence per line:
    python translate.py --input my_sentences.txt --output hindi.txt

Options: --checkpoint checkpoints/best.pt  --beam 4  --alpha 0.6  --greedy
"""

import argparse
import os
import sys

import sentencepiece as spm
import torch

from text_utils import normalise
from transformer import BOS_ID, EOS_ID, Transformer, TransformerConfig, beam_search, greedy_decode

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def load_model(path, device):
    """Rebuild the model from the config stored in the checkpoint."""
    ckpt = torch.load(path, map_location=device)
    cfg = TransformerConfig(**ckpt["config"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("step")


class Translator:
    def __init__(self, checkpoint, spm_model, device=None, beam=4, alpha=0.6, greedy=False):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.step = load_model(checkpoint, self.device)
        self.sp = spm.SentencePieceProcessor(model_file=spm_model)
        self.beam, self.alpha, self.greedy = beam, alpha, greedy
        # Leave room for <s> and </s> within the positional encoding.
        self.max_src = self.model.cfg.max_len - 2

    def translate(self, sentence):
        text = normalise(sentence)
        if not text:
            return ""
        ids = self.sp.encode(text)[: self.max_src]
        src = torch.tensor([[BOS_ID] + ids + [EOS_ID]], device=self.device)
        if self.greedy:
            out = greedy_decode(self.model, src)[0]
        else:
            out = beam_search(self.model, src, beam_size=self.beam, alpha=self.alpha)
        return self.sp.decode(out)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join("checkpoints", "best.pt"))
    p.add_argument("--spm-model", default=os.path.join("data", "spm.model"))
    p.add_argument("--text", help="translate this one sentence")
    p.add_argument("--input", help="file with one English sentence per line")
    p.add_argument("--output", help="where to write translations (default: print them)")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.6, help="length penalty strength")
    p.add_argument("--greedy", action="store_true", help="greedy decoding instead of beam search")
    return p.parse_args()


def main():
    args = parse_args()
    tr = Translator(args.checkpoint, args.spm_model, beam=args.beam, alpha=args.alpha,
                    greedy=args.greedy)
    print(f"loaded {args.checkpoint} (step {tr.step}) on {tr.device}", file=sys.stderr)

    if args.text:
        print(tr.translate(args.text))
        return

    if args.input:
        with open(args.input, encoding="utf-8") as f:
            lines = [line.rstrip("\n") for line in f]
        out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
        for i, line in enumerate(lines, 1):
            out.write(tr.translate(line) + "\n")
            if args.output and i % 100 == 0:
                print(f"  {i}/{len(lines)}", file=sys.stderr)
        if args.output:
            out.close()
            print(f"wrote {len(lines)} translations to {args.output}", file=sys.stderr)
        return

    print("Type an English sentence (empty line to quit).", file=sys.stderr)
    try:
        while True:
            line = input("EN> ")
            if not line.strip():
                break
            print("HI> " + tr.translate(line))
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
