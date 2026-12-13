"""
Step 3: train the transformer on the output of prepare_data.py.

Quick check that everything runs (small model, a few minutes):
    python train.py --config small --max-steps 2000 --eval-every 500

Real run (paper's base model):
    python train.py --config base

Pick up where you left off (after a Colab disconnect, say):
    python train.py --config base --resume

Writes to checkpoints/: last.pt, best.pt (lowest validation loss) and log.csv.
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from transformer import BASE, PAD_ID, SMALL, Transformer
from transformer.decoding import greedy_decode

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--config", choices=["small", "base"], default="base")
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="tokens per batch (source or target, whichever is longer, incl. padding)")
    p.add_argument("--accum", type=int, default=4,
                   help="batches per optimiser step; effective batch = max_tokens * accum")
    p.add_argument("--max-steps", type=int, default=100_000, help="optimiser steps")
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--lr-scale", type=float, default=1.0,
                   help="multiplies the paper's schedule; try 2 if training is slow to start")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0, help="gradient norm clip, 0 to disable")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--n-samples", type=int, default=3, help="example translations at each eval")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class PairData:
    """Token ids saved by prepare_data.py: flat uint16 arrays plus offsets."""

    def __init__(self, path):
        z = np.load(path)
        self.src_tok, self.src_off = z["src_tokens"], z["src_offsets"]
        self.tgt_tok, self.tgt_off = z["tgt_tokens"], z["tgt_offsets"]
        self.src_len = np.diff(self.src_off)
        self.tgt_len = np.diff(self.tgt_off)

    def __len__(self):
        return len(self.src_len)

    def src(self, i):
        return self.src_tok[self.src_off[i]:self.src_off[i + 1]]

    def tgt(self, i):
        return self.tgt_tok[self.tgt_off[i]:self.tgt_off[i + 1]]


def make_batches(data, max_tokens, shuffle, rng):
    """
    Group sentences of similar length so batches have little padding, and
    fill each batch up to a token budget instead of a fixed sentence count
    (the paper used ~25k source + 25k target tokens per batch, section 5.1).

    Sorting the whole set would give the same batches every epoch, so we
    shuffle, sort within large pools, then shuffle the batch order.
    """
    idx = np.arange(len(data))
    if shuffle:
        rng.shuffle(idx)
    longest = np.maximum(data.src_len, data.tgt_len)

    pool = 100_000
    batches = []
    for start in range(0, len(idx), pool):
        chunk = idx[start:start + pool]
        chunk = chunk[np.argsort(longest[chunk], kind="stable")]
        batch, batch_max = [], 0
        for i in chunk:
            new_max = max(batch_max, longest[i])
            if batch and new_max * (len(batch) + 1) > max_tokens:
                batches.append(batch)
                batch, new_max = [], longest[i]
            batch.append(i)
            batch_max = new_max
        if batch:
            batches.append(batch)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(data, batch, device):
    """Pad to the longest sentence and build the decoder input and target."""
    def pad(seqs):
        n = max(len(s) for s in seqs)
        out = np.full((len(seqs), n), PAD_ID, dtype=np.int64)
        for row, s in enumerate(seqs):
            out[row, :len(s)] = s
        return torch.from_numpy(out).to(device, non_blocking=True)

    src = pad([data.src(i) for i in batch])
    tgt = pad([data.tgt(i) for i in batch])
    # tgt is "<s> w1 w2 ... </s>". The decoder reads "<s> w1 w2 ..." and must
    # predict "w1 w2 ... </s>": shift by one.
    return src, tgt[:, :-1], tgt[:, 1:]


# ---------------------------------------------------------------------------
# Loss and learning rate
# ---------------------------------------------------------------------------

def label_smoothed_loss(logits, target, eps):
    """
    Cross-entropy with label smoothing (section 5.4, eps = 0.1).

    The true token gets probability 1 - eps and the remaining eps is spread
    evenly over the whole vocabulary. That stops the model from becoming
    overconfident: perplexity gets worse, BLEU gets better.

    Returns (summed loss, summed plain NLL, number of real tokens). The plain
    NLL is what you'd report as validation loss and turn into perplexity.
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    nll = -log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    smooth = -log_probs.mean(dim=-1)
    loss = (1.0 - eps) * nll + eps * smooth

    real = target != PAD_ID
    return loss[real].sum(), nll[real].sum(), real.sum()


def paper_lr(step, d_model, warmup, scale):
    """
    lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)     (equation 3)

    Rises linearly for `warmup` steps, then decays with 1/sqrt(step).
    Post-norm transformers usually diverge without the warmup.
    """
    step = max(step, 1)
    return scale * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, data, batches, device, amp_dtype, eps):
    model.eval()
    total_loss = total_nll = total_tok = 0.0
    for batch in batches:
        src, tgt_in, tgt_out = collate(data, batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(src, tgt_in)
        loss, nll, n = label_smoothed_loss(logits, tgt_out, eps)
        total_loss += loss.item()
        total_nll += nll.item()
        total_tok += n.item()
    model.train()
    return total_loss / total_tok, total_nll / total_tok


def show_samples(model, data, sp, device, idx):
    src = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(data.src(i).astype(np.int64)) for i in idx],
        batch_first=True, padding_value=PAD_ID).to(device)
    outputs = greedy_decode(model, src)
    for i, out in zip(idx, outputs):
        print("  EN:  ", sp.decode(data.src(i).tolist()[1:-1]))
        print("  REF: ", sp.decode(data.tgt(i).tolist()[1:-1]))
        print("  OUT: ", sp.decode(out))
        print()
    model.train()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # fp16 on older GPUs like the T4, bf16 where supported, nothing on CPU.
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = None
    print(f"device: {device}, mixed precision: {amp_dtype}")

    sp = spm.SentencePieceProcessor(model_file=os.path.join(args.data_dir, "spm.model"))
    train_data = PairData(os.path.join(args.data_dir, "train.npz"))
    valid_data = PairData(os.path.join(args.data_dir, "valid.npz"))
    valid_batches = make_batches(valid_data, args.max_tokens, shuffle=False, rng=rng)
    sample_idx = list(range(min(args.n_samples, len(valid_data))))
    print(f"train pairs: {len(train_data):,}   valid pairs: {len(valid_data):,}")

    cfg = replace(SMALL if args.config == "small" else BASE, vocab_size=sp.get_piece_size())
    model = Transformer(cfg).to(device)
    print(f"model: {args.config}, {model.num_params() / 1e6:.1f}M parameters")
    peak = paper_lr(args.warmup, cfg.d_model, args.warmup, args.lr_scale)
    print(f"peak learning rate {peak:.2e} at step {args.warmup}")
    if peak > 2e-3:
        print("  warning: peak lr above 2e-3 often stops a post-norm transformer from learning;"
              " use a longer --warmup or a smaller --lr-scale")

    # Adam with beta2 = 0.98 and eps = 1e-9 (section 5.3). The lr set here is
    # overwritten every step by paper_lr.
    opt = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    step, epoch, best_val = 0, 0, float("inf")
    last_path = os.path.join(args.out_dir, "last.pt")
    if args.resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, epoch, best_val = ckpt["step"], ckpt["epoch"], ckpt["best_val"]
        print(f"resumed from step {step}, epoch {epoch}, best val loss {best_val:.4f}")

    def save(path):
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(), "config": asdict(cfg), "args": vars(args),
            "step": step, "epoch": epoch, "best_val": best_val,
        }, path)

    log_path = os.path.join(args.out_dir, "log.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "epoch", "lr", "train_loss", "val_loss", "val_nll", "val_ppl", "tok_per_s"])

    model.train()
    run_loss = run_tok = 0.0
    t0 = time.time()

    while step < args.max_steps:
        # A fresh shuffle each epoch, seeded by epoch number so runs repeat.
        # Resuming starts the interrupted epoch again with a new order; a few
        # sentences get seen twice, which doesn't matter at this scale.
        rng = np.random.default_rng(args.seed + epoch)
        batches = make_batches(train_data, args.max_tokens, shuffle=True, rng=rng)

        for k in range(0, len(batches) - args.accum + 1, args.accum):
            group = batches[k:k + args.accum]
            n_tokens = sum(int(np.sum(train_data.tgt_len[b] - 1)) for b in group)

            for batch in group:
                src, tgt_in, tgt_out = collate(train_data, batch, device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = model(src, tgt_in)
                loss, _, n = label_smoothed_loss(logits, tgt_out, args.label_smoothing)
                # Divide by the token count of the whole accumulated group so
                # every token counts equally, whatever batch it landed in.
                scaler.scale(loss / n_tokens).backward()
                run_loss += loss.item()
                run_tok += n.item()

            step += 1
            lr = paper_lr(step, cfg.d_model, args.warmup, args.lr_scale)
            for g in opt.param_groups:
                g["lr"] = lr
            if args.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            if step % args.log_every == 0:
                elapsed = time.time() - t0
                train_loss = run_loss / run_tok
                print(f"step {step:7d} | epoch {epoch} | lr {lr:.2e} | loss {train_loss:.4f} "
                      f"| {run_tok / elapsed:,.0f} tok/s")
                if not math.isfinite(train_loss):
                    print("loss is not finite; stopping. Try --lr-scale 0.5 or --no-amp.")
                    return
                log.writerow([step, epoch, f"{lr:.3e}", f"{train_loss:.4f}", "", "", "",
                              f"{run_tok / elapsed:.0f}"])
                log_file.flush()
                run_loss = run_tok = 0.0
                t0 = time.time()

            if step % args.eval_every == 0 or step == args.max_steps:
                val_loss, val_nll = evaluate(model, valid_data, valid_batches, device,
                                             amp_dtype, args.label_smoothing)
                ppl = math.exp(min(val_nll, 20))
                marker = ""
                if val_loss < best_val:
                    best_val = val_loss
                    save(os.path.join(args.out_dir, "best.pt"))
                    marker = "  (new best, saved)"
                save(last_path)
                print(f"--- eval at step {step}: val loss {val_loss:.4f}, "
                      f"val nll {val_nll:.4f}, ppl {ppl:.2f}{marker}")
                log.writerow([step, epoch, f"{lr:.3e}", "", f"{val_loss:.4f}",
                              f"{val_nll:.4f}", f"{ppl:.2f}", ""])
                log_file.flush()
                show_samples(model, valid_data, sp, device, sample_idx)
                t0 = time.time()

            if step >= args.max_steps:
                break
        epoch += 1

    save(last_path)
    log_file.close()
    print(f"done: {step} steps, best val loss {best_val:.4f}")


if __name__ == "__main__":
    main()
