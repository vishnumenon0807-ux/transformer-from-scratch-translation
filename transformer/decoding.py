"""Turning a trained model into translations."""

import torch
import torch.nn.functional as F

from .config import BOS_ID, EOS_ID, PAD_ID


@torch.no_grad()
def greedy_decode(model, src, max_new_tokens=None):
    """
    Pick the most likely token at every step.

    src: (batch, src_len) token ids, padded with PAD_ID
    returns: list of token id lists, one per sentence, without <s> and </s>

    The source is encoded once. The decoder is re-run over the whole prefix at
    each step, so this is O(n^2) in output length. That's fine for evaluation;
    a KV cache (the inference engine project) is what removes the repeat work.
    """
    model.eval()
    device = src.device
    b = src.size(0)
    if max_new_tokens is None:
        # A Hindi translation is rarely much longer than its English source.
        max_new_tokens = min(model.cfg.max_len - 1, int(src.size(1) * 1.5) + 10)

    memory, src_mask = model.encode(src)
    out = torch.full((b, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(b, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        logits = model.decode(out, memory, src_mask)[:, -1]
        next_tok = logits.argmax(-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
        out = torch.cat([out, next_tok[:, None]], dim=1)
        finished |= next_tok == EOS_ID
        if finished.all():
            break

    results = []
    for row in out[:, 1:].tolist():
        ids = []
        for t in row:
            if t in (EOS_ID, PAD_ID):
                break
            ids.append(t)
        results.append(ids)
    return results


def length_penalty(length, alpha):
    """
    GNMT length penalty, ((5 + length) / 6) ^ alpha (Wu et al., 2016).

    Log-probabilities only go down as a sentence gets longer, so plain beam
    search prefers short outputs. Dividing the score by this evens that out.
    The paper used alpha = 0.6 (section 6.1).
    """
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def beam_search(model, src, beam_size=4, alpha=0.6, max_new_tokens=None):
    """
    Beam search for ONE sentence.

    src: (1, src_len) token ids
    returns: the best token id list, without <s> and </s>

    Keeps the `beam_size` best partial translations at every step. When a
    beam produces </s> it moves to the finished list, and its slot is taken
    by the next best candidate. Stops once `beam_size` translations have
    finished, then picks the one with the best length-normalised score.

    The paper used beam 4, alpha 0.6, and max length = input length + 50.
    """
    model.eval()
    device = src.device
    if max_new_tokens is None:
        max_new_tokens = min(model.cfg.max_len - 1, src.size(1) + 50)

    memory, src_mask = model.encode(src)                      # (1, S, d)

    seqs = torch.full((1, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)                    # summed log-probs
    finished = []                                             # (normalised score, ids)

    for step in range(max_new_tokens):
        n = seqs.size(0)
        logits = model.decode(seqs, memory.expand(n, -1, -1), src_mask.expand(n, -1, -1, -1))
        log_probs = F.log_softmax(logits[:, -1].float(), dim=-1)   # (n, vocab)
        vocab = log_probs.size(-1)

        # Every (beam, next token) pair, ranked by total score. Taking 2*beam
        # guarantees `beam_size` survivors even if some of them end in </s>.
        cand = (scores[:, None] + log_probs).view(-1)
        top_scores, top_idx = cand.topk(min(2 * beam_size, cand.numel()))

        new_seqs, new_scores = [], []
        for s, idx in zip(top_scores.tolist(), top_idx.tolist()):
            beam, tok = divmod(idx, vocab)
            if tok == EOS_ID:
                length = seqs.size(1)  # tokens generated so far + this </s>
                finished.append((s / length_penalty(length, alpha), seqs[beam, 1:].tolist()))
            else:
                new_seqs.append(torch.cat([seqs[beam], seqs.new_tensor([tok])]))
                new_scores.append(s)
            if len(new_seqs) == beam_size:
                break

        if len(finished) >= beam_size or not new_seqs:
            break
        seqs = torch.stack(new_seqs)
        scores = torch.tensor(new_scores, device=device)

    if not finished:  # hit the length limit before any beam ended
        for s, seq in zip(scores.tolist(), seqs.tolist()):
            finished.append((s / length_penalty(len(seq), alpha), seq[1:]))

    return max(finished, key=lambda x: x[0])[1]
