"""
Self-tests for the transformer package.

Run from the repo root:   python -m tests.test_model
(or `pytest tests` if you have pytest installed)
"""

import torch
import torch.nn.functional as F

from transformer import BASE, BOS_ID, EOS_ID, PAD_ID, SMALL, Transformer, TransformerConfig


def test_shapes_and_params():
    for name, cfg in (("BASE", BASE), ("SMALL", SMALL)):
        print(f"{name}: {Transformer(cfg).num_params() / 1e6:.1f}M parameters")
    m = Transformer(SMALL).eval()
    out = m(torch.randint(4, 100, (2, 7)), torch.randint(4, 100, (2, 5)))
    assert out.shape == (2, 5, SMALL.vocab_size), out.shape
    print("shapes ok")


def test_weight_tying():
    m = Transformer(SMALL)
    assert m.out_proj.weight is m.embedding.token.weight
    print("weight tying ok")


def test_causal_mask():
    """Changing a later target token must not change earlier outputs."""
    torch.manual_seed(0)
    m = Transformer(SMALL).eval()
    src = torch.randint(4, 100, (1, 6))
    tgt = torch.randint(4, 100, (1, 8))
    a = m(src, tgt)
    tgt2 = tgt.clone()
    tgt2[0, 5] = (tgt2[0, 5] + 1) % 100 + 4
    b = m(src, tgt2)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-5), "future token leaked into the past"
    assert not torch.allclose(a[:, 5:], b[:, 5:]), "change had no effect at all"
    print("causal mask ok")


def test_padding_mask():
    """Adding padding to the source must not change the output."""
    torch.manual_seed(0)
    m = Transformer(SMALL).eval()
    src = torch.randint(4, 100, (1, 6))
    src_padded = torch.cat([src, torch.full((1, 4), PAD_ID)], dim=1)
    tgt = torch.randint(4, 100, (1, 5))
    assert torch.allclose(m(src, tgt), m(src_padded, tgt), atol=1e-5), "padding changed the output"
    print("padding mask ok")


def test_copy_task(steps=300):
    """
    Teach a tiny model to copy its input. If attention, masks and the
    shift-by-one are right, loss drops close to zero and greedy decoding
    reproduces the source. If something is broken, it won't.
    """
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=20, d_model=64, n_heads=4, d_ff=128, n_layers=2,
                            dropout=0.0, max_len=32)
    m = Transformer(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)

    def batch(b=32, n=8):
        body = torch.randint(4, cfg.vocab_size, (b, n))
        src = torch.cat([torch.full((b, 1), BOS_ID), body, torch.full((b, 1), EOS_ID)], 1)
        return src, src.clone()

    for _ in range(steps):
        src, tgt = batch()
        logits = m(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"copy task: final loss {loss.item():.4f}")

    m.eval()
    src, _ = batch(b=1)
    with torch.no_grad():
        memory, src_mask = m.encode(src)
        out = torch.tensor([[BOS_ID]])
        for _ in range(src.size(1) - 1):
            next_tok = m.decode(out, memory, src_mask)[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, next_tok], 1)
    print("  source: ", src[0].tolist())
    print("  decoded:", out[0].tolist())
    assert torch.equal(out, src), "model failed to learn to copy"
    print("copy task ok")


if __name__ == "__main__":
    test_shapes_and_params()
    test_weight_tying()
    test_causal_mask()
    test_padding_mask()
    test_copy_task()
    print("all tests passed")
