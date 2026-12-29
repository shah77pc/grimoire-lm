import torch

from grimoire.model import LM, Config


def test_variants_forward_backward():
    for mixer in ("attn", "ssm"):
        for looped in (False, True):
            m = LM(Config(ctx=16, dim=32, heads=2, layers=2, mixer=mixer, looped=looped))
            x = torch.randint(0, 256, (2, 16))
            _, loss = m(x, x)
            loss.backward()
            assert torch.isfinite(loss)


def test_looped_shares_weights():
    dense = LM(Config(dim=32, heads=2, layers=4))
    looped = LM(Config(dim=32, heads=2, layers=4, looped=True))
    count = lambda m: sum(p.numel() for p in m.blocks.parameters())
    assert count(looped) * 4 == count(dense)
