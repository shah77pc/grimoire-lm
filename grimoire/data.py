"""Corpus loading: dedup entries, split by entry, byte-level encode."""
import hashlib
import random
import re
from pathlib import Path

import torch

VOCAB_SIZE = 256  # raw bytes; no tokenizer dependency


def load_entries(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    entries = [e.strip() for e in re.split(r"\r?\n(?:\r?\n)+", text) if e.strip()]
    seen, unique = set(), []
    for e in entries:
        h = hashlib.sha1(e.encode()).digest()
        if h not in seen:
            seen.add(h)
            unique.append(e)
    return unique


def split(entries: list[str], val_frac: float = 0.05, seed: int = 0):
    # Split by entry (not by byte offset) so no entry spans train and val.
    rng = random.Random(seed)
    idx = list(range(len(entries)))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * val_frac))
    val = [entries[i] for i in idx[:n_val]]
    train = [entries[i] for i in idx[n_val:]]
    return train, val


def encode(entries: list[str]) -> torch.Tensor:
    blob = "\n\n".join(entries).encode("utf-8")
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8).long()


def batches(data: torch.Tensor, batch: int, ctx: int, device: str):
    while True:
        ix = torch.randint(len(data) - ctx - 1, (batch,))
        x = torch.stack([data[i : i + ctx] for i in ix])
        y = torch.stack([data[i + 1 : i + ctx + 1] for i in ix])
        yield x.to(device), y.to(device)
