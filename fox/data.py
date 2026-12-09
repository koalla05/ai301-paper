"""
TinyShakespeare, character level.

- download once to data/input.txt
- vocabulary = the set of characters in the whole file (65 symbols)
- first 90% of the text is train, last 10% is validation
"""

import os
import urllib.request

import torch

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_text():
    """Return the raw TinyShakespeare text, downloading it on first use."""
    path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f"Downloading TinyShakespeare to {path} ...")
        urllib.request.urlretrieve(DATA_URL, path)
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


class CharDataset:
    """Character-level tokenizer + train/val token tensors."""

    def __init__(self, val_fraction=0.1):
        text = load_text()
        self.chars = sorted(set(text))                      # vocabulary, fixed order
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        data = torch.tensor(self.encode(text), dtype=torch.long)   # (N,)
        n_train = int(len(data) * (1 - val_fraction))
        self.train = data[:n_train]                         # (N_train,)
        self.val = data[n_train:]                           # (N_val,)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def get_batch(data, batch_size, ctx, device, generator=None):
    """
    Random training windows.
    x = data[i : i+ctx], y = data[i+1 : i+ctx+1] (next-character targets).   both (B, ctx)
    """
    starts = torch.randint(0, len(data) - ctx - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s:s + ctx] for s in starts])
    y = torch.stack([data[s + 1:s + ctx + 1] for s in starts])
    return x.to(device), y.to(device)


def eval_windows(data, ctx):
    """
    All non-overlapping windows of length ctx (deterministic, for evaluation).
    Returns x, y of shape (N_windows, ctx).
    """
    n = (len(data) - 1) // ctx
    x = data[:n * ctx].view(n, ctx)
    y = data[1:n * ctx + 1].view(n, ctx)
    return x, y
