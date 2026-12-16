"""Datasets. Downloads once, caches to data/.

shakespeare: Tiny Shakespeare, character-level (vocab 65). ~1M chars, so a
             10M-param model overfits it quickly.
tinystories: TinyStories (GPT-4 subset), byte-level (vocab 256). We take the
             first 100MB of the train file, more than one 2000-step run can see
             (~33M tokens), so the model never repeats data and cannot overfit.
"""
import os
import urllib.request

import torch

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TS_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
TS_TRAIN_URL = TS_BASE + "TinyStoriesV2-GPT4-train.txt"
TS_VAL_URL = TS_BASE + "TinyStoriesV2-GPT4-valid.txt"
TS_TRAIN_BYTES = 100_000_000
TS_VAL_BYTES = 5_000_000


def _download_prefix(url, path, n_bytes):
    """Download only the first n_bytes of a (possibly huge) file."""
    if os.path.exists(path):
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n_bytes - 1}"})
    with urllib.request.urlopen(req) as resp, open(path + ".part", "wb") as f:
        remaining = n_bytes
        while remaining > 0:
            chunk = resp.read(min(1 << 20, remaining))
            if not chunk:
                break
            f.write(chunk)
            remaining -= len(chunk)
    os.replace(path + ".part", path)


def _load_shakespeare():
    path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(path):
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def _load_tinystories():
    train_path = os.path.join(DATA_DIR, "tinystories_train_100MB.txt")
    val_path = os.path.join(DATA_DIR, "tinystories_val_5MB.txt")
    print("loading TinyStories (first run downloads ~105MB)...")
    _download_prefix(TS_TRAIN_URL, train_path, TS_TRAIN_BYTES)
    _download_prefix(TS_VAL_URL, val_path, TS_VAL_BYTES)

    def read_bytes(path):
        with open(path, "rb") as f:
            return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)

    return read_bytes(train_path), read_bytes(val_path), 256


def load_data(device, dataset="shakespeare"):
    os.makedirs(DATA_DIR, exist_ok=True)
    if dataset == "shakespeare":
        train, val, vocab_size = _load_shakespeare()
    elif dataset == "tinystories":
        train, val, vocab_size = _load_tinystories()
    else:
        raise ValueError(f"unknown dataset {dataset}")
    print(f"dataset={dataset}  train={len(train) / 1e6:.1f}M tokens  val={len(val) / 1e6:.1f}M tokens")
    return train.to(device), val.to(device), vocab_size


def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), device=data.device)
    x = torch.stack([data[i : i + block_size] for i in ix]).long()
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix]).long()
    return x, y