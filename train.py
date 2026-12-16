"""Train a small GPT and log loss vs step/time to results/<run_name>.csv."""
import argparse
import csv
import math
import os
import time

import torch

from data import get_batch, load_data
from model import GPT, GPTConfig
from muon import Muon

p = argparse.ArgumentParser()
p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
p.add_argument("--muon_lr", type=float, default=None, help="defaults to --lr")
p.add_argument("--muon_scale", default="moonshot", choices=["moonshot", "keller"])
p.add_argument("--ns_steps", type=int, default=5)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--weight_decay", type=float, default=0.1)
p.add_argument("--dataset", default="shakespeare", choices=["shakespeare", "tinystories"])
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--max_iters", type=int, default=2000)
p.add_argument("--warmup_iters", type=int, default=100)
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--block_size", type=int, default=256)
p.add_argument("--n_layer", type=int, default=6)
p.add_argument("--n_head", type=int, default=6)
p.add_argument("--n_embd", type=int, default=384)
p.add_argument("--eval_interval", type=int, default=100)
p.add_argument("--eval_iters", type=int, default=50)
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--run_name", default=None)
p.add_argument("--out_dir", default="results")
args = p.parse_args()

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

train_data, val_data, vocab_size = load_data(device, args.dataset)
cfg = GPTConfig(vocab_size=vocab_size, block_size=args.block_size,
                n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                dropout=args.dropout)
model = GPT(cfg).to(device)
print(f"device={device}  params={model.num_params() / 1e6:.2f}M  dropout={args.dropout}")


def adamw(params_2d, params_1d):
    # Standard practice: no weight decay on biases/LayerNorm (1D params).
    return torch.optim.AdamW(
        [{"params": params_2d, "weight_decay": args.weight_decay},
         {"params": params_1d, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )


def build_optimizer(model):
    if args.optimizer == "adamw":
        params_2d = [p for p in model.parameters() if p.dim() >= 2]
        params_1d = [p for p in model.parameters() if p.dim() < 2]
        return [adamw(params_2d, params_1d)]

    # Muon: hidden 2D matrices inside the transformer blocks only.
    # Embeddings, output head and 1D params (LayerNorm) stay on AdamW.
    muon_params, adamw_2d, adamw_1d = [], [], []
    for name, p in model.named_parameters():
        if p.dim() == 2 and name.startswith("blocks."):
            muon_params.append(p)
        elif p.dim() >= 2:
            adamw_2d.append(p)
        else:
            adamw_1d.append(p)
    n_muon = sum(p.numel() for p in muon_params)
    print(f"muon params={n_muon / 1e6:.2f}M  adamw params={(model.num_params() - n_muon) / 1e6:.2f}M")
    muon = Muon(muon_params, lr=args.muon_lr or args.lr, weight_decay=args.weight_decay,
                ns_steps=args.ns_steps, scale=args.muon_scale)
    return [muon, adamw(adamw_2d, adamw_1d)]


optimizers = build_optimizer(model)
for opt in optimizers:
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]


def lr_scale(it):
    # Linear warmup, then cosine decay to 10% of the base LR.
    if it < args.warmup_iters:
        return (it + 1) / args.warmup_iters
    progress = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size)
            losses[k] = model(x, y)[1].item()
        out[name] = losses.mean().item()
    model.train()
    return out


prefix = "" if args.dataset == "shakespeare" else f"{args.dataset}_"
run_name = args.run_name or f"{prefix}{args.optimizer}_lr{args.lr}_do{args.dropout}_seed{args.seed}"
os.makedirs(args.out_dir, exist_ok=True)
log_path = os.path.join(args.out_dir, f"{run_name}.csv")
ckpt_path = os.path.join(args.out_dir, f"{run_name}_best.pt")
best_val, best_step = float("inf"), -1
log_file = open(log_path, "w", newline="")
writer = csv.writer(log_file)
writer.writerow(["step", "train_loss", "val_loss", "elapsed_s"])

train_time = 0.0  # excludes eval time, so optimizers are compared fairly
for it in range(args.max_iters + 1):
    if it % args.eval_interval == 0 or it == args.max_iters:
        losses = estimate_loss()
        writer.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{train_time:.1f}"])
        log_file.flush()
        tag = ""
        if losses["val"] < best_val:
            best_val, best_step = losses["val"], it
            torch.save(model.state_dict(), ckpt_path)
            tag = "  <- best"
        print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {train_time:.1f}s{tag}")
    if it == args.max_iters:
        break

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    s = lr_scale(it)
    for opt in optimizers:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * s

    x, y = get_batch(train_data, args.batch_size, args.block_size)
    _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for opt in optimizers:
        opt.step()
        opt.zero_grad(set_to_none=True)

    if device == "cuda":
        torch.cuda.synchronize()
    train_time += time.time() - t0

log_file.close()
print(f"saved {log_path}")
print(f"best val {best_val:.4f} at step {best_step} -> {ckpt_path}")