"""Instrumented replica of run.py's train_condition for curiosity experiments.

Reproduces the supplied training loop (same seed handling, sampler, schedule,
train_step) and adds probes. Dev split only; never touches the final split.
Run from the assignment directory: .venv/bin/python outputs/extra/probe/probe_train.py ...
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path.cwd()
sys.path.insert(0, str(HERE))

import torch
from torch import nn
from torch.nn import functional as F

import a2.model as model_module
from a2.model import ModelConfig, TinyLM
from a2.train import learning_rate, train_step
from support import configure, evaluate, load_data, sample_windows, token_stream
from a2.data_policy import deduplicate

parser = argparse.ArgumentParser()
parser.add_argument("--norm", default="pre")
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--warmup", type=int, default=32)
parser.add_argument("--steps", type=int, default=512)
parser.add_argument("--clip", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=20261009)
parser.add_argument("--no-final-norm", action="store_true")
parser.add_argument("--dedup", action="store_true")
parser.add_argument("--probe-every", type=int, default=16)
parser.add_argument("--out", required=True)
args = parser.parse_args()

base = json.loads((HERE / "configs/cpu.json").read_text())
base["model"]["norm"] = args.norm
configure(args.seed, base["threads"])
_, tokenizer, documents = load_data()
source = documents["train"]
if args.dedup:
    source, _ = deduplicate(source)
stream = token_stream(source, tokenizer)
dev = token_stream(documents["dev"], tokenizer)
model = TinyLM(ModelConfig(**base["model"]))
if args.no_final_norm:
    model.final_norm = nn.Identity()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=base["weight_decay"])
sampler = torch.Generator().manual_seed(args.seed + 1)

# --- probes -----------------------------------------------------------------
attention_log = []
original_attention = model_module.scaled_dot_product_attention


def recording_attention(q, k, v, mask):
    if recording[0]:
        scores = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).masked_fill(~mask, float("-inf"))
        weights = scores.softmax(-1)
        allowed = mask.sum(-1).clamp(min=2).float()          # (Q,)
        entropy = -(weights * weights.clamp_min(1e-30).log()).sum(-1)  # (B,H,Q)
        normalized = (entropy / allowed.log())[..., 1:]      # skip position 0 (single key)
        attention_log.append({"normalized_entropy": float(normalized.mean()),
                              "q_rms": float(q.pow(2).mean().sqrt()),
                              "score_std": float(scores.masked_fill(~mask, 0).std())})
    return original_attention(q, k, v, mask)


model_module.scaled_dot_product_attention = recording_attention
recording = [False]
collapse = []
probe_batch = dev[: 8 * 129].view(8, 129)[:, :-1]
single = dev[:4096]


def residual_norms():
    norms = []
    def hook(module, inputs, output):
        norms.append(float(output.pow(2).mean().sqrt()))
    handles = [block.register_forward_hook(hook) for block in model.blocks]
    emb = []
    handles.append(model.token.register_forward_hook(lambda m, i, o: emb.append(float(o.pow(2).mean().sqrt()))))
    finals = []
    handles.append(model.blocks[-1].register_forward_hook(lambda m, i, o: finals.append(o.detach())))
    with torch.no_grad():
        model(probe_batch)
    for h in handles:
        h.remove()
    h = F.normalize(finals[0].reshape(-1, finals[0].shape[-1]), dim=-1)
    cosine = (h @ h.T).mean().item()          # mean pairwise cosine of last-block outputs
    e = model.token.weight.detach()
    emb_anisotropy = float(e.mean(0).norm() / e.norm(dim=1).mean())
    collapse.append({"hidden_mean_cosine": cosine, "embedding_mean_to_norm": emb_anisotropy})
    return emb + norms


@torch.no_grad()
def context_one_loss():
    # Each token predicted from itself only (T=1): measures current-token use without history.
    model.eval()
    logits = model(single[:-1].unsqueeze(1))[:, 0]
    loss = F.cross_entropy(logits, single[1:]).item()
    model.train()
    return loss


def group_of(name):
    if name.startswith("token") or name.startswith("position"):
        return name.split(".")[0]
    if "attention" in name:
        return "attn." + name.split(".")[-2]
    if ".ff." in name:
        return "ff"
    return "norm"


history, probes, devs = [], [], [{"step": 0, **evaluate(model, dev)}]
for index in range(args.steps):
    rate = learning_rate(index, args.steps, args.warmup, args.lr, base["min_lr_ratio"])
    for group in optimizer.param_groups:
        group["lr"] = rate
    batch = sample_windows(stream, base["batch_size"], base["model"]["context"], sampler)
    before = {n: p.detach().clone() for n, p in model.named_parameters()} if (index + 1) % args.probe_every == 0 else None
    metrics = train_step(model, optimizer, batch, args.clip)
    history.append({"step": index + 1, "lr": rate, **metrics})
    if before is not None:
        grads, updates = {}, {}
        for n, p in model.named_parameters():
            g = group_of(n)
            if p.grad is not None:
                grads[g] = grads.get(g, 0.0) + float(p.grad.pow(2).sum())
            updates.setdefault(g, [0.0, 0.0])
            updates[g][0] += float((p.detach() - before[n]).pow(2).sum())
            updates[g][1] += float(before[n].pow(2).sum())
        recording[0] = True
        attention_log.clear()
        norms = residual_norms()
        recording[0] = False
        probes.append({"step": index + 1, "loss": metrics["loss"], "grad_norm": metrics["grad_norm"],
                       "group_grad_norm_after_clip": {k: math.sqrt(v) for k, v in grads.items()},
                       "group_update_ratio": {k: math.sqrt(a / max(b, 1e-30)) for k, (a, b) in updates.items()},
                       "attention": list(attention_log), "residual_rms": norms,
                       "context1_dev_loss": context_one_loss(), **collapse[-1]})
    if (index + 1) % 64 == 0 or index + 1 == args.steps:
        devs.append({"step": index + 1, **evaluate(model, dev)})
        print(f"{args.out} {index+1} train={metrics['loss']:.4f} dev={devs[-1]['loss']:.4f}", flush=True)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "probe.json").write_text(json.dumps({"args": vars(args), "history": history, "dev": devs, "probes": probes}))
torch.save(model.state_dict(), out / "model.pt")
