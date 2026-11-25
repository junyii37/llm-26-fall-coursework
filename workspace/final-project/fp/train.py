"""LoRA SFT of the student on one training set; loss on response tokens only.

The loss is the mean cross-entropy over all response tokens in an optimizer batch
(BATCH examples), so each condition gets the same number of optimizer steps per
example. Micro-batches are formed inside each batch by length so padding stays small.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DATA, STUDENT, read_jsonl, write_json

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, rows):
    data = []
    for r in rows:
        p = tok(r["prompt"]).input_ids
        a = tok(r["response"]).input_ids + [tok.eos_token_id]
        data.append((p + a, [-100] * len(p) + a))
    return data


def micro_batches(batch, max_tokens):
    batch = sorted(batch, key=lambda x: len(x[0]), reverse=True)
    cur = []
    for ex in batch:
        if cur and len(cur[0][0]) * (len(cur) + 1) > max_tokens:
            yield cur
            cur = []
        cur.append(ex)
    if cur:
        yield cur


def collate(mb, pad_id, device):
    n = max(len(x[0]) for x in mb)
    ids = torch.full((len(mb), n), pad_id, dtype=torch.long)
    lab = torch.full((len(mb), n), -100, dtype=torch.long)
    att = torch.zeros((len(mb), n), dtype=torch.long)
    for i, (x, y) in enumerate(mb):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return ids.to(device), lab.to(device), att.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="name under data/sets/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32, help="examples per optimizer step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=8192, help="padded tokens per micro-batch")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    ap.add_argument("--limit", type=int, default=0, help="first N examples only (smoke test)")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "train_log.json").exists():
        print("exists, skipping:", out)
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"

    tok = AutoTokenizer.from_pretrained(STUDENT)
    rows = read_jsonl(DATA / "sets" / f"{args.set}.jsonl")
    if args.limit:
        rows = rows[: args.limit]
    data = encode(tok, rows)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16 if cuda else torch.float32,
                                                 attn_implementation="sdpa").to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(len(data) / args.batch)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    log, step, seen_resp, seen_all, t0 = [], 0, 0, 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(data)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        for b in range(0, len(order), args.batch):
            if step >= total:
                break
            batch = [data[i] for i in order[b : b + args.batch]]
            n_resp = sum(sum(t != -100 for t in y) for _, y in batch)
            loss_sum = 0.0
            for mb in micro_batches(batch, args.max_tokens):
                ids, lab, att = collate(mb, tok.pad_token_id, device)
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                tgt = lab[:, 1:]
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                                         ignore_index=-100, reduction="sum") / n_resp
                loss.backward()
                loss_sum += loss.item()
                del logits, loss
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            seen_resp += n_resp
            seen_all += sum(len(x) for x, _ in batch)
            log.append({"step": step, "epoch": epoch, "loss": loss_sum, "grad_norm": gn,
                        "lr": sched.get_last_lr()[0], "response_tokens": seen_resp, "time": time.time() - t0})
            if step % 10 == 0 or step == 1 or step == total:
                print(json.dumps(log[-1]), flush=True)

    model.save_pretrained(out / "adapter")
    write_json(out / "train_log.json", {
        "args": vars(args), "student": STUDENT, "n_examples": len(data), "steps": step,
        "trained_response_tokens": seen_resp, "trained_total_tokens": seen_all,
        "wall_seconds": time.time() - t0,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None, "log": log})
    print("saved", out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
