"""Dev/train-only analyses on saved checkpoints: n-gram references, memorization, EOS. No final split."""
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
import torch
from torch.nn import functional as F

from a2.data_policy import deduplicate
from a2.generate import generate
from a2.model import ModelConfig, TinyLM
from support import evaluate, load_data, token_stream

torch.set_num_threads(4)
manifest, tok, docs = load_data()
train, dev_docs = docs["train"], docs["dev"]
dev = token_stream(dev_docs, tok)
full = token_stream(train, tok)
result = {}

# n-gram references (add-k smoothing, k tuned crudely on dev; reported as reference only)
V = 4096
uni = torch.bincount(full, minlength=V).double()
pairs = Counter(zip(full[:-1].tolist(), full[1:].tolist()))
smooth = ((uni + 1e-3) / (uni + 1e-3).sum()).tolist()
counts = uni.tolist()
def bigram_ce(k):
    total = 0.0
    d = dev.tolist()
    for a, b in zip(d[:-1], d[1:]):
        total -= math.log((pairs.get((a, b), 0) + k * smooth[b] * V) / (counts[a] + k * V))
    return total / (len(d) - 1)
result["dev_unigram_ce"] = float(-((uni + 1e-3) / (uni + 1e-3).sum())[dev[1:]].log().mean())
result["dev_bigram_ce_by_k"] = {k: bigram_ce(k) for k in (0.01, 0.03, 0.1, 0.3)}

# documents: repeated vs unique ids
retained, removed = deduplicate(train)
repeated_ids = sorted(set(removed.values()))
rep = [d for d in retained if d["id"] in set(repeated_ids)]
uniq = [d for d in retained if d["id"] not in set(repeated_ids)]
lengths = [len(tok.encode(d["text"], add_special_tokens=False).ids) + 2 for d in retained]
dev_lengths = [len(tok.encode(d["text"], add_special_tokens=False).ids) + 2 for d in dev_docs]
result["doc_tokens"] = {"train_mean": sum(lengths) / len(lengths), "train_min": min(lengths),
                        "train_median": sorted(lengths)[len(lengths) // 2],
                        "dev_mean": sum(dev_lengths) / len(dev_lengths),
                        "dev_frac_shorter_than_66": sum(l <= 66 for l in dev_lengths) / len(dev_lengths)}
result["duplicate_token_share_of_baseline_stream"] = 1 - token_stream(retained, tok).numel() / full.numel()
rep_stream, uniq_stream = token_stream(rep, tok), token_stream(uniq, tok)

def load(path, norm="pre"):
    run = json.loads((Path(path) / "run.json").read_text())
    m = TinyLM(ModelConfig(**run["config"]["model"]))
    m.load_state_dict(torch.load(Path(path) / "checkpoint.pt", weights_only=True)["model"])
    return m.eval()

runs = {"seed0": "outputs/required", "seed1": "SEED1", "seed2": "SEED2"}
mem = {}
for seed, root in runs.items():
    for cond in ("baseline", "dedup", "post"):
        m = load(f"{root}/{cond}" if not root.startswith("SEED") else f"outputs/extra/seed{root[-1]}/{cond}/{cond}")
        mem[f"{seed}/{cond}"] = {"repeated_train_docs": evaluate(m, rep_stream)["loss"],
                                 "unique_train_docs": evaluate(m, uniq_stream)["loss"],
                                 "dev": evaluate(m, dev)["loss"]}
result["memorization"] = mem

# EOS behaviour on dev for the seed0 baseline
m = load("outputs/required/baseline")
with torch.no_grad():
    probs_end, probs_other = [], []
    for start in range(0, len(dev) - 1, 128):
        w = dev[start:start + 129]
        p = model_p = m(w[:-1].unsqueeze(0))[0].softmax(-1)[:, 2]
        tgt = w[1:]
        probs_end += p[tgt == 2].tolist()
        probs_other += p[tgt != 2].tolist()
result["eos_prob_dev"] = {"mean_at_true_end": sum(probs_end) / len(probs_end),
                          "mean_elsewhere": sum(probs_other) / len(probs_other),
                          "n_end": len(probs_end)}
gens = []
eos = manifest["tokenizer"]["eos_id"]
for prompt in ("Once upon a time", "The little bird", "Lily opened the door"):
    for mode, t, p in (("greedy", 1.0, 1.0), ("sample", 0.7, 0.9), ("sample", 1.0, 1.0)):
        g = generate(m, [1] + tok.encode(prompt).ids, 400, eos, mode=mode, temperature=t, top_p=p,
                     generator=torch.Generator().manual_seed(29))
        gens.append({"prompt": prompt, "mode": mode, "t": t, "p": p, "stop": g["stop"], "n": len(g["tokens"])})
result["long_generation_400"] = gens
Path("outputs/extra/probe/analysis.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
