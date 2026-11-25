"""Add a clearly labelled supplementary block to results.json.

Part A runs small independent checks of the submitted modules now.
Part B copies exploratory train/dev-only measurements from outputs/extra/.
Run from the A2 directory: python add_supplementary.py
"""
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
from a2.model import CausalSelfAttention, ModelConfig, TinyLM, scaled_dot_product_attention  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(2)

# A1. Hand-checkable attention example.
q = torch.zeros(2, 3)
v = torch.tensor([[2.0], [8.0]])
causal = torch.tensor([[True, False], [True, True]])
hand = scaled_dot_product_attention(q, q, v, causal).tolist()

# A2. Batched multi-head attention with a broadcast mask vs. PyTorch's fused reference.
g = torch.Generator().manual_seed(12)
q, k = torch.randn(2, 4, 5, 8, generator=g), torch.randn(2, 4, 7, 8, generator=g)
vv = torch.randn(2, 4, 7, 3, generator=g)
mask = torch.arange(7)[None, :] <= torch.arange(5)[:, None] + 2
sdpa_error = float((scaled_dot_product_attention(q, k, vv, mask)
                    - F.scaled_dot_product_attention(q, k, vv, attn_mask=mask)).abs().max())

# A3. CausalSelfAttention vs. nn.MultiheadAttention with copied weights.
mine = CausalSelfAttention(16, 4)
ref = nn.MultiheadAttention(16, 4, bias=False, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([mine.q_proj.weight, mine.k_proj.weight, mine.v_proj.weight]))
    ref.out_proj.weight.copy_(mine.out_proj.weight)
x = torch.randn(3, 6, 16, generator=g)
blocked = torch.ones(6, 6, dtype=torch.bool).triu(1)  # True = blocked in nn.MultiheadAttention
mha_error = float((mine(x) - ref(x, x, x, attn_mask=blocked, need_weights=False)[0]).abs().max())

# A4. Gradient of a position-1 logit w.r.t. the first block's input, both norm variants.
gradients = {}
for norm in ("pre", "post"):
    torch.manual_seed(3)
    model = TinyLM(ModelConfig(vocab_size=7, context=4, width=16, heads=4, layers=1, ff_width=32, norm=norm))
    captured = []
    hook = model.blocks[0].register_forward_pre_hook(lambda m, a: (a[0].retain_grad(), captured.append(a[0]))[1] and None)
    model(torch.tensor([[0, 1, 3, 4]]))[0, 1, 5].backward()
    hook.remove()
    grad = captured[0].grad[0]
    gradients[norm] = {"future_positions_2_3_max_abs": float(grad[2:].abs().max()),
                       "past_positions_0_1_max_abs": float(grad[:2].abs().max())}

# B. Exploratory measurements copied from saved train/dev-only runs (never the final split).
extra = HERE / "outputs/extra"
analysis = json.loads((extra / "probe/analysis.json").read_text())
post_probe = json.loads((extra / "probe/runs/post2/probe.json").read_text())
pre_probe = json.loads((extra / "probe/runs/pre2/probe.json").read_text())


def probe_summary(name):
    probe = json.loads((extra / f"probe/runs/{name}/probe.json").read_text())
    stuck = [row["step"] for row in probe["probes"] if row["context1_dev_loss"] > 5.7]
    return {"changed_setting": {k: probe["args"][k] for k in ("lr", "warmup", "steps", "clip")},
            "last_probe_step_with_current_token_dev_loss_above_5.7": max(stuck) if stuck else None,
            "final_dev_loss": probe["dev"][-1]["loss"]}


seeds = {}
for s in (1, 2):
    config = json.loads((extra / f"cpu-seed{s}.json").read_text())
    seeds[str(config["seed"])] = {c: json.loads((extra / f"seed{s}/{c}/{c}/run.json").read_text())["dev"][-1]["loss"]
                                 for c in ("baseline", "post", "dedup")}

supplementary = {
    "label": ("Supplementary evidence, not produced by run.py finalize. Part 'checks' was computed with the "
              "submitted modules; part 'exploratory' copies development-only measurements (train/dev splits, "
              "never the final split) from extra runs. Neither part changed the required configuration."),
    "checks": {
        "environment": {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                        "torch": str(torch.__version__), "platform": platform.platform()},
        "hand_attention_example": {"q": "zeros(2,3)", "k": "zeros(2,3)", "v": [[2.0], [8.0]],
                                   "mask": "causal", "expected": [[2.0], [5.0]], "output": hand},
        "attention_vs_torch_sdpa_max_abs_error": sdpa_error,
        "self_attention_vs_nn_MultiheadAttention_max_abs_error": mha_error,
        "first_block_input_gradient": gradients,
    },
    "exploratory": {
        "dev_unigram_cross_entropy": analysis["dev_unigram_ce"],
        "dev_bigram_cross_entropy_add_0.01": analysis["dev_bigram_ce_by_k"]["0.01"],
        "post_norm_last_block_mean_pairwise_cosine": {str(r["step"]): r["hidden_mean_cosine"]
                                                      for r in post_probe["probes"] if r["step"] in (64, 128, 256, 320, 384, 512)},
        "pre_norm_last_block_mean_pairwise_cosine": {str(r["step"]): r["hidden_mean_cosine"]
                                                     for r in pre_probe["probes"] if r["step"] in (16, 64)},
        "post_norm_current_token_only_dev_loss": {str(r["step"]): r["context1_dev_loss"]
                                                  for r in post_probe["probes"] if r["step"] in (64, 128, 256, 512)},
        "post_norm_single_setting_probes": {name: probe_summary(name) for name in
                                            ("post2", "post_warm128", "post_lr2e-3")},
        "extra_seed_dev_losses": seeds,
        "loss_on_repeated_vs_unique_train_docs": analysis["memorization"],
        "duplicate_token_share_of_baseline_stream": analysis["duplicate_token_share_of_baseline_stream"],
        "train_document_tokens": {k: analysis["doc_tokens"][k] for k in ("train_mean", "train_min")},
        "eos_probability_on_dev": analysis["eos_prob_dev"],
        "generation_with_400_token_budget": analysis["long_generation_400"],
    },
}

results_path = HERE / "results.json"
results = json.loads(results_path.read_text())
results["supplementary"] = supplementary
results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
print(json.dumps(supplementary["checks"], indent=1))
