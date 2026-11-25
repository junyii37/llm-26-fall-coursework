"""Small CPU-only checks for contracts not covered by the public examples."""
import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from a2.data_policy import deduplicate, normalize_text
from a2.generate import choose_token, generate, sampling_probs
from a2.model import CausalSelfAttention, ModelConfig, TinyLM, scaled_dot_product_attention
from a2.train import learning_rate, load_checkpoint, make_batch, save_checkpoint, train_step


def tiny_model(norm="pre"):
    return TinyLM(ModelConfig(vocab_size=7, context=4, width=8, heads=2,
                              layers=1, ff_width=16, norm=norm))


def test_attention_against_independent_pytorch_reference():
    generator = torch.Generator().manual_seed(12)
    q = torch.randn(2, 3, 4, 5, generator=generator, dtype=torch.float64)
    k = torch.randn(2, 3, 6, 5, generator=generator, dtype=torch.float64)
    v = torch.randn(2, 3, 6, 2, generator=generator, dtype=torch.float64)
    allowed = torch.arange(6)[None, :] <= torch.arange(4)[:, None]
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    torch.testing.assert_close(scaled_dot_product_attention(q, k, v, allowed), expected)
    altered = v.clone()
    altered[:, :, 4:] = 1000
    torch.testing.assert_close(scaled_dot_product_attention(q, k, altered, allowed), expected)


@pytest.mark.parametrize("mask", [torch.zeros(2, 2, dtype=torch.bool), torch.ones(2, 2)])
def test_attention_rejects_invalid_mask(mask):
    values = torch.ones(1, 2, 3)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(values, values, values, mask)


def test_multihead_token_order_and_diagonal():
    attention = CausalSelfAttention(4, 2)
    with torch.no_grad():
        for layer in (attention.q_proj, attention.k_proj):
            layer.weight.zero_()
        for layer in (attention.v_proj, attention.out_proj):
            layer.weight.copy_(torch.eye(4))
    inputs = torch.tensor([[[1., 2., 10., 20.], [3., 4., 30., 40.], [8., 9., 80., 90.]]])
    # Uniform causal attention computes the running average separately in each head.
    expected = torch.tensor([[[1., 2., 10., 20.], [2., 3., 20., 30.], [4., 5., 40., 50.]]])
    torch.testing.assert_close(attention(inputs), expected)


@pytest.mark.parametrize("norm", ["pre", "post"])
def test_decoder_prefix_and_future_input_gradient(norm):
    torch.manual_seed(3)
    model = tiny_model(norm)
    ids = torch.tensor([[0, 1, 2, 3]])
    altered = torch.tensor([[0, 1, 5, 6]])
    torch.testing.assert_close(model(ids)[:, :2], model(altered)[:, :2], atol=0, rtol=0)
    captured = []

    def capture(module, inputs, output):
        output.retain_grad()
        captured.append(output)

    hook = model.token.register_forward_hook(capture)
    try:
        model(ids)[0, 1, 4].backward()
    finally:
        hook.remove()
    assert torch.count_nonzero(captured[0].grad[:, 2:]) == 0
    assert torch.count_nonzero(captured[0].grad[:, :2]) > 0
    assert model.readout.weight is model.token.weight


@pytest.mark.parametrize("length", [0, 5])
def test_decoder_rejects_context_overflow_and_empty_input(length):
    with pytest.raises(ValueError):
        tiny_model()(torch.zeros(1, length, dtype=torch.long))


def test_batch_is_shifted_and_contiguous():
    windows = torch.arange(24).view(3, 8)[:, ::2]
    inputs, targets = make_batch(windows)
    assert inputs.is_contiguous() and targets.is_contiguous()
    assert inputs.tolist() == [[0, 2, 4], [8, 10, 12], [16, 18, 20]]
    assert targets.tolist() == [[2, 4, 6], [10, 12, 14], [18, 20, 22]]


def test_schedule_warmup_and_cosine_boundary():
    rates = [learning_rate(step, 8, 2, 0.01) for step in range(8)]
    assert rates[:2] == pytest.approx([0.005, 0.01])
    assert rates[2] == pytest.approx(0.001 + 0.009 * (1 + math.cos(math.pi / 6)) / 2)
    assert rates[-1] == pytest.approx(0.001)
    assert all(a > b for a, b in zip(rates[1:], rates[2:]))


def test_train_step_clears_gradients_clips_and_updates_once():
    torch.manual_seed(8)
    model = nn.Embedding(7, 7)
    reference = copy.deepcopy(model)
    windows = torch.tensor([[0, 1, 2, 3], [3, 4, 5, 6]])
    expected_loss = F.cross_entropy(reference(windows[:, :-1]).reshape(-1, 7),
                                    windows[:, 1:].reshape(-1))
    expected_loss.backward()
    expected_norm = reference.weight.grad.norm().item()
    model.eval()
    model.weight.grad = torch.full_like(model.weight, 1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    metrics = train_step(model, optimizer, windows, 0.01)
    assert model.training
    assert metrics["loss"] == pytest.approx(expected_loss.item())
    assert metrics["grad_norm"] == pytest.approx(expected_norm)
    assert model.weight.grad.norm().item() <= 0.010001
    assert optimizer.state[model.weight]["step"].item() == 1


@pytest.mark.parametrize("updates", [0, 1])
def test_checkpoint_roundtrip_including_empty_optimizer(tmp_path, updates):
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    sampler = torch.Generator().manual_seed(9)
    for _ in range(updates):
        train_step(model, optimizer, torch.tensor([[0, 1, 2, 3, 4]]), 1)
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, optimizer, updates, {"seed": 9}, sampler)
    expected_python = random.random()
    expected_torch = torch.rand(3)
    expected_sampler = torch.rand(3, generator=sampler)
    restored = tiny_model()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.9)
    assert load_checkpoint(path, restored, restored_optimizer, {"seed": 9}, sampler) == updates
    assert random.random() == expected_python
    torch.testing.assert_close(torch.rand(3), expected_torch, atol=0, rtol=0)
    torch.testing.assert_close(torch.rand(3, generator=sampler), expected_sampler, atol=0, rtol=0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    assert restored_optimizer.param_groups[0]["lr"] == 0.01


@pytest.mark.parametrize("field,bad_value", [
    ("config", {"seed": 10}), ("version", 999),
    ("torch_version", "incompatible"), ("device_type", "cuda"),
])
def test_incompatible_checkpoint_rejected_before_mutation(tmp_path, field, bad_value):
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters())
    sampler = torch.Generator().manual_seed(9)
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, optimizer, 0, {"seed": 9}, sampler)
    state = torch.load(path, weights_only=True)
    state[field] = bad_value
    torch.save(state, path)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    torch_rng, sampler_rng, python_rng = torch.get_rng_state(), sampler.get_state(), random.getstate()
    with pytest.raises(ValueError):
        load_checkpoint(path, model, optimizer, {"seed": 9}, sampler)
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert torch.equal(sampler.get_state(), sampler_rng)
    assert random.getstate() == python_rng
    assert not optimizer.state


def test_tiny_resume_in_fresh_process(tmp_path):
    random.seed(18)
    torch.manual_seed(18)
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    sampler = torch.Generator().manual_seed(19)
    for _ in range(2):
        train_step(model, optimizer, torch.randint(7, (2, 5), generator=sampler), 1)
    checkpoint = tmp_path / "half.pt"
    save_checkpoint(checkpoint, model, optimizer, 2, {"seed": 18}, sampler)
    expected_draws = [random.random(), torch.rand(1).item()]
    losses = [train_step(model, optimizer, torch.randint(7, (2, 5), generator=sampler), 1)["loss"]
              for _ in range(2)]
    child = '''
import random, sys, torch
from a2.model import ModelConfig, TinyLM
from a2.train import load_checkpoint, train_step
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
model = TinyLM(ModelConfig(vocab_size=7, context=4, width=8, heads=2, layers=1, ff_width=16))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.8)
sampler = torch.Generator()
step = load_checkpoint(sys.argv[1], model, optimizer, {"seed": 18}, sampler)
draws = [random.random(), torch.rand(1).item()]
losses = [train_step(model, optimizer, torch.randint(7, (2, 5), generator=sampler), 1)["loss"] for _ in range(2)]
torch.save({"model": model.state_dict(), "losses": losses, "draws": draws, "step": step}, sys.argv[2])
'''
    output = tmp_path / "child.pt"
    subprocess.run([sys.executable, "-c", child, str(checkpoint), str(output)], check=True,
                   cwd=Path(__file__).resolve().parents[1], timeout=30,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    resumed = torch.load(output, weights_only=True)
    assert resumed["step"] == 2 and resumed["draws"] == expected_draws
    assert resumed["losses"] == losses
    for key, value in model.state_dict().items():
        torch.testing.assert_close(resumed["model"][key], value, atol=0, rtol=0)


def test_top_p_ties_exact_threshold_and_full_distribution():
    logits = torch.zeros(4)
    torch.testing.assert_close(sampling_probs(logits, 1, 0.5), torch.tensor([0.5, 0.5, 0., 0.]))
    torch.testing.assert_close(sampling_probs(logits, 1, 0.01), torch.tensor([1., 0., 0., 0.]))
    torch.testing.assert_close(sampling_probs(logits, 1, 1), torch.full((4,), 0.25))
    assert choose_token(torch.tensor([0., 2., 2.]), "greedy", 0, 0, None) == 1
    probabilities = sampling_probs(torch.tensor([0., 2., 1.]), 0.5, 1)
    assert probabilities[1] > sampling_probs(torch.tensor([0., 2., 1.]), 1, 1)[1]


@pytest.mark.parametrize("temperature,top_p", [(0, 1), (-1, 1), (math.inf, 1), (1, 0), (1, 1.1)])
def test_sampling_rejects_invalid_parameters(temperature, top_p):
    with pytest.raises(ValueError):
        sampling_probs(torch.zeros(3), temperature, top_p)


def test_sampling_is_reproducible_with_cpu_generator():
    def sequence(seed):
        generator = torch.Generator().manual_seed(seed)
        return [choose_token(torch.tensor([0., 1., 2.]), "sample", 1, 0.9, generator) for _ in range(8)]
    assert sequence(29) == sequence(29)


class FixedDecoder(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(context=2)
        self.tokens = tokens
        self.windows = []

    def forward(self, ids):
        self.windows.append(ids.tolist()[0])
        logits = torch.full((*ids.shape, 7), -10.)
        logits[:, -1, self.tokens[len(self.windows) - 1]] = 10
        return logits


def test_generation_crops_stops_and_restores_training_mode():
    model = FixedDecoder([4, 2])
    actual = generate(model, [0, 1, 2], 4, 2, mode="greedy")
    assert actual == {"tokens": [4, 2], "stop": "eos"}
    assert model.windows == [[1, 2], [2, 4]]
    assert model.training


def test_generation_zero_budget_length_stop_and_exception_mode():
    model = FixedDecoder([4, 5]).eval()
    assert generate(model, [2], 0, 2) == {"tokens": [], "stop": "length"}
    assert not model.windows and not model.training
    assert generate(model, [1], 2, 2, mode="greedy") == {"tokens": [4, 5], "stop": "length"}
    broken = FixedDecoder([4]).train()
    with pytest.raises(ValueError):
        generate(broken, [1], 1, 2, mode="invalid")
    assert broken.training


def test_dedup_unicode_newlines_original_records_and_order():
    documents = [{"id": "z", "text": "  cafe\u0301\r\nx\ry  ", "extra": 1},
                 {"id": "a", "text": "caf\u00e9\nx\ny", "extra": 2},
                 {"id": "c", "text": "CAF\u00c9\nx\ny"},
                 {"id": "b", "text": "caf\u00e9  x\ny"}]
    before = copy.deepcopy(documents)
    kept, removed = deduplicate(documents)
    assert [row["id"] for row in kept] == ["a", "b", "c"]
    assert kept[0] is documents[1] and removed == {"z": "a"}
    assert documents == before
    assert deduplicate(list(reversed(documents))) == (kept, removed)
    assert deduplicate([]) == ([], {})
    assert normalize_text(" \tA  B\r\nC\t ") == "A  B\nC"


@pytest.mark.parametrize("documents", [
    [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}],
    [{"id": "a", "text": " \r\n\t"}], [{"id": "", "text": "x"}],
    [{"id": 1, "text": "x"}], [{"id": "a", "text": None}], [{}], ["text"],
])
def test_dedup_rejects_invalid_documents(documents):
    with pytest.raises(ValueError):
        deduplicate(documents)


def test_supplied_training_corpus_dedup_counts_without_tokenization():
    path = Path(__file__).resolve().parents[1] / "data/train.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    kept, removed = deduplicate(records)
    assert len(records) == 2816 and len(kept) == 2048 and len(removed) == 768
