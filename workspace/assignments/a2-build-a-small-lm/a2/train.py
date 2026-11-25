"""Part 2: next-token targets, one update, schedule, and full-state checkpointing."""
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F


_CHECKPOINT_VERSION = 1


def _accelerator_rng(device):
    """Capture only the accelerator used by the model; CPU state is separate."""
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "mps":
        return torch.mps.get_rng_state()
    if device.type != "cpu":
        raise ValueError(f"unsupported checkpoint device: {device.type}")
    return None


def make_batch(windows):
    """Split integer (B,T+1) windows into contiguous inputs/targets (B,T)."""
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError("windows must be (batch, time+1), with time >= 1")
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


def learning_rate(step, total_steps, warmup_steps, max_lr, min_ratio=0.1):
    """Zero-based update index. Warmup ends at w-1; final update uses min_ratio*max_lr.

    For s<w: max_lr*(s+1)/w. Otherwise cosine progress=(s-w+1)/(N-w).
    Require 1 <= w < N, 0 <= s < N, max_lr>0, and 0 <= min_ratio <= 1.
    """
    if not (1 <= warmup_steps < total_steps and 0 <= step < total_steps
            and math.isfinite(max_lr) and max_lr > 0 and 0 <= min_ratio <= 1):
        raise ValueError("invalid schedule arguments")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps + 1) / (total_steps - warmup_steps)
    return max_lr * (min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def train_step(model, optimizer, windows, max_grad_norm):
    """Mean next-token CE; clear grads; backward; global clipping; one optimizer step.

    Return {'loss': float, 'grad_norm': float} where grad_norm is BEFORE clipping.
    The driver sets optimizer learning rates before calling this function.
    """
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive and finite")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    inputs, targets = make_batch(windows)
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return {"loss": float(loss.detach()), "grad_norm": float(grad_norm)}


def save_checkpoint(path, model, optimizer, step, config, sampler):
    """Save after `step` completed updates. `config` includes schedule and data hashes.

    Save model, optimizer, completed-update count (also schedule position), Python
    RNG, CPU torch RNG, sampler Generator state, and active accelerator RNG.
    Only tensors and weights_only-compatible primitive containers may be stored.
    """
    if type(step) is not int or step < 0:
        raise ValueError("completed updates must be a nonnegative integer")
    device = next(model.parameters()).device
    state = {
        "version": _CHECKPOINT_VERSION,
        "torch_version": str(torch.__version__),
        "device_type": device.type,
        "config": config,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "sampler_rng": sampler.get_state(),
        "accelerator_rng": _accelerator_rng(device),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer, config, sampler):
    """Restore full state; reject mismatched config/device/version; return completed updates."""
    # Load RNG byte tensors on CPU even when model parameters live on an accelerator.
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    device = next(model.parameters()).device
    required = {
        "version", "torch_version", "device_type", "config", "step", "model",
        "optimizer", "python_rng", "torch_rng", "sampler_rng", "accelerator_rng",
    }
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("incomplete checkpoint")
    if state["version"] != _CHECKPOINT_VERSION or state["torch_version"] != str(torch.__version__):
        raise ValueError("incompatible checkpoint or PyTorch version")
    if state["config"] != config:
        raise ValueError("incompatible checkpoint configuration")
    if state["device_type"] != device.type or device.type not in ("cpu", "cuda", "mps"):
        raise ValueError("incompatible checkpoint device type")
    if type(state["step"]) is not int or state["step"] < 0:
        raise ValueError("invalid completed-update count")
    if (device.type == "cpu") != (state["accelerator_rng"] is None):
        raise ValueError("incompatible accelerator RNG state")

    # Validate CPU RNG states without changing the caller's RNGs or model.
    random.Random().setstate(state["python_rng"])
    torch.Generator().set_state(state["torch_rng"])
    torch.Generator(device=sampler.device).set_state(state["sampler_rng"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    sampler.set_state(state["sampler_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator_rng"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator_rng"])
    return state["step"]
