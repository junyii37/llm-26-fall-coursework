"""Check the installed CUDA stack with one A2 forward and training update."""

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assignments/a2-build-a-small-lm"))
from a2.model import ModelConfig, TinyLM
from a2.train import train_step


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA")

    device = torch.device("cuda:0")
    config = ModelConfig(vocab_size=32, context=8, width=16, heads=4,
                         layers=1, ff_width=32)
    model = TinyLM(config).to(device)
    windows = torch.randint(config.vocab_size, (2, 9), device=device)
    logits = model(windows[:, :-1])
    if logits.shape != (2, 8, config.vocab_size) or not logits.isfinite().all():
        raise RuntimeError("A2 model produced invalid CUDA logits")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    result = train_step(model, optimizer, windows, max_grad_norm=1.0)
    torch.cuda.synchronize(device)
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError("A2 training update produced nonfinite metrics")

    print(json.dumps({
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(device).total_memory / 2**30, 1),
        "a2_logits_shape": list(logits.shape),
        "a2_train_step": result,
    }, indent=2))


if __name__ == "__main__":
    main()
