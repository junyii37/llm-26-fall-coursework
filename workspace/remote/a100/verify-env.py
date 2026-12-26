"""Check Python and CUDA without running a course experiment."""

import json
import sys
from pathlib import Path

import torch


def main():
    prefix = Path(sys.prefix).resolve()
    storage = Path('/inspire/hdd/project/fdu-llm-26-fall/public/junyii37').resolve()
    if storage not in prefix.parents:
        raise RuntimeError(f'Python environment is outside project storage: {prefix}')
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch cannot use CUDA')
    device = torch.device('cuda:0')
    x = torch.ones((16, 16), device=device)
    result = x @ x
    torch.cuda.synchronize(device)
    if result.shape != x.shape or not torch.all(result == 16):
        raise RuntimeError('CUDA matrix multiplication failed')
    print(json.dumps({
        'python': sys.version.split()[0],
        'environment': str(prefix),
        'torch': torch.__version__,
        'torch_cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device),
        'gpu_memory_gib': round(torch.cuda.get_device_properties(device).total_memory / 2**30, 1),
        'cuda_matrix_multiply': 'passed',
    }, indent=2))


if __name__ == '__main__':
    main()
