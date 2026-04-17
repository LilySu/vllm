"""Platform detection — CUDA only."""

import torch


def check_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required. No CUDA-capable GPU detected."
        )


def get_device_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def get_compute_capability() -> tuple[int, int]:
    if torch.cuda.is_available():
        return torch.cuda.get_device_capability(0)
    return (0, 0)
