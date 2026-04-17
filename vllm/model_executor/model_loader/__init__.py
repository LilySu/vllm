"""Model loader — loads HF checkpoints into model instances.

Flow:
  1. Download/locate model weights (safetensors or pytorch bin)
  2. Resolve architecture via registry → get model class
  3. Instantiate model on meta device (no memory)
  4. Load weights tensor-by-tensor onto GPU
  5. Call post-processing (quantization repacking, etc.)
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoConfig

from vllm.config import ModelConfig
from vllm.model_executor.models.registry import get_model_class


def load_hf_config(model_config: ModelConfig) -> None:
    """Load and attach the HuggingFace config to our ModelConfig."""
    hf_config = AutoConfig.from_pretrained(
        model_config.model,
        trust_remote_code=model_config.trust_remote_code,
        revision=model_config.revision,
    )
    model_config.resolve_from_hf_config(hf_config)


def load_model(model_config: ModelConfig,
               device: str = "cuda") -> torch.nn.Module:
    """Full model loading pipeline.

    1. Load HF config
    2. Resolve model class from registry
    3. Instantiate model
    4. Load weights from checkpoint

    Returns the model on the target device, ready for inference.
    """
    # Step 1: resolve HF config if not already done
    if model_config.hf_config is None:
        load_hf_config(model_config)

    # Step 2: resolve model class
    model_cls = get_model_class(model_config.architecture)

    # Step 3: instantiate model
    # TODO: instantiate on meta device first, then load weights
    # to avoid 2x memory. For now, direct instantiation.
    dtype = _resolve_dtype(model_config.dtype, model_config.hf_config)
    with torch.device(device), torch.dtype(dtype):
        model = model_cls(model_config.hf_config)

    # Step 4: load weights
    # TODO: implement safetensors weight loading with name mapping.
    # The model's load_weights() method handles the mapping between
    # HF checkpoint tensor names and this model's parameter names.
    #
    # For now this is a stub — the model is initialized with random
    # weights. To make it work:
    #   weights = load_safetensors(model_config.model)
    #   model.load_weights(weights)

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


def _resolve_dtype(dtype_str: str, hf_config) -> torch.dtype:
    if dtype_str == "auto":
        hf_dtype = getattr(hf_config, "torch_dtype", None)
        if hf_dtype is not None and isinstance(hf_dtype, torch.dtype):
            return hf_dtype
        return torch.bfloat16
    return getattr(torch, dtype_str, torch.bfloat16)
