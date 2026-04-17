"""Model registry — maps HuggingFace architecture names to model classes.

When the engine loads a model, it reads `architectures` from the HF
config.json and looks it up here to find the implementation class.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn

_MODELS: dict[str, tuple[str, str]] = {
    # (module_name_relative_to_this_package, class_name)
    "DeepseekV3ForCausalLM": ("deepseek_v3", "DeepseekV3ForCausalLM"),
    "DeepseekV32ForCausalLM": ("deepseek_v3", "DeepseekV3ForCausalLM"),
    "DeepseekV2ForCausalLM": ("deepseek_v3", "DeepseekV3ForCausalLM"),
    "Glm4MoeForCausalLM": ("glm", "Glm4MoeForCausalLM"),
    "Glm4MoeLiteForCausalLM": ("glm", "Glm4MoeForCausalLM"),
}


def get_model_class(architecture: str) -> type[nn.Module]:
    """Resolve an architecture name to its implementation class."""
    if architecture not in _MODELS:
        supported = ", ".join(sorted(_MODELS.keys()))
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            f"Supported: {supported}"
        )
    module_name, class_name = _MODELS[architecture]
    module = importlib.import_module(
        f".{module_name}", package="vllm.model_executor.models"
    )
    return getattr(module, class_name)


def list_supported_architectures() -> list[str]:
    return sorted(_MODELS.keys())
