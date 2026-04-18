# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Model configs for DeepSeek and GLM model families.
"""

from __future__ import annotations

import importlib

_CLASS_TO_MODULE: dict[str, str] = {
    "ChatGLMConfig": "vllm.transformers_utils.configs.chatglm",
    "EAGLEConfig": "vllm.transformers_utils.configs.eagle",
    "DeepseekV3Config": "transformers",
}

__all__ = [
    "ChatGLMConfig",
    "EAGLEConfig",
    "DeepseekV3Config",
]


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'configs' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))
