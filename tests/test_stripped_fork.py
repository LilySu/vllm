# SPDX-License-Identifier: Apache-2.0
"""
Tests for the stripped vLLM fork (DeepSeek + GLM on NVIDIA CUDA only).

These tests verify that the fork correctly:
1. Registers only the intended model architectures
2. Maps every registered architecture to an existing module file
3. Preserves all critical kernel/layer infrastructure for DeepSeek and GLM
4. Removes non-CUDA platform backends from the plugin registry
5. Removes non-CUDA attention backend enum members
6. Keeps all MLA and MoE optimization layers intact
7. Keeps tool parsers only for DeepSeek and GLM
"""

import ast
import importlib
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "vllm" / "model_executor" / "models"
PLATFORMS_DIR = REPO_ROOT / "vllm" / "platforms"
ATTN_BACKENDS_DIR = REPO_ROOT / "vllm" / "v1" / "attention" / "backends"
TOOL_PARSERS_DIR = REPO_ROOT / "vllm" / "tool_parsers"
CSRC_DIR = REPO_ROOT / "csrc"

# ---------- Expected state after stripping ----------

EXPECTED_TEXT_GEN_ARCHS = {
    "ChatGLMModel",
    "ChatGLMForConditionalGeneration",
    "DeepseekForCausalLM",
    "DeepseekV2ForCausalLM",
    "DeepseekV3ForCausalLM",
    "DeepseekV32ForCausalLM",
    "GlmForCausalLM",
    "Glm4ForCausalLM",
    "Glm4MoeForCausalLM",
    "Glm4MoeLiteForCausalLM",
    "GlmMoeDsaForCausalLM",
}

EXPECTED_SPEC_DECODE_ARCHS = {
    "ExtractHiddenStatesModel",
    "Eagle3DeepseekV2ForCausalLM",
    "Eagle3DeepseekV3ForCausalLM",
    "EagleDeepSeekMTPModel",
    "DeepSeekMTPModel",
    "Glm4MoeMTPModel",
    "Glm4MoeLiteMTPModel",
}

EXPECTED_MODEL_FILES = {
    "__init__.py",
    "adapters.py",
    "chatglm.py",
    "config.py",
    "deepseek_eagle.py",
    "deepseek_eagle3.py",
    "deepseek_mtp.py",
    "deepseek_v2.py",
    "extract_hidden_states.py",
    "glm.py",
    "glm4.py",
    "glm4_moe.py",
    "glm4_moe_lite.py",
    "glm4_moe_lite_mtp.py",
    "glm4_moe_mtp.py",
    "interfaces.py",
    "interfaces_base.py",
    "llama.py",
    "module_mapping.py",
    "registry.py",
    "utils.py",
}

REMOVED_PLATFORM_FILES = {"rocm.py", "tpu.py", "xpu.py", "cpu.py", "zen_cpu.py"}
REQUIRED_PLATFORM_FILES = {"__init__.py", "cuda.py", "interface.py"}

REMOVED_ATTN_BACKEND_FILES = {
    "rocm_attn.py",
    "rocm_aiter_fa.py",
    "rocm_aiter_unified_attn.py",
    "cpu_attn.py",
}

REMOVED_MLA_BACKEND_FILES = {
    "rocm_aiter_mla.py",
    "rocm_aiter_mla_sparse.py",
    "xpu_mla_sparse.py",
    "aiter_triton_mla.py",
}


# ============================================================
# 1. MODEL REGISTRY TESTS
# ============================================================

class TestModelRegistry:
    """Verify registry contains exactly the intended model architectures."""

    @pytest.fixture(autouse=True)
    def _parse_registry(self):
        """Parse registry.py with AST to extract dict contents without importing."""
        source = (MODELS_DIR / "registry.py").read_text()
        tree = ast.parse(source)
        self.dicts = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and isinstance(node.value, ast.Dict):
                    keys = []
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            keys.append(k.value)
                    self.dicts[target.id] = keys

    def test_text_generation_models(self):
        archs = set(self.dicts.get("_TEXT_GENERATION_MODELS", []))
        assert archs == EXPECTED_TEXT_GEN_ARCHS

    def test_speculative_decoding_models(self):
        archs = set(self.dicts.get("_SPECULATIVE_DECODING_MODELS", []))
        assert archs == EXPECTED_SPEC_DECODE_ARCHS

    def test_embedding_models_empty(self):
        assert self.dicts.get("_EMBEDDING_MODELS", []) == []

    def test_multimodal_models_empty(self):
        assert self.dicts.get("_MULTIMODAL_MODELS", []) == []

    def test_reward_models_empty(self):
        assert self.dicts.get("_REWARD_MODELS", []) == []

    def test_classification_models_empty(self):
        assert self.dicts.get("_TOKEN_CLASSIFICATION_MODELS", []) == []
        assert self.dicts.get("_SEQUENCE_CLASSIFICATION_MODELS", []) == []

    def test_transformers_models_empty(self):
        assert self.dicts.get("_TRANSFORMERS_SUPPORTED_MODELS", []) == []
        assert self.dicts.get("_TRANSFORMERS_BACKEND_MODELS", []) == []

    def test_no_unrecognized_architectures(self):
        """Every registered architecture should be DeepSeek, GLM, ChatGLM, or infra."""
        all_archs = set()
        for name in (
            "_TEXT_GENERATION_MODELS",
            "_SPECULATIVE_DECODING_MODELS",
        ):
            all_archs.update(self.dicts.get(name, []))
        for arch in all_archs:
            lower = arch.lower()
            assert any(
                kw in lower
                for kw in ("deepseek", "glm", "chatglm", "extracthidden")
            ), f"Unexpected architecture in registry: {arch}"


# ============================================================
# 2. MODEL FILE INTEGRITY TESTS
# ============================================================

class TestModelFiles:
    """Verify exactly the right model files exist."""

    def test_expected_files_exist(self):
        actual = {f.name for f in MODELS_DIR.glob("*.py")}
        assert EXPECTED_MODEL_FILES.issubset(actual), (
            f"Missing: {EXPECTED_MODEL_FILES - actual}"
        )

    def test_no_unexpected_model_files(self):
        actual = {f.name for f in MODELS_DIR.glob("*.py")}
        unexpected = actual - EXPECTED_MODEL_FILES
        assert not unexpected, f"Unexpected model files: {unexpected}"

    def test_all_model_files_parse(self):
        """Every remaining model file should be valid Python."""
        for f in MODELS_DIR.glob("*.py"):
            source = f.read_text()
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"{f.name} has syntax error: {e}")

    def test_registry_module_references_exist(self):
        """Every (module, class) pair in the registry should reference an existing file."""
        source = (MODELS_DIR / "registry.py").read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if (
                    isinstance(target, ast.Name)
                    and target.id in (
                        "_TEXT_GENERATION_MODELS",
                        "_SPECULATIVE_DECODING_MODELS",
                    )
                    and isinstance(node.value, ast.Dict)
                ):
                    for val in node.value.values:
                        if isinstance(val, ast.Tuple) and len(val.elts) >= 1:
                            module_name = val.elts[0]
                            if isinstance(module_name, ast.Constant):
                                mod_file = MODELS_DIR / f"{module_name.value}.py"
                                assert mod_file.exists(), (
                                    f"Registry references module '{module_name.value}' "
                                    f"but {mod_file} does not exist"
                                )


# ============================================================
# 3. MODEL CROSS-IMPORT INTEGRITY TESTS
# ============================================================

class TestModelDependencies:
    """Verify internal model imports reference only existing model files."""

    def _extract_model_imports(self, filepath: Path) -> list[str]:
        """Extract modules imported from within vllm.model_executor.models."""
        source = filepath.read_text()
        tree = ast.parse(source)
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                # Handle absolute imports: from vllm.model_executor.models.X
                if "vllm" in node.module and "model_executor" in node.module:
                    parts = node.module.split(".")
                    for i, part in enumerate(parts):
                        if part == "models" and i + 1 < len(parts):
                            modules.append(parts[i + 1])
                # Handle relative imports: from .X import Y (level=1)
                elif (
                    node.level and node.level == 1
                    and node.module
                    and "." not in node.module
                ):
                    modules.append(node.module)
        return modules

    def test_glm_imports_llama(self):
        mods = self._extract_model_imports(MODELS_DIR / "glm.py")
        assert "llama" in mods
        assert (MODELS_DIR / "llama.py").exists()

    def test_glm4_imports_llama(self):
        mods = self._extract_model_imports(MODELS_DIR / "glm4.py")
        assert "llama" in mods

    def test_glm4_moe_lite_imports(self):
        mods = self._extract_model_imports(MODELS_DIR / "glm4_moe_lite.py")
        assert "deepseek_v2" in mods
        assert "glm4_moe" in mods

    def test_deepseek_mtp_imports(self):
        mods = self._extract_model_imports(MODELS_DIR / "deepseek_mtp.py")
        assert "deepseek_v2" in mods

    def test_no_broken_cross_imports(self):
        """No model file should import from a deleted model module."""
        existing_modules = {f.stem for f in MODELS_DIR.glob("*.py")}
        for filepath in MODELS_DIR.glob("*.py"):
            imported = self._extract_model_imports(filepath)
            for mod in imported:
                assert mod in existing_modules, (
                    f"{filepath.name} imports deleted module '{mod}'"
                )


# ============================================================
# 4. PLATFORM BACKEND TESTS
# ============================================================

class TestPlatforms:
    """Verify non-CUDA platforms are removed."""

    def test_removed_platform_files(self):
        for name in REMOVED_PLATFORM_FILES:
            assert not (PLATFORMS_DIR / name).exists(), (
                f"Platform file {name} should have been removed"
            )

    def test_required_platform_files(self):
        for name in REQUIRED_PLATFORM_FILES:
            assert (PLATFORMS_DIR / name).exists(), (
                f"Required platform file {name} is missing"
            )

    def test_init_only_registers_cuda(self):
        source = (PLATFORMS_DIR / "__init__.py").read_text()
        assert "cuda_platform_plugin" in source
        assert "rocm_platform_plugin" not in source
        assert "tpu_platform_plugin" not in source
        assert "xpu_platform_plugin" not in source
        assert "cpu_platform_plugin" not in source


# ============================================================
# 5. ATTENTION BACKEND TESTS
# ============================================================

class TestAttentionBackends:
    """Verify non-CUDA attention backends are removed."""

    def test_removed_backend_files(self):
        for name in REMOVED_ATTN_BACKEND_FILES:
            assert not (ATTN_BACKENDS_DIR / name).exists(), (
                f"Backend file {name} should have been removed"
            )

    def test_removed_mla_backend_files(self):
        mla_dir = ATTN_BACKENDS_DIR / "mla"
        for name in REMOVED_MLA_BACKEND_FILES:
            assert not (mla_dir / name).exists(), (
                f"MLA backend file {name} should have been removed"
            )

    def test_registry_no_rocm_backends(self):
        source = (ATTN_BACKENDS_DIR / "registry.py").read_text()
        assert "ROCM_ATTN" not in source
        assert "ROCM_AITER" not in source
        assert "CPU_ATTN" not in source
        assert "XPU_MLA" not in source

    def test_cuda_backends_preserved(self):
        """Key CUDA backends must still exist."""
        source = (ATTN_BACKENDS_DIR / "registry.py").read_text()
        for backend in (
            "FLASH_ATTN",
            "FLASHINFER",
            "TRITON_ATTN",
            "FLASHINFER_MLA",
            "CUTLASS_MLA",
            "FLASHMLA",
            "FLASH_ATTN_MLA",
            "TRITON_MLA",
            "FLASHMLA_SPARSE",
            "FLASHINFER_MLA_SPARSE",
        ):
            assert backend in source, f"CUDA backend {backend} missing from registry"

    def test_mla_backends_directory_exists(self):
        mla_dir = ATTN_BACKENDS_DIR / "mla"
        assert mla_dir.is_dir()
        mla_files = {f.name for f in mla_dir.glob("*.py")}
        for required in (
            "flashinfer_mla.py",
            "flashattn_mla.py",
            "cutlass_mla.py",
            "triton_mla.py",
            "flashmla.py",
            "flashmla_sparse.py",
        ):
            assert required in mla_files, f"MLA backend {required} is missing"


# ============================================================
# 6. KERNEL AND OPTIMIZATION INFRASTRUCTURE TESTS
# ============================================================

class TestKernelInfrastructure:
    """Verify all optimization kernels for DeepSeek/GLM are intact."""

    def test_mla_layer_exists(self):
        assert (REPO_ROOT / "vllm/model_executor/layers/mla.py").exists()

    def test_fused_moe_directory(self):
        moe_dir = REPO_ROOT / "vllm/model_executor/layers/fused_moe"
        assert moe_dir.is_dir()
        py_files = list(moe_dir.glob("*.py"))
        assert len(py_files) >= 20, f"Expected 20+ MoE files, found {len(py_files)}"

    def test_moe_cuda_kernels(self):
        moe_dir = CSRC_DIR / "moe"
        assert moe_dir.is_dir()
        assert (moe_dir / "topk_softmax_kernels.cu").exists()
        assert (moe_dir / "moe_align_sum_kernels.cu").exists()
        assert (moe_dir / "torch_bindings.cpp").exists()

    def test_dsv3_kernels(self):
        assert (CSRC_DIR / "dsv3_fused_a_gemm.cu").exists()
        dsv3_router_files = list(CSRC_DIR.glob("moe/dsv3_router_gemm*.cu"))
        assert len(dsv3_router_files) >= 2, "DSV3 router GEMM kernels missing"

    def test_attention_kernels(self):
        attn_dir = CSRC_DIR / "attention"
        assert (attn_dir / "paged_attention_v1.cu").exists()
        assert (attn_dir / "paged_attention_v2.cu").exists()
        assert (attn_dir / "merge_attn_states.cu").exists()

    def test_mla_cutlass_kernels(self):
        mla_dir = CSRC_DIR / "attention" / "mla"
        assert mla_dir.is_dir(), "MLA CUTLASS kernel directory missing"

    def test_custom_all_reduce(self):
        assert (CSRC_DIR / "custom_all_reduce.cu").exists()

    def test_core_kernels(self):
        assert (CSRC_DIR / "cache_kernels.cu").exists()
        assert (CSRC_DIR / "activation_kernels.cu").exists()
        assert (CSRC_DIR / "layernorm_kernels.cu").exists()
        assert (CSRC_DIR / "pos_encoding_kernels.cu").exists()

    def test_quantization_kernels(self):
        quant_dir = CSRC_DIR / "quantization"
        assert quant_dir.is_dir()
        # FP8 support is via w8a8, marlin, and libtorch_stable scaled_mm
        assert (quant_dir / "w8a8").is_dir(), "W8A8 quantization kernels missing"
        assert (quant_dir / "marlin").is_dir(), "Marlin quantization kernels missing"

    def test_no_rocm_kernels(self):
        assert not (CSRC_DIR / "rocm").exists(), "csrc/rocm/ should be removed"

    def test_no_cpu_kernels(self):
        assert not (CSRC_DIR / "cpu").exists(), "csrc/cpu/ should be removed"


# ============================================================
# 7. TOOL PARSER TESTS
# ============================================================

class TestToolParsers:
    """Verify only DeepSeek/GLM tool parsers remain."""

    def test_deepseek_parsers_exist(self):
        assert (TOOL_PARSERS_DIR / "deepseekv3_tool_parser.py").exists()
        assert (TOOL_PARSERS_DIR / "deepseekv31_tool_parser.py").exists()
        assert (TOOL_PARSERS_DIR / "deepseekv32_tool_parser.py").exists()

    def test_glm_parsers_exist(self):
        assert (TOOL_PARSERS_DIR / "glm4_moe_tool_parser.py").exists()
        assert (TOOL_PARSERS_DIR / "glm47_moe_tool_parser.py").exists()

    def test_no_unrelated_parsers(self):
        allowed = {
            "__init__.py",
            "abstract_tool_parser.py",
            "utils.py",
            "deepseekv3_tool_parser.py",
            "deepseekv31_tool_parser.py",
            "deepseekv32_tool_parser.py",
            "glm4_moe_tool_parser.py",
            "glm47_moe_tool_parser.py",
        }
        actual = {f.name for f in TOOL_PARSERS_DIR.glob("*.py")}
        unexpected = actual - allowed
        assert not unexpected, f"Unexpected tool parsers: {unexpected}"

    def test_init_registers_only_deepseek_glm(self):
        source = (TOOL_PARSERS_DIR / "__init__.py").read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_TOOL_PARSERS_TO_REGISTER"
                and isinstance(node.value, ast.Dict)
            ):
                keys = [
                    k.value for k in node.value.keys if isinstance(k, ast.Constant)
                ]
                for key in keys:
                    assert any(
                        kw in key for kw in ("deepseek", "glm")
                    ), f"Tool parser '{key}' is not DeepSeek or GLM"


# ============================================================
# 8. CMAKE BUILD CONFIGURATION TESTS
# ============================================================

class TestCMake:
    """Verify CMakeLists.txt is correctly configured for CUDA-only."""

    @pytest.fixture(autouse=True)
    def _read_cmake(self):
        self.cmake = (REPO_ROOT / "CMakeLists.txt").read_text()

    def test_cuda_archs_restricted(self):
        assert 'set(CUDA_SUPPORTED_ARCHS "8.0;8.9;9.0;10.0")' in self.cmake

    def test_no_hip_supported_archs(self):
        assert "HIP_SUPPORTED_ARCHS" not in self.cmake

    def test_cuda_only_guard(self):
        assert "This build only supports CUDA" in self.cmake

    def test_no_rocm_extension(self):
        assert "_rocm_C" not in self.cmake

    def test_no_cpu_extension_cmake(self):
        assert "cpu_extension.cmake" not in self.cmake


# ============================================================
# 9. DISTRIBUTED INFRASTRUCTURE TESTS
# ============================================================

class TestDistributed:
    """Verify distributed communication infrastructure is preserved."""

    def test_distributed_module(self):
        dist_dir = REPO_ROOT / "vllm" / "distributed"
        assert dist_dir.is_dir()

    def test_tensor_parallel_exists(self):
        assert (
            REPO_ROOT / "vllm" / "distributed" / "parallel_state.py"
        ).exists()

    def test_custom_all_reduce_python(self):
        assert (
            REPO_ROOT / "vllm" / "distributed" / "device_communicators"
        ).is_dir()


# ============================================================
# 10. EXTENDED CLEANUP TESTS
# ============================================================

class TestExtendedCleanup:
    """Verify the broader sweep removed non-essential files."""

    def test_no_non_deepseek_glm_jinja_templates(self):
        allowed = {
            "template_chatglm.jinja",
            "template_chatglm2.jinja",
            "template_chatml.jinja",
            "tool_chat_template_deepseekr1.jinja",
            "tool_chat_template_deepseekv3.jinja",
            "tool_chat_template_deepseekv31.jinja",
            "tool_chat_template_glm4.jinja",
        }
        examples_dir = REPO_ROOT / "examples"
        actual = {f.name for f in examples_dir.glob("*.jinja")}
        unexpected = actual - allowed
        assert not unexpected, f"Unexpected jinja templates: {unexpected}"

    def test_pooling_examples_removed(self):
        assert not (REPO_ROOT / "examples" / "pooling").exists()

    def test_transformers_configs_trimmed(self):
        configs_dir = REPO_ROOT / "vllm" / "transformers_utils" / "configs"
        py_files = {f.name for f in configs_dir.glob("*.py")}
        allowed = {"__init__.py", "chatglm.py", "eagle.py"}
        unexpected = py_files - allowed
        assert not unexpected, f"Unexpected config files: {unexpected}"

    def test_processors_trimmed(self):
        proc_dir = REPO_ROOT / "vllm" / "transformers_utils" / "processors"
        py_files = {f.name for f in proc_dir.glob("*.py")}
        assert py_files == {"__init__.py"}, f"Unexpected processors: {py_files}"

    def test_chat_templates_trimmed(self):
        tpl_dir = REPO_ROOT / "vllm" / "transformers_utils" / "chat_templates"
        files = {f.name for f in tpl_dir.iterdir()}
        for removed in ("template_blip2.jinja", "template_fuyu.jinja",
                        "template_kimi_audio.jinja", "template_minicpmv45.jinja"):
            assert removed not in files, f"{removed} should be removed"

    def test_tokenizers_trimmed(self):
        tok_dir = REPO_ROOT / "vllm" / "tokenizers"
        py_files = {f.name for f in tok_dir.glob("*.py")}
        for removed in ("grok2.py", "mistral.py", "kimi_audio.py", "qwen_vl.py"):
            assert removed not in py_files, f"Tokenizer {removed} should be removed"
        assert "deepseek_v32.py" in py_files
        assert "hf.py" in py_files

    def test_renderers_trimmed(self):
        rend_dir = REPO_ROOT / "vllm" / "renderers"
        py_files = {f.name for f in rend_dir.glob("*.py")}
        for removed in ("grok2.py", "mistral.py", "terratorch.py"):
            assert removed not in py_files, f"Renderer {removed} should be removed"
        assert "deepseek_v32.py" in py_files

    def test_reasoning_parsers_trimmed(self):
        reason_dir = REPO_ROOT / "vllm" / "reasoning"
        py_files = {f.name for f in reason_dir.glob("*.py")}
        for removed in ("gemma4_reasoning_parser.py", "mistral_reasoning_parser.py",
                        "qwen3_reasoning_parser.py", "granite_reasoning_parser.py"):
            assert removed not in py_files, f"Reasoning parser {removed} should be removed"
        assert "deepseek_v3_reasoning_parser.py" in py_files
        assert "deepseek_r1_reasoning_parser.py" in py_files

    def test_rotary_embeddings_trimmed(self):
        rope_dir = REPO_ROOT / "vllm" / "model_executor" / "layers" / "rotary_embedding"
        py_files = {f.name for f in rope_dir.glob("*.py")}
        for removed in ("llama3_rope.py", "llama4_vision_rope.py",
                        "gemma4_rope.py", "phi3_long_rope_scaled_rope.py",
                        "telechat3_scaling_rope.py"):
            assert removed not in py_files, f"RoPE {removed} should be removed"
        assert "deepseek_scaling_rope.py" in py_files

    def test_multimodal_assets_removed(self):
        assets_dir = REPO_ROOT / "vllm" / "assets"
        py_files = {f.name for f in assets_dir.glob("*.py")}
        for removed in ("audio.py", "image.py", "video.py"):
            assert removed not in py_files, f"Asset {removed} should be removed"

    def test_non_cuda_dockerfiles_removed(self):
        docker_dir = REPO_ROOT / "docker"
        for removed in ("Dockerfile.cpu", "Dockerfile.rocm", "Dockerfile.rocm_base",
                        "Dockerfile.tpu", "Dockerfile.xpu", "Dockerfile.ppc64le",
                        "Dockerfile.s390x"):
            assert not (docker_dir / removed).exists(), f"{removed} should be removed"

    def test_non_cuda_requirements_removed(self):
        req_dir = REPO_ROOT / "requirements"
        for removed in ("cpu.txt", "rocm.txt", "tpu.txt", "xpu.txt"):
            assert not (req_dir / removed).exists(), f"requirements/{removed} should be removed"

    def test_mistral_utils_removed(self):
        assert not (REPO_ROOT / "vllm" / "utils" / "mistral.py").exists()
