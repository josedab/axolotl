"""Tests for auto-detection utilities"""

import pytest

from axolotl.utils.detection.model_detector import (
    detect_model_family,
    detect_model_type,
    estimate_model_size,
    get_model_info,
)
from axolotl.utils.detection.tokenizer_detector import detect_tokenizer_type
from axolotl.utils.detection.chat_template_detector import detect_chat_template
from axolotl.utils.detection.auto_configure import (
    auto_configure,
    apply_smart_defaults,
    get_configuration_recommendations,
)


class TestModelDetector:
    """Tests for model detection utilities"""

    @pytest.mark.parametrize(
        "model_id,expected_family",
        [
            ("meta-llama/Llama-3.1-8B", "llama"),
            ("meta-llama/Meta-Llama-3.1-70B", "llama"),
            ("mistralai/Mistral-7B-v0.1", "mistral"),
            ("mistralai/Mixtral-8x7B-v0.1", "mixtral"),
            ("Qwen/Qwen2-7B", "qwen"),
            ("tiiuae/falcon-7b", "falcon"),
            ("microsoft/phi-2", "phi"),
            ("google/gemma-7b", "gemma"),
            ("bigcode/starcoder", "starcoder"),
            ("deepseek-ai/deepseek-coder-7b", "deepseek"),
            ("01-ai/Yi-6B", "yi"),
            ("internlm/internlm2-7b", "internlm"),
            ("baichuan-inc/Baichuan2-7B", "baichuan"),
            ("state-spaces/mamba-2.8b", "mamba"),
            ("CohereForAI/c4ai-command-r-plus", "cohere"),
        ],
    )
    def test_detect_model_family(self, model_id, expected_family):
        """Test model family detection from model ID"""
        family = detect_model_family(model_id)
        assert family == expected_family

    def test_detect_model_family_unknown(self):
        """Test that unknown models return None"""
        family = detect_model_family("unknown-org/unknown-model")
        assert family is None

    @pytest.mark.parametrize(
        "model_id,expected_type",
        [
            ("meta-llama/Llama-3.1-8B", "LlamaForCausalLM"),
            ("mistralai/Mistral-7B-v0.1", "MistralForCausalLM"),
            ("Qwen/Qwen2-7B", "Qwen2ForCausalLM"),
        ],
    )
    def test_detect_model_type(self, model_id, expected_type):
        """Test model type detection from model ID"""
        model_type = detect_model_type(model_id)
        assert model_type == expected_type

    def test_detect_model_type_from_config(self):
        """Test model type detection from config"""
        config = {"architectures": ["CustomModelForCausalLM"]}
        model_type = detect_model_type("some-model", config)
        assert model_type == "CustomModelForCausalLM"

    @pytest.mark.parametrize(
        "model_id,expected_size",
        [
            ("meta-llama/Llama-3.1-8B", 8.0),
            ("mistralai/Mistral-7B-v0.1", 7.0),
            ("meta-llama/Meta-Llama-3.1-70B", 70.0),
            ("mistralai/Mixtral-8x7B-v0.1", 56.0),  # 8 * 7
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 1.1),
            ("facebook/opt-125m", 0.125),
        ],
    )
    def test_estimate_model_size(self, model_id, expected_size):
        """Test model size estimation from model ID"""
        size = estimate_model_size(model_id)
        assert size == pytest.approx(expected_size, rel=0.1)

    def test_get_model_info(self):
        """Test getting comprehensive model info"""
        info = get_model_info("meta-llama/Llama-3.1-8B")

        assert info["model_id"] == "meta-llama/Llama-3.1-8B"
        assert info["family"] == "llama"
        assert info["model_type"] == "LlamaForCausalLM"
        assert info["estimated_size_b"] == 8.0


class TestTokenizerDetector:
    """Tests for tokenizer detection utilities"""

    @pytest.mark.parametrize(
        "model_id,expected_tokenizer",
        [
            ("meta-llama/Llama-3.1-8B", "LlamaTokenizer"),
            ("mistralai/Mistral-7B-v0.1", "LlamaTokenizer"),
            ("Qwen/Qwen2-7B", "Qwen2Tokenizer"),
            ("tiiuae/falcon-7b", "FalconTokenizer"),
            ("google/gemma-7b", "GemmaTokenizer"),
        ],
    )
    def test_detect_tokenizer_type(self, model_id, expected_tokenizer):
        """Test tokenizer type detection"""
        tokenizer_type = detect_tokenizer_type(model_id)
        assert tokenizer_type == expected_tokenizer

    def test_detect_tokenizer_type_from_config(self):
        """Test tokenizer detection from config"""
        config = {"tokenizer_class": "CustomTokenizer"}
        tokenizer_type = detect_tokenizer_type("some-model", model_config=config)
        assert tokenizer_type == "CustomTokenizer"


class TestChatTemplateDetector:
    """Tests for chat template detection utilities"""

    @pytest.mark.parametrize(
        "model_id,expected_template",
        [
            ("meta-llama/Llama-3.1-8B", "llama3"),
            ("mistralai/Mistral-7B-v0.1", "mistral"),
            ("Qwen/Qwen2-7B", "qwen"),
        ],
    )
    def test_detect_chat_template(self, model_id, expected_template):
        """Test chat template detection"""
        template = detect_chat_template(model_id)
        assert template == expected_template

    def test_detect_chat_template_instruct_model(self):
        """Test that instruct models use built-in template"""
        # Instruct models usually have built-in templates
        template = detect_chat_template("meta-llama/Llama-3.1-8B-Instruct")
        assert template is None  # Use built-in

    def test_detect_chat_template_from_tokenizer_config(self):
        """Test that models with tokenizer chat template use built-in"""
        config = {"chat_template": "{% for message in messages %}...{% endfor %}"}
        template = detect_chat_template("some-model", tokenizer_config=config)
        assert template is None


class TestAutoConfigure:
    """Tests for auto_configure function"""

    def test_auto_configure_basic(self):
        """Test basic auto-configuration"""
        cfg = {"base_model": "meta-llama/Llama-3.1-8B"}
        result = auto_configure(cfg)

        assert result.get("model_type") == "LlamaForCausalLM"
        assert result.get("tokenizer_type") == "LlamaTokenizer"

    def test_auto_configure_preserves_existing(self):
        """Test that existing values are preserved"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "model_type": "CustomType",
        }
        result = auto_configure(cfg)

        # Should preserve user-specified value
        assert result["model_type"] == "CustomType"

    def test_auto_configure_no_base_model(self):
        """Test auto-configure without base_model"""
        cfg = {"adapter": "lora"}
        result = auto_configure(cfg)
        assert result == cfg


class TestApplySmartDefaults:
    """Tests for apply_smart_defaults function"""

    def test_apply_smart_defaults_basic(self):
        """Test basic smart defaults"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "adapter": "qlora",
        }
        result = apply_smart_defaults(cfg)

        # Should set learning rate for qlora
        assert result.get("learning_rate") == 0.0002

    def test_apply_smart_defaults_preserves_existing(self):
        """Test that existing values are preserved"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "learning_rate": 0.001,
            "micro_batch_size": 4,
        }
        result = apply_smart_defaults(cfg)

        # Should preserve user-specified values
        assert result["learning_rate"] == 0.001
        assert result["micro_batch_size"] == 4

    def test_apply_smart_defaults_lora_lr(self):
        """Test learning rate default for LoRA"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "adapter": "lora",
        }
        result = apply_smart_defaults(cfg)
        assert result.get("learning_rate") == 0.0003

    def test_apply_smart_defaults_full_finetune_lr(self):
        """Test learning rate default for full fine-tuning"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "adapter": None,
        }
        result = apply_smart_defaults(cfg)
        assert result.get("learning_rate") == 2e-5


class TestGetConfigurationRecommendations:
    """Tests for get_configuration_recommendations function"""

    def test_recommendations_gradient_checkpointing(self):
        """Test recommendation for gradient checkpointing"""
        cfg = {
            "base_model": "meta-llama/Meta-Llama-3.1-70B",
            "gradient_checkpointing": False,
        }
        recommendations = get_configuration_recommendations(cfg)

        # Should recommend gradient checkpointing for large model
        fields = [r["field"] for r in recommendations]
        assert "gradient_checkpointing" in fields

    def test_recommendations_sample_packing(self):
        """Test recommendation for sample packing"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "sample_packing": False,
        }
        recommendations = get_configuration_recommendations(cfg)

        fields = [r["field"] for r in recommendations]
        assert "sample_packing" in fields

    def test_no_recommendations_for_rl(self):
        """Test that sample packing is not recommended for RL"""
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B",
            "sample_packing": False,
            "rl": "dpo",
        }
        recommendations = get_configuration_recommendations(cfg)

        # Should NOT recommend sample packing for RL training
        fields = [r["field"] for r in recommendations]
        assert "sample_packing" not in fields


class TestHardwareDetection:
    """Tests for hardware detection (may skip if no GPU)"""

    def test_hardware_detection_imports(self):
        """Test that hardware detection modules import correctly"""
        from axolotl.utils.detection.hardware_detector import (
            detect_available_vram,
            detect_best_attention,
            detect_gpu_capabilities,
            get_gpu_count,
            suggest_batch_size,
        )

        # These should not raise errors
        get_gpu_count()
        detect_available_vram()
        detect_gpu_capabilities()
        detect_best_attention()
        suggest_batch_size()

    def test_suggest_batch_size_logic(self):
        """Test batch size suggestion logic"""
        from axolotl.utils.detection.hardware_detector import suggest_batch_size

        # Smaller model with more VRAM = larger batch
        batch_small = suggest_batch_size(
            model_size_b=7, vram_gb=40, is_quantized=True
        )

        # Larger model with less VRAM = smaller batch
        batch_large = suggest_batch_size(
            model_size_b=70, vram_gb=24, is_quantized=True
        )

        assert batch_small > batch_large
        assert 1 <= batch_small <= 32
        assert 1 <= batch_large <= 32
