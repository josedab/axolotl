"""
Model type and family detection utilities
"""

import logging
import re
from typing import Any, Optional

LOG = logging.getLogger("axolotl.utils.detection.model")

# Model family patterns (model_id regex -> family name)
MODEL_FAMILY_PATTERNS = [
    (r"llama", "llama"),
    (r"mistral", "mistral"),
    (r"mixtral", "mixtral"),
    (r"qwen", "qwen"),
    (r"falcon", "falcon"),
    (r"phi", "phi"),
    (r"gemma", "gemma"),
    (r"starcoder", "starcoder"),
    (r"codellama", "llama"),
    (r"deepseek", "deepseek"),
    (r"yi-", "yi"),
    (r"internlm", "internlm"),
    (r"baichuan", "baichuan"),
    (r"mamba", "mamba"),
    (r"cohere", "cohere"),
    (r"command", "cohere"),
]

# Model type mapping (family -> model_type for transformers)
MODEL_TYPE_MAPPING = {
    "llama": "LlamaForCausalLM",
    "mistral": "MistralForCausalLM",
    "mixtral": "MixtralForCausalLM",
    "qwen": "Qwen2ForCausalLM",
    "falcon": "FalconForCausalLM",
    "phi": "PhiForCausalLM",
    "gemma": "GemmaForCausalLM",
    "starcoder": "GPTBigCodeForCausalLM",
    "deepseek": "DeepseekV2ForCausalLM",
    "yi": "LlamaForCausalLM",  # Yi uses Llama architecture
    "internlm": "InternLM2ForCausalLM",
    "baichuan": "BaichuanForCausalLM",
    "mamba": "MambaForCausalLM",
    "cohere": "CohereForCausalLM",
}

# Size estimation patterns (parameter count in billions)
SIZE_PATTERNS = [
    (r"(\d+)[bB]", lambda m: float(m.group(1))),  # 7B, 13B, 70B
    (r"(\d+\.?\d*)[mM]", lambda m: float(m.group(1)) / 1000),  # 125M, 350M
    (r"(\d+)x(\d+)[bB]", lambda m: float(m.group(1)) * float(m.group(2))),  # 8x7B
]


def detect_model_family(model_id: str) -> Optional[str]:
    """
    Detect the model family from model ID.

    Args:
        model_id: Model identifier (e.g., "meta-llama/Llama-3.1-8B")

    Returns:
        Model family name or None if not detected
    """
    model_lower = model_id.lower()

    for pattern, family in MODEL_FAMILY_PATTERNS:
        if re.search(pattern, model_lower):
            LOG.debug(f"Detected model family '{family}' for {model_id}")
            return family

    LOG.debug(f"Could not detect model family for {model_id}")
    return None


def detect_model_type(model_id: str, model_config: Optional[dict] = None) -> Optional[str]:
    """
    Detect the model type (class name) for a model.

    Args:
        model_id: Model identifier
        model_config: Optional pre-loaded model config

    Returns:
        Model type class name or None
    """
    # First try to get from config if provided
    if model_config:
        # Check architectures field
        architectures = model_config.get("architectures", [])
        if architectures:
            model_type = architectures[0]
            LOG.debug(f"Detected model type '{model_type}' from config")
            return model_type

        # Check model_type field
        if "model_type" in model_config:
            model_type_key = model_config["model_type"]
            # Map model_type to class name
            family = model_type_key.lower()
            if family in MODEL_TYPE_MAPPING:
                return MODEL_TYPE_MAPPING[family]

    # Fall back to pattern matching
    family = detect_model_family(model_id)
    if family and family in MODEL_TYPE_MAPPING:
        return MODEL_TYPE_MAPPING[family]

    return None


def estimate_model_size(model_id: str, model_config: Optional[dict] = None) -> Optional[float]:
    """
    Estimate model size in billions of parameters.

    Args:
        model_id: Model identifier
        model_config: Optional pre-loaded model config

    Returns:
        Estimated size in billions or None
    """
    # Try to extract from model ID
    for pattern, extractor in SIZE_PATTERNS:
        match = re.search(pattern, model_id)
        if match:
            size = extractor(match)
            LOG.debug(f"Estimated model size {size}B from model ID pattern")
            return size

    # Try to calculate from config
    if model_config:
        try:
            hidden_size = model_config.get("hidden_size", 0)
            num_layers = model_config.get("num_hidden_layers", 0)
            vocab_size = model_config.get("vocab_size", 0)
            intermediate_size = model_config.get("intermediate_size", hidden_size * 4)

            if hidden_size and num_layers:
                # Rough estimation formula
                params = (
                    # Embedding
                    vocab_size * hidden_size +
                    # Attention (Q, K, V, O projections)
                    num_layers * 4 * hidden_size * hidden_size +
                    # FFN
                    num_layers * 2 * hidden_size * intermediate_size +
                    # LM head
                    vocab_size * hidden_size
                )
                size = params / 1e9
                LOG.debug(f"Estimated model size {size:.1f}B from config")
                return size
        except Exception as e:
            LOG.debug(f"Failed to estimate size from config: {e}")

    return None


def get_model_info(model_id: str) -> dict[str, Any]:
    """
    Get comprehensive model information.

    Args:
        model_id: Model identifier

    Returns:
        Dict with model family, type, and estimated size
    """
    family = detect_model_family(model_id)
    model_type = detect_model_type(model_id)
    size = estimate_model_size(model_id)

    return {
        "model_id": model_id,
        "family": family,
        "model_type": model_type,
        "estimated_size_b": size,
    }
