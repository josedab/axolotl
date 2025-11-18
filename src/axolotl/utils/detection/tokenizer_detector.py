"""
Tokenizer type detection utilities
"""

import logging
from typing import Optional

LOG = logging.getLogger("axolotl.utils.detection.tokenizer")

# Tokenizer type mapping (model family -> tokenizer type)
TOKENIZER_TYPE_MAPPING = {
    "llama": "LlamaTokenizer",
    "mistral": "LlamaTokenizer",  # Mistral uses Llama tokenizer
    "mixtral": "LlamaTokenizer",
    "qwen": "Qwen2Tokenizer",
    "falcon": "FalconTokenizer",
    "phi": "CodeGenTokenizer",
    "gemma": "GemmaTokenizer",
    "starcoder": "GPT2Tokenizer",
    "deepseek": "LlamaTokenizer",
    "yi": "LlamaTokenizer",
    "internlm": "InternLMTokenizer",
    "baichuan": "BaichuanTokenizer",
    "mamba": "GPTNeoXTokenizerFast",
    "cohere": "CohereTokenizer",
}


def detect_tokenizer_type(
    model_id: str,
    model_family: Optional[str] = None,
    model_config: Optional[dict] = None,
) -> Optional[str]:
    """
    Detect the appropriate tokenizer type for a model.

    Args:
        model_id: Model identifier
        model_family: Pre-detected model family (optional)
        model_config: Pre-loaded model config (optional)

    Returns:
        Tokenizer type class name or None
    """
    # Try to get from config first
    if model_config:
        tokenizer_class = model_config.get("tokenizer_class")
        if tokenizer_class:
            LOG.debug(f"Detected tokenizer type '{tokenizer_class}' from config")
            return tokenizer_class

    # Import model detector if family not provided
    if model_family is None:
        from axolotl.utils.detection.model_detector import detect_model_family
        model_family = detect_model_family(model_id)

    if model_family and model_family in TOKENIZER_TYPE_MAPPING:
        tokenizer_type = TOKENIZER_TYPE_MAPPING[model_family]
        LOG.debug(f"Detected tokenizer type '{tokenizer_type}' from family '{model_family}'")
        return tokenizer_type

    LOG.debug(f"Could not detect tokenizer type for {model_id}")
    return None
