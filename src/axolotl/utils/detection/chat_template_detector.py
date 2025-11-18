"""
Chat template detection utilities
"""

import logging
from typing import Optional

LOG = logging.getLogger("axolotl.utils.detection.chat_template")

# Chat template mapping (model family -> recommended template)
CHAT_TEMPLATE_MAPPING = {
    "llama": "llama3",
    "mistral": "mistral",
    "mixtral": "mistral",
    "qwen": "qwen",
    "phi": "phi",
    "gemma": "gemma",
    "deepseek": "deepseek",
    "yi": "yi",
    "internlm": "internlm",
    "cohere": "cohere",
}

# Model ID patterns for specific templates
TEMPLATE_PATTERNS = [
    ("instruct", None),  # Use model's built-in template
    ("chat", None),  # Use model's built-in template
    ("llama-3", "llama3"),
    ("llama-2", "llama2"),
    ("mistral.*instruct", "mistral"),
    ("qwen.*chat", "qwen"),
    ("vicuna", "vicuna"),
    ("alpaca", "alpaca"),
    ("chatml", "chatml"),
]


def detect_chat_template(
    model_id: str,
    model_family: Optional[str] = None,
    tokenizer_config: Optional[dict] = None,
) -> Optional[str]:
    """
    Detect the appropriate chat template for a model.

    Args:
        model_id: Model identifier
        model_family: Pre-detected model family (optional)
        tokenizer_config: Pre-loaded tokenizer config (optional)

    Returns:
        Chat template name or None (use model's built-in)
    """
    model_lower = model_id.lower()

    # Check if model has a built-in chat template
    if tokenizer_config and tokenizer_config.get("chat_template"):
        LOG.debug(f"Model {model_id} has built-in chat template")
        return None  # Use built-in

    # Check for instruct/chat variants (usually have built-in templates)
    if "instruct" in model_lower or "chat" in model_lower:
        LOG.debug(f"Model {model_id} appears to be instruct/chat variant")
        return None  # Use built-in

    # Check specific patterns
    import re
    for pattern, template in TEMPLATE_PATTERNS:
        if template and re.search(pattern, model_lower):
            LOG.debug(f"Detected chat template '{template}' from pattern")
            return template

    # Fall back to family-based detection
    if model_family is None:
        from axolotl.utils.detection.model_detector import detect_model_family
        model_family = detect_model_family(model_id)

    if model_family and model_family in CHAT_TEMPLATE_MAPPING:
        template = CHAT_TEMPLATE_MAPPING[model_family]
        LOG.debug(f"Detected chat template '{template}' from family")
        return template

    LOG.debug(f"Could not detect chat template for {model_id}")
    return None
