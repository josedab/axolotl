"""
Auto-detection utilities for configuration simplification

Automatically detects model types, tokenizers, chat templates, and hardware capabilities.
"""

from axolotl.utils.detection.model_detector import (
    detect_model_type,
    detect_model_family,
    estimate_model_size,
)
from axolotl.utils.detection.tokenizer_detector import detect_tokenizer_type
from axolotl.utils.detection.chat_template_detector import detect_chat_template
from axolotl.utils.detection.hardware_detector import (
    detect_available_vram,
    detect_best_attention,
    detect_gpu_capabilities,
    get_gpu_count,
)
from axolotl.utils.detection.auto_configure import auto_configure

__all__ = [
    "detect_model_type",
    "detect_model_family",
    "estimate_model_size",
    "detect_tokenizer_type",
    "detect_chat_template",
    "detect_available_vram",
    "detect_best_attention",
    "detect_gpu_capabilities",
    "get_gpu_count",
    "auto_configure",
]
