"""
Auto-configuration utilities

Automatically configures settings based on model and hardware detection.
"""

import logging
from typing import Any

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
    suggest_batch_size,
)

LOG = logging.getLogger("axolotl.utils.detection.auto_configure")


def auto_configure(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Automatically configure settings based on model and hardware detection.

    This function fills in reasonable defaults for settings that weren't
    explicitly specified by the user.

    Args:
        cfg: Configuration dictionary

    Returns:
        Updated configuration dictionary
    """
    model_id = cfg.get("base_model")
    if not model_id:
        return cfg

    # Detect model family
    model_family = detect_model_family(model_id)

    # Auto-detect model_type if not specified
    if not cfg.get("model_type"):
        model_type = detect_model_type(model_id)
        if model_type:
            cfg["model_type"] = model_type
            LOG.info(f"Auto-detected model_type: {model_type}")

    # Auto-detect tokenizer_type if not specified
    if not cfg.get("tokenizer_type"):
        tokenizer_type = detect_tokenizer_type(model_id, model_family)
        if tokenizer_type:
            cfg["tokenizer_type"] = tokenizer_type
            LOG.info(f"Auto-detected tokenizer_type: {tokenizer_type}")

    # Auto-detect chat_template if not specified and using chat data
    if not cfg.get("chat_template"):
        chat_template = detect_chat_template(model_id, model_family)
        if chat_template:
            cfg["chat_template"] = chat_template
            LOG.info(f"Auto-detected chat_template: {chat_template}")

    return cfg


def apply_smart_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Apply smart defaults based on model size and hardware capabilities.

    Args:
        cfg: Configuration dictionary

    Returns:
        Updated configuration dictionary
    """
    model_id = cfg.get("base_model", "")
    model_size = estimate_model_size(model_id)
    vram = detect_available_vram()
    gpu_caps = detect_gpu_capabilities()

    # Check if quantized
    is_quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)

    # Auto-select attention implementation
    if cfg.get("flash_attention") is None and not cfg.get("sdp_attention"):
        attention = detect_best_attention()
        if attention == "flash_attention_2":
            cfg["flash_attention"] = True
            LOG.info("Auto-enabled flash_attention based on hardware")
        elif attention == "sdpa":
            cfg["sdp_attention"] = True
            LOG.info("Auto-enabled sdp_attention based on hardware")

    # Auto-select precision
    if cfg.get("bf16") == "auto" or (cfg.get("bf16") is None and cfg.get("fp16") is None):
        if gpu_caps.get("bf16_supported", False):
            cfg["bf16"] = True
            cfg["fp16"] = False
            LOG.info("Auto-selected bf16 precision based on hardware")
        else:
            cfg["bf16"] = False
            cfg["fp16"] = True
            LOG.info("Auto-selected fp16 precision (bf16 not supported)")

    # Suggest batch size if not specified
    if cfg.get("micro_batch_size") is None:
        batch_size = suggest_batch_size(
            model_size_b=model_size,
            vram_gb=vram,
            is_quantized=is_quantized,
            gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        )
        cfg["micro_batch_size"] = batch_size
        LOG.info(f"Auto-suggested micro_batch_size: {batch_size}")

    # Set gradient accumulation to achieve reasonable effective batch
    if cfg.get("gradient_accumulation_steps") is None:
        micro_batch = cfg.get("micro_batch_size", 2)
        target_effective = 32
        grad_accum = max(1, target_effective // micro_batch)
        cfg["gradient_accumulation_steps"] = grad_accum
        LOG.info(f"Auto-set gradient_accumulation_steps: {grad_accum}")

    # Set learning rate based on training method if not specified
    if cfg.get("learning_rate") is None:
        adapter = cfg.get("adapter")
        if adapter == "qlora":
            cfg["learning_rate"] = 0.0002
        elif adapter == "lora":
            cfg["learning_rate"] = 0.0003
        else:
            cfg["learning_rate"] = 2e-5
        LOG.info(f"Auto-set learning_rate: {cfg['learning_rate']}")

    return cfg


def get_configuration_recommendations(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Get recommendations for configuration improvements.

    Args:
        cfg: Current configuration dictionary

    Returns:
        List of recommendation dicts with 'field', 'current', 'recommended', 'reason'
    """
    recommendations = []
    model_id = cfg.get("base_model", "")
    model_size = estimate_model_size(model_id)
    vram = detect_available_vram()
    gpu_caps = detect_gpu_capabilities()

    # Check flash attention
    if not cfg.get("flash_attention") and gpu_caps.get("flash_attention_supported"):
        recommendations.append({
            "field": "flash_attention",
            "current": cfg.get("flash_attention"),
            "recommended": True,
            "reason": "Your GPU supports flash attention for faster training",
        })

    # Check bf16
    if not cfg.get("bf16") and gpu_caps.get("bf16_supported"):
        recommendations.append({
            "field": "bf16",
            "current": cfg.get("bf16"),
            "recommended": True,
            "reason": "Your GPU supports bf16 for better training stability",
        })

    # Check gradient checkpointing for large models
    if model_size and model_size > 7 and not cfg.get("gradient_checkpointing"):
        recommendations.append({
            "field": "gradient_checkpointing",
            "current": cfg.get("gradient_checkpointing"),
            "recommended": True,
            "reason": f"Recommended for {model_size}B parameter model to reduce VRAM usage",
        })

    # Check sample packing
    if not cfg.get("sample_packing") and not cfg.get("rl"):
        recommendations.append({
            "field": "sample_packing",
            "current": cfg.get("sample_packing"),
            "recommended": True,
            "reason": "Sample packing improves training efficiency",
        })

    return recommendations
