"""
Hardware detection utilities for GPU capabilities and VRAM
"""

import logging
from typing import Any, Optional

LOG = logging.getLogger("axolotl.utils.detection.hardware")


def get_gpu_count() -> int:
    """
    Get the number of available GPUs.

    Returns:
        Number of available GPUs (0 if none)
    """
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        LOG.debug("PyTorch not available for GPU count detection")

    return 0


def detect_available_vram(device_id: int = 0) -> Optional[float]:
    """
    Detect available VRAM on a GPU in GB.

    Args:
        device_id: GPU device ID (default 0)

    Returns:
        Available VRAM in GB or None if not available
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None

        if device_id >= torch.cuda.device_count():
            return None

        # Get total memory for the device
        total_memory = torch.cuda.get_device_properties(device_id).total_memory
        vram_gb = total_memory / (1024 ** 3)

        LOG.debug(f"Detected {vram_gb:.1f}GB VRAM on GPU {device_id}")
        return vram_gb

    except Exception as e:
        LOG.debug(f"Failed to detect VRAM: {e}")
        return None


def detect_gpu_capabilities(device_id: int = 0) -> dict[str, Any]:
    """
    Detect GPU capabilities including compute capability and features.

    Args:
        device_id: GPU device ID (default 0)

    Returns:
        Dict with GPU capabilities
    """
    capabilities = {
        "available": False,
        "name": None,
        "vram_gb": None,
        "compute_capability": None,
        "bf16_supported": False,
        "flash_attention_supported": False,
    }

    try:
        import torch
        if not torch.cuda.is_available():
            return capabilities

        if device_id >= torch.cuda.device_count():
            return capabilities

        props = torch.cuda.get_device_properties(device_id)

        capabilities["available"] = True
        capabilities["name"] = props.name
        capabilities["vram_gb"] = props.total_memory / (1024 ** 3)
        capabilities["compute_capability"] = (props.major, props.minor)

        # BF16 requires compute capability >= 8.0 (Ampere+)
        capabilities["bf16_supported"] = props.major >= 8

        # Flash attention generally requires compute capability >= 8.0
        capabilities["flash_attention_supported"] = props.major >= 8

        LOG.debug(f"GPU capabilities: {capabilities}")
        return capabilities

    except Exception as e:
        LOG.debug(f"Failed to detect GPU capabilities: {e}")
        return capabilities


def detect_best_attention() -> str:
    """
    Detect the best attention implementation for the current hardware.

    Returns:
        Recommended attention implementation name
    """
    caps = detect_gpu_capabilities()

    if not caps["available"]:
        return "eager"

    # Flash attention is best for Ampere+ (compute capability >= 8.0)
    if caps["flash_attention_supported"]:
        # Check if flash-attn package is installed
        try:
            import flash_attn  # noqa: F401
            LOG.debug("Flash attention available and recommended")
            return "flash_attention_2"
        except ImportError:
            LOG.debug("Flash attention not installed, falling back to sdpa")
            return "sdpa"

    # SDPA is good for Volta/Turing (compute capability >= 7.0)
    compute_cap = caps["compute_capability"]
    if compute_cap and compute_cap[0] >= 7:
        return "sdpa"

    return "eager"


def suggest_batch_size(
    model_size_b: Optional[float] = None,
    vram_gb: Optional[float] = None,
    is_quantized: bool = False,
    gradient_checkpointing: bool = True,
) -> int:
    """
    Suggest an appropriate micro batch size based on model and hardware.

    Args:
        model_size_b: Model size in billions of parameters
        vram_gb: Available VRAM in GB
        is_quantized: Whether model is quantized (4-bit or 8-bit)
        gradient_checkpointing: Whether gradient checkpointing is enabled

    Returns:
        Suggested micro batch size
    """
    if vram_gb is None:
        vram_gb = detect_available_vram() or 16  # Default assumption

    if model_size_b is None:
        model_size_b = 7  # Default assumption

    # Base memory estimates (very rough)
    if is_quantized:
        # 4-bit: ~0.5GB per billion params
        model_memory = model_size_b * 0.5
    else:
        # FP16: ~2GB per billion params
        model_memory = model_size_b * 2

    # Overhead for optimizer states, gradients, activations
    overhead_factor = 0.5 if gradient_checkpointing else 1.5

    # Available memory for activations
    available_for_batch = vram_gb - model_memory
    available_for_batch *= (1 - overhead_factor)

    # Rough estimate: ~1GB per batch for 7B model
    memory_per_sample = model_size_b * 0.15

    if memory_per_sample > 0:
        suggested = max(1, int(available_for_batch / memory_per_sample))
    else:
        suggested = 2

    # Cap at reasonable values
    suggested = min(suggested, 32)
    suggested = max(suggested, 1)

    LOG.debug(
        f"Suggested batch size {suggested} for {model_size_b}B model "
        f"with {vram_gb}GB VRAM"
    )
    return suggested
