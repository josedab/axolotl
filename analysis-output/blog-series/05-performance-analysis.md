# Part 5: Performance Optimization Deep Dive

> **Analysis based on commit:** [`f5f21fb`](https://github.com/axolotl-ai-cloud/axolotl/tree/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71)

## What You'll Learn

- How Axolotl achieves 2-3x speedups through attention optimizations
- Sample packing implementation and when to use it
- Memory optimization strategies (gradient checkpointing, chunked loss)
- Distributed training with FSDP and DeepSpeed

## Introduction

Training LLMs is expensive. A single training run can cost thousands of dollars in GPU time. Axolotl's 60+ performance optimizations exist because a 2x speedup literally halves your training cost.

In this post, we'll examine the major optimizations, understand how they work, and learn when to use each one.

## Attention Optimizations

Attention is the bottleneck in transformer training. The standard attention algorithm is O(n²) in sequence length—double the sequence, quadruple the compute and memory.

### Flash Attention 2

Flash Attention rewrites the attention algorithm to be memory-efficient by:
1. Tiling the computation to fit in SRAM
2. Avoiding materializing the full attention matrix
3. Fusing operations to reduce memory bandwidth

**Configuration:**
```yaml
flash_attention: true
```

**How it's applied:**

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/loaders/patch_manager.py

def _apply_flash_attention_patches(self):
    if not self.cfg.flash_attention:
        return

    # Import model-specific patch
    if "llama" in self.model_type.lower():
        from axolotl.monkeypatch.llama_attn_hijack_flash import (
            replace_llama_attn_with_flash_attn
        )
        replace_llama_attn_with_flash_attn()

    elif "mistral" in self.model_type.lower():
        from axolotl.monkeypatch.mistral_attn_hijack_flash import (
            replace_mistral_attn_with_flash_attn
        )
        replace_mistral_attn_with_flash_attn()
```

The actual replacement in `llama_attn_hijack_flash.py`:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/monkeypatch/llama_attn_hijack_flash.py

from flash_attn import flash_attn_func

def flashattn_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    **kwargs
):
    # Standard QKV projection
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    # Reshape for Flash Attention
    # Flash Attention expects: (batch, seqlen, nheads, headdim)
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
    key_states = key_states.view(bsz, q_len, self.num_kv_heads, self.head_dim)
    value_states = value_states.view(bsz, q_len, self.num_kv_heads, self.head_dim)

    # Apply RoPE
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    # Flash Attention call
    attn_output = flash_attn_func(
        query_states,
        key_states,
        value_states,
        dropout_p=self.attention_dropout if self.training else 0.0,
        causal=True,
    )

    # Output projection
    attn_output = self.o_proj(attn_output)

    return attn_output

def replace_llama_attn_with_flash_attn():
    """Monkey-patch LlamaAttention with Flash Attention version."""
    import transformers.models.llama.modeling_llama as llama_module

    llama_module.LlamaAttention.forward = flashattn_forward
```

**Performance Impact:**
- 2-3x faster training
- 5-10x less memory for attention
- Enables longer sequences

### Alternative: Flex Attention

PyTorch's native Flex Attention (2.5+):

```yaml
flex_attention: true
```

Less setup required but may be slower than Flash Attention.

### Alternative: xFormers

```yaml
xformers_attention: true
```

Facebook's memory-efficient attention. Good fallback when Flash Attention isn't available.

## Sample Packing (Multipack)

Most datasets have variable-length samples. Without packing:

```
Batch 1: [sample_100_tokens][padding x 1948]  # 2048 total, 5% utilization
Batch 2: [sample_500_tokens][padding x 1548]  # 2048 total, 24% utilization
```

With packing:

```
Batch 1: [sample1][sample2][sample3][padding]  # Pack multiple samples
```

### Configuration

```yaml
sample_packing: true
pad_to_sequence_len: true
```

### Implementation

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/trainers/mixins/packing.py

class PackingMixin:
    def _get_train_sampler(self):
        if not self.args.sample_packing:
            return super()._get_train_sampler()

        # Get sequence lengths
        lengths = [len(sample["input_ids"]) for sample in self.train_dataset]

        # Create packing sampler
        return MultipackDistributedBatchSampler(
            lengths=lengths,
            batch_max_length=self.args.max_seq_length * self.args.per_device_train_batch_size,
            batch_size=self.args.per_device_train_batch_size,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            seed=self.args.seed,
        )
```

The sampler uses a bin-packing algorithm to group samples:

```python
# Conceptual bin-packing algorithm
def pack_samples(lengths, max_length):
    bins = []
    for length in sorted(lengths, reverse=True):
        # Find a bin with room
        placed = False
        for bin in bins:
            if sum(bin) + length <= max_length:
                bin.append(length)
                placed = True
                break

        # Create new bin if needed
        if not placed:
            bins.append([length])

    return bins
```

### Attention Mask for Packing

When samples are packed, we need to prevent cross-attention:

```python
# Sample 1 shouldn't attend to Sample 2
# attention_mask = [[1,1,1,0,0,0],  # Sample 1 attends to itself
#                   [1,1,1,0,0,0],
#                   [1,1,1,0,0,0],
#                   [0,0,0,1,1,1],  # Sample 2 attends to itself
#                   [0,0,0,1,1,1],
#                   [0,0,0,1,1,1]]
```

This is handled by the custom attention masks in the patched attention implementations.

### When to Use Packing

**Use when:**
- Dataset has variable-length samples
- Many short samples relative to sequence length
- Using Flash Attention (which supports the custom masks)

**Don't use when:**
- Samples are already near max length
- Using vanilla attention (mask overhead too high)
- Training preference models (DPO, KTO) - currently not fully supported

## Memory Optimizations

### Gradient Checkpointing

Instead of storing all activations for backprop, recompute them during backward pass.

```yaml
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
```

**How it works:**

```python
# Standard: Store all activations
# Memory: O(layers * hidden_size * sequence_len)

# With checkpointing: Only store checkpoints
# Memory: O(sqrt(layers) * hidden_size * sequence_len)
# Compute: ~33% overhead (recomputation)
```

**Tradeoff:** 40% less memory, 33% more compute.

### Chunked Cross-Entropy

The cross-entropy loss materializes logits for the entire vocabulary:

```python
# Standard: logits of shape (batch, seq_len, vocab_size)
# For batch=8, seq=2048, vocab=32000: 2GB just for logits!
```

Chunked cross-entropy computes loss in chunks:

```python
# Plugin configuration
plugins:
  - axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin
```

**Implementation concept:**

```python
def chunked_cross_entropy(logits, labels, chunk_size=1024):
    total_loss = 0
    for i in range(0, logits.size(1), chunk_size):
        chunk_logits = logits[:, i:i+chunk_size, :]
        chunk_labels = labels[:, i:i+chunk_size]

        # Compute loss for chunk
        loss = F.cross_entropy(
            chunk_logits.view(-1, chunk_logits.size(-1)),
            chunk_labels.view(-1),
        )
        total_loss += loss

    return total_loss / (logits.size(1) / chunk_size)
```

**Impact:** 4-8x reduction in peak memory for loss computation.

### CPU/Disk Offloading

Offload activations to CPU or disk during forward pass:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/monkeypatch/offload_cpu.py

# CPU offloading
gradient_checkpointing_kwargs:
  offload_to_cpu: true

# Disk offloading (extreme cases)
gradient_checkpointing_kwargs:
  offload_to_disk: true
  disk_offload_dir: /tmp/offload
```

## Quantization

### QLoRA (4-bit)

Load base model in 4-bit, train LoRA adapters in full precision:

```yaml
adapter: qlora
load_in_4bit: true
```

**Memory savings:**
- 7B model: 14GB → 3.5GB
- 70B model: 140GB → 35GB

### 8-bit Training

```yaml
load_in_8bit: true
```

Less aggressive quantization, better quality than 4-bit.

### QAT (Quantization-Aware Training)

Train with quantization simulation for better quantized model quality:

```yaml
qat:
  activation_dtype: nvfp4
  weight_dtype: nvfp4
  group_size: 16
```

## Distributed Training

### FSDP (Fully Sharded Data Parallel)

Shard model parameters, gradients, and optimizer states across GPUs:

```yaml
fsdp:
  - full_shard
  - auto_wrap
fsdp_config:
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_offload_params: false
  fsdp_sync_module_states: true
```

**How it works:**

1. **Forward:** All-gather parameters for current layer
2. **Compute:** Run forward pass
3. **Release:** Free gathered parameters
4. **Backward:** All-gather again, compute gradients
5. **Reduce-scatter:** Distribute gradient shards

**Memory per GPU:** `model_size / num_gpus + activations`

### FSDP v2

Improved API in PyTorch 2.4+:

```yaml
fsdp_version: 2
```

Better memory efficiency and easier configuration.

### DeepSpeed ZeRO

Alternative to FSDP with different trade-offs:

```yaml
deepspeed: deepspeed_configs/zero3_bf16.json
```

**ZeRO Stages:**

| Stage | Shards | Memory Savings |
|-------|--------|----------------|
| ZeRO-1 | Optimizer states | 4x |
| ZeRO-2 | + Gradients | 8x |
| ZeRO-3 | + Parameters | Linear in #GPUs |

**ZeRO-3 with CPU Offload:**

```json
// deepspeed_configs/zero3_bf16_cpuoffload_params.json
{
  "zero_optimization": {
    "stage": 3,
    "offload_param": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    }
  }
}
```

### Tensor Parallelism

Split model layers across GPUs:

```yaml
tensor_parallel_size: 2
```

Good for models that don't fit on one GPU even with quantization.

### Sequence Parallelism

Split sequences across GPUs for very long contexts:

```yaml
sequence_parallel_size: 2
```

Enables training with 100K+ token sequences.

## Custom CUDA Kernels

### Fused LoRA Operations

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/kernels/lora.py

# Instead of:
# h = W @ x + (A @ B @ x) * scale

# Fused kernel does:
# h = fused_lora(W, A, B, x, scale)

# Benefits:
# - Single kernel launch instead of multiple
# - Better memory access patterns
# - Reduced memory bandwidth
```

### Fused Activation Functions

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/kernels/swiglu.py

# SwiGLU activation fused with gate projection
@triton.jit
def swiglu_forward_kernel(...):
    # Fuses: gate * silu(x) into single kernel
```

## Optimization Selection Guide

### By GPU Memory

| VRAM | Optimizations |
|------|--------------|
| 8GB | QLoRA, gradient checkpointing, micro_batch=1 |
| 16GB | LoRA or QLoRA, gradient checkpointing, Flash Attention |
| 24GB | LoRA, Flash Attention, sample packing, micro_batch=2-4 |
| 40GB+ | Full fine-tuning possible, all optimizations |
| Multi-GPU | FSDP or DeepSpeed, tensor parallelism |

### By Model Size

| Model | Single GPU | Multi-GPU |
|-------|------------|-----------|
| 1-3B | LoRA + Flash Attention | Not needed |
| 7-13B | QLoRA required on <24GB | FSDP on 2+ GPUs |
| 30-70B | QLoRA + FSDP | ZeRO-3 with offload |
| 70B+ | Not feasible | ZeRO-3 + TP |

### Example Configurations

**Consumer GPU (RTX 4090, 24GB):**

```yaml
base_model: meta-llama/Llama-3.1-8B
adapter: qlora
load_in_4bit: true

flash_attention: true
sample_packing: true
gradient_checkpointing: true

micro_batch_size: 2
gradient_accumulation_steps: 8
```

**Multi-GPU Server (4x A100 80GB):**

```yaml
base_model: meta-llama/Llama-3.1-70B
adapter: lora

fsdp:
  - full_shard
  - auto_wrap
fsdp_config:
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer

flash_attention: true
sample_packing: true

micro_batch_size: 4
gradient_accumulation_steps: 4
```

**Maximum Memory Efficiency:**

```yaml
base_model: meta-llama/Llama-3.1-8B
adapter: qlora
load_in_4bit: true

flash_attention: true
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

plugins:
  - axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin

micro_batch_size: 1
gradient_accumulation_steps: 16
```

## Benchmarking Your Setup

Axolotl doesn't have built-in benchmarking, but you can measure:

```python
# Add to your config for timing
import time

class TimingCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_train_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.start_time
        samples_per_second = state.num_train_epochs * len(trainer.train_dataset) / elapsed
        print(f"Training: {samples_per_second:.2f} samples/second")
```

## Key Takeaways

1. **Flash Attention is the biggest single optimization** - 2-3x speedup, always enable it

2. **Sample packing boosts throughput** - Especially for datasets with short samples

3. **Gradient checkpointing trades compute for memory** - Essential for fitting larger models

4. **QLoRA enables training large models on small GPUs** - 7B on 8GB, 70B on 24GB

5. **FSDP and DeepSpeed scale to multiple GPUs** - Near-linear scaling with proper config

6. **Combine optimizations strategically** - Flash Attention + packing + checkpointing is common

7. **Profile before optimizing** - Identify your actual bottleneck

## Next Steps

In Part 6, we'll wrap up with production considerations - security, observability, and a look at improvement opportunities through RFCs.

---

*Continue to [Part 6: Production Considerations and Future Directions](./06-production-future.md)*
