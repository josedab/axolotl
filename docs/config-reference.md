# Configuration Reference

This document provides a complete reference for all Axolotl configuration options.

---

## AxolotlInput Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `strict` | `bool | None` | `False` |  | Allow overwrite yml config using from cli |
| `resume_from_checkpoint` | `str | None` | `None` |  | Resume from a specific checkpoint dir |
| `auto_resume_from_checkpoints` | `bool | None` | `None` |  | If resume_from_checkpoint isn't set and you simply want it to start where it left off. Be careful with this being turned on between different models. |
| `resize_token_embeddings_to_32x` | `bool | None` | `None` |  | Resize the model embeddings when new tokens are added to multiples of 32. This is reported to improve training speed on some models |
| `mean_resizing_embeddings` | `bool | None` | `False` |  |  |
| `shrink_embeddings` | `bool | None` | `None` |  | Whether to shrink the embeddings to len(tokenizer). By default, we won't shrink. |
| `embeddings_skip_upcast` | `bool | None` | `None` |  | Don't upcast the embeddings to float32 when using PEFT. Useful for low-VRAM GPUs |
| `reinit_weights` | `bool | None` | `None` |  | Reinitialize model weights randomly instead of loading pretrained weights |
| `trainer_cls` | `str | None` | `None` |  | module to custom trainer class to use for training |
| `rl` | `RLType | None` | `None` |  | Use RL training: 'dpo', 'ipo', 'kto', 'simpo', 'orpo', 'grpo' |
| `trl` | `TRLConfig | None` | `factory` |  |  |
| `vllm` | `VllmConfig | None` | `factory` |  |  |
| `qat` | `QATConfig | None` | `None` |  |  |
| `quantization` | `PTQConfig | None` | `None` |  |  |
| `reward_model` | `bool | None` | `None` |  | Reward modelling: `True` or `False` |
| `dynamic_checkpoint` | `DynamicCheckpointConfig | None` | `None` |  | Configuration for dynamic checkpointing (trigger by file or signal). Set 'enabled: true' to activate this feature. |
| `process_reward_model` | `bool | None` | `None` |  | Process reward modelling: `True` or `False` |
| `center_rewards_coefficient` | `float | None` | `None` |  | Coefficient to incentivize the reward model to output mean-zero rewards (proposed by https://huggingface.co/papers/2312.09244, Eq. 2). Recommended value: `0.01`. |
| `num_labels` | `int | None` | `None` |  |  |
| `dpo_use_weighting` | `bool | None` | `None` |  | Whether to perform weighting in DPO trainer |
| `dpo_use_logits_to_keep` | `bool | None` | `None` |  |  |
| `dpo_label_smoothing` | `float | None` | `None` |  |  |
| `dpo_norm_loss` | `bool | None` | `None` |  |  |
| `dpo_padding_free` | `bool | None` | `None` |  |  |
| `dpo_generate_during_eval` | `bool | None` | `None` |  |  |
| `datasets` | `list[SFTDataset | DPODataset | KTODataset | StepwiseSupervisedDataset] | None` | `None` |  | A list of one or more datasets to finetune the model with |
| `test_datasets` | `list[SFTDataset | DPODataset | KTODataset | StepwiseSupervisedDataset] | None` | `None` |  | A list of one or more datasets to eval the model with. You can use either test_datasets, or val_set_size, but not both. |
| `shuffle_merged_datasets` | `bool | None` | `True` |  | If false, the datasets will not be shuffled and will keep their original order in `datasets`. The same applies to the `test_datasets` option and the `pretraining_dataset` option. Default is true. |
| `shuffle_before_merging_datasets` | `bool | None` | `False` |  | If true, each dataset in `datasets` will be shuffled before merging. This allows curriculum learning strategies to be applied at the dataset level. Default is false. |
| `dataset_prepared_path` | `str | None` | `None` |  | Axolotl attempts to save the dataset as an arrow after packing the data together so subsequent training attempts load faster, relative path |
| `dataset_shard_num` | `int | None` | `None` |  | Num shards for whole dataset |
| `dataset_shard_idx` | `int | None` | `None` |  | Index of shard to use for whole dataset |
| `skip_prepare_dataset` | `bool | None` | `False` |  |  |
| `num_dataset_shards_to_save` | `int | None` | `None` |  | Number of shards to save the prepared dataset |
| `pretraining_dataset` | `list[PretrainingDataset | SFTDataset] | None` | `None` |  | Set to HF dataset for type: 'completion' for streaming instead of pre-tokenize |
| `dataset_processes` | `int | None` | `None` |  | **DEPRECATED** The maximum number of processes to use while preprocessing your input dataset. This defaults to `os.cpu_count()` if not set. For Runpod VMs, it will default to number of vCPUs via RUNPOD_CPU_COUNT. |
| `dataset_num_proc` | `int | None` | `None` |  | The maximum number of processes to use while preprocessing your input dataset. This defaults to `os.cpu_count()` if not set. For Runpod VMs, it will default to number of vCPUs via RUNPOD_CPU_COUNT. |
| `dataset_exact_deduplication` | `bool | None` | `None` |  | Deduplicates datasets and test_datasets with identical entries |
| `dataset_keep_in_memory` | `bool | None` | `None` |  | Keep dataset in memory while preprocessing. Only needed if cached dataset is taking too much storage |
| `dataloader_pin_memory` | `bool | None` | `None` |  |  |
| `dataloader_num_workers` | `int | None` | `None` |  |  |
| `dataloader_prefetch_factor` | `int | None` | `None` |  |  |
| `dataloader_drop_last` | `bool | None` | `None` |  |  |
| `accelerator_config` | `dict[str, Any] | None` | `None` |  |  |
| `remove_unused_columns` | `bool | None` | `None` |  |  |
| `push_dataset_to_hub` | `str | None` | `None` |  | Push prepared dataset to hub - repo_org/repo_name |
| `hf_use_auth_token` | `bool | None` | `None` |  | Whether to use hf `use_auth_token` for loading datasets. Useful for fetching private datasets. Required to be true when used in combination with `push_dataset_to_hub` |
| `device` | `Any | None` | `None` |  |  |
| `device_map` | `Any | None` | `None` |  | Passed through to transformers when loading the model when launched without accelerate. Use `sequential` when training w/ model parallelism to limit memory |
| `world_size` | `int | None` | `None` |  |  |
| `local_rank` | `int | None` | `None` |  | Don't mess with this, it's here for accelerate and torchrun |
| `ddp` | `bool | None` | `None` |  |  |
| `seed` | `int | None` | `None` |  | Seed for reproducibility |
| `ddp_timeout` | `int | None` | `None` |  | Advanced DDP Arguments - timeout |
| `ddp_bucket_cap_mb` | `int | None` | `None` |  | Advanced DDP Arguments - bucket cap in MB |
| `ddp_broadcast_buffers` | `bool | None` | `None` |  | Advanced DDP Arguments - broadcast buffers |
| `ddp_find_unused_parameters` | `bool | None` | `None` |  |  |
| `eval_table_size` | `int | None` | `None` |  | Approximate number of predictions sent to wandb depending on batch size. Enabled above 0. Default is 0 |
| `eval_max_new_tokens` | `int | None` | `None` |  | Total number of tokens generated for predictions sent to wandb. Default is 128 |
| `do_causal_lm_eval` | `bool | None` | `None` |  | Whether to run causal language model evaluation for metrics in `eval_causal_lm_metrics` |
| `eval_causal_lm_metrics` | `list[str] | None` | `None` |  | HF evaluate metrics used during evaluation. Default is ['sacrebleu', 'comet', 'ter', 'chrf', 'perplexity'] |
| `do_bench_eval` | `bool | None` | `None` |  |  |
| `bench_dataset` | `str | None` | `None` |  |  |
| `bench_split` | `str | None` | `None` |  |  |
| `metric_for_best_model` | `str | None` | `None` |  |  |
| `greater_is_better` | `bool | None` | `None` |  |  |
| `loss_watchdog_threshold` | `float | None` | `None` |  | High loss value, indicating the learning has broken down (a good estimate is ~2 times the loss at the start of training) |
| `loss_watchdog_patience` | `int | None` | `None` |  | Number of high-loss steps in a row before the trainer aborts (default: 3) |
| `gc_steps` | `int | None` | `None` |  | Run garbage collection every `gc_steps` steps. -1 will run on epoch end and before evaluations. Default is 0 (disabled). |
| `bf16` | `Literal['auto'] | bool | None` | `"auto"` |  | Use CUDA bf16. bool or 'full' for `bf16_full_eval`, or 'auto' for automatic detection. require >=ampere |
| `fp16` | `bool | None` | `None` |  | Use CUDA fp16 |
| `fp8` | `bool | None` | `None` |  | Enable FP8 mixed precision training using TorchAO. Best used in combination with torch.compile. |
| `fp8_enable_fsdp_float8_all_gather` | `bool | None` | `None` |  | Enable FSDP float8 all-gather optimization for FP8 training. Can improve training speed by 10-15% when FSDP is enabled. |
| `bfloat16` | `bool | None` | `None` |  | No AMP (automatic mixed precision) - require >=ampere |
| `float16` | `bool | None` | `None` |  | No AMP (automatic mixed precision) |
| `tf32` | `bool | None` | `None` |  | Use CUDA tf32 - require >=ampere |
| `float32` | `bool | None` | `None` |  |  |
| `gradient_checkpointing` | `Literal['offload', 'offload_disk'] | bool | None` | `False` |  | Whether to use gradient checkpointing. Available options are: true, false, 'offload', 'offload_disk'. https://huggingface.co/docs/transformers/v4.18.0/en/performance#gradient-checkpointing |
| `gradient_checkpointing_kwargs` | `dict[str, Any] | None` | `None` |  | Additional kwargs to pass to the trainer for gradient checkpointing |
| `activation_offloading` | `Literal['legacy', 'disk'] | bool | None` | `False` |  | Whether to offload activations. Available options are: true, false, 'legacy', 'disk'. |
| `unfrozen_parameters` | `list[str] | None` | `None` |  |  |
| `sequence_len` | `int` | `512` |  | The maximum length of an input to train with, this should typically be less than 2048 as most models have a token/context limit of 2048 |
| `excess_length_strategy` | `Literal['drop', 'truncate'] | None` | `None` |  | What to do when a tokenized row exceeds sequence_len. 'drop' removes the row; 'truncate' slices tensors to sequence_len. Defaults to 'drop' for backward compatibility. |
| `eval_sequence_len` | `int | None` | `None` |  | The maximum length of an input for evaluation. If not specified, defaults to sequence_len |
| `min_sample_len` | `int | None` | `None` |  |  |
| `max_prompt_len` | `int | None` | `None` |  | maximum prompt length for RL training |
| `sample_packing` | `bool | None` | `None` |  | Use efficient multi-packing with block diagonal attention and per sequence position_ids. Recommend set to 'true' |
| `sample_packing_group_size` | `int | None` | `100000` |  | The number of samples packed at a time. Increasing the following values helps with packing, but usually only slightly (<%1.) |
| `sample_packing_bin_size` | `int | None` | `200` |  | The number of samples which can be packed into one sequence. Increase if using a large sequence_len with many short samples. |
| `sample_packing_sequentially` | `bool | None` | `None` |  | Whether to pack samples sequentially |
| `sample_packing_mp_start_method` | `str | None` | `None` |  | The multiprocessing start method to use for packing. Should be 'fork', 'spawn' or 'forkserver' |
| `eval_sample_packing` | `bool | None` | `None` |  | Set to 'false' if getting errors during eval with sample_packing on |
| `pad_to_sequence_len` | `bool | None` | `None` |  | Pad inputs so each step uses constant sized buffers. This will reduce memory fragmentation and may prevent OOMs, by re-using memory more efficiently. Defaults to True if `sample_packing` enabled |
| `curriculum_sampling` | `bool | None` | `None` |  | Whether to use sequential sampling for curriculum learning |
| `multipack_real_batches` | `bool | None` | `None` |  |  |
| `batch_flattening` | `Literal['auto'] | bool | None` | `None` |  | Use batch flattening for speedups when not using sample_packing |
| `use_pose` | `bool | None` | `None` |  |  |
| `pose_split_on_token_ids` | `list[int] | None` | `None` |  |  |
| `pose_max_context_len` | `int | None` | `None` |  |  |
| `pose_num_chunks` | `int | None` | `None` |  |  |
| `pretrain_multipack_buffer_size` | `int | None` | `None` |  | **DEPRECATED**  |
| `pretrain_multipack_attn` | `bool | None` | `True` |  | whether to prevent cross attention for packed sequences during pretraining |
| `pretraining_sample_concatenation` | `bool | None` | `None` |  | whether to concatenate samples during pretraining |
| `streaming` | `bool | None` | `None` |  | Use streaming mode for loading datasets |
| `streaming_multipack_buffer_size` | `int | None` | `10000` |  | Buffer size for multipack streaming datasets |
| `xformers_attention` | `bool | None` | `None` |  | Whether to use xformers attention patch https://github.com/facebookresearch/xformers |
| `sdp_attention` | `bool | None` | `None` |  | Whether to use scaled-dot-product attention https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html |
| `s2_attention` | `bool | None` | `None` |  | Shifted-sparse attention (only llama) - https://arxiv.org/pdf/2309.12307.pdf |
| `flex_attention` | `bool | None` | `None` |  |  |
| `flex_attn_compile_kwargs` | `dict[str, Any] | None` | `None` |  |  |
| `flash_attention` | `bool | None` | `None` |  | Whether to use flash attention patch https://github.com/Dao-AILab/flash-attention |
| `flash_attn_cross_entropy` | `bool | None` | `None` |  | Whether to use flash-attention cross entropy implementation - advanced use only |
| `flash_attn_rms_norm` | `bool | None` | `None` |  | Whether to use flash-attention rms norm implementation - advanced use only |
| `flash_attn_fuse_mlp` | `bool | None` | `None` |  | Whether to fuse part of the MLP into a single operation |
| `flash_optimum` | `bool | None` | `None` |  | Whether to use bettertransformers |
| `eager_attention` | `bool | None` | `None` |  |  |
| `attn_implementation` | `str | None` | `None` |  | Specify a custom attention implementation, used mostly for kernels. |
| `unsloth_cross_entropy_loss` | `bool | None` | `None` |  |  |
| `unsloth_lora_mlp` | `bool | None` | `None` |  |  |
| `unsloth_lora_qkv` | `bool | None` | `None` |  |  |
| `unsloth_lora_o` | `bool | None` | `None` |  |  |
| `unsloth_rms_norm` | `bool | None` | `None` |  |  |
| `unsloth_rope` | `bool | None` | `None` |  |  |
| `lora_mlp_kernel` | `bool | None` | `None` |  | Apply custom LoRA autograd functions and activation function Triton kernels for speed and memory savings. See: https://docs.axolotl.ai/docs/lora_optims.html |
| `lora_qkv_kernel` | `bool | None` | `None` |  | Apply custom LoRA autograd functions and activation function Triton kernels for speed and memory savings. See: https://docs.axolotl.ai/docs/lora_optims.html |
| `lora_o_kernel` | `bool | None` | `None` |  | Apply custom LoRA autograd functions and activation function Triton kernels for speed and memory savings. See: https://docs.axolotl.ai/docs/lora_optims.html |
| `chunked_cross_entropy` | `bool | None` | `None` |  | Whether to use chunked cross entropy loss for memory efficiency |
| `chunked_cross_entropy_num_chunks` | `int | None` | `None` |  | Number of chunks to use for chunked cross entropy loss |
| `tiled_mlp` | `bool | None` | `None` |  | Whether to use ALST tiled mlp for memory efficient long context |
| `tiled_mlp_num_shards` | `int | None` | `None` |  | Number of shards to use for ALST tiled mlp. If unset, it will be set based on seqlen/hidden_size |
| `tiled_mlp_use_original_mlp` | `bool | None` | `True` |  | Whether to use original mlp for ALST tiled mlp. Otherwise uses a generic MLP based on llama. |
| `llama4_linearized_experts` | `bool | None` | `None` |  |  |
| `deepspeed` | `str | dict[str, Any] | None` | `None` |  | Deepspeed config path. e.g., deepspeed_configs/zero3.json |
| `deepcompile` | `bool | None` | `None` |  | Whether to use deepcompile for faster training with deepspeed |
| `fsdp` | `list[str] | None` | `None` |  | **DEPRECATED** FSDP configuration |
| `fsdp_config` | `FSDPConfig | None` | `None` |  | FSDP configuration options |
| `fsdp_version` | `int | None` | `None` |  | FSDP version |
| `fsdp_final_state_dict_type` | `Literal['FULL_STATE_DICT', 'LOCAL_STATE_DICT', 'SHARDED_STATE_DICT'] | None` | `None` |  | **DEPRECATED**  |
| `val_set_size` | `float | None` | `0.0` |  | How much of the dataset to set aside as evaluation. 1 = 100%, 0.50 = 50%, etc. 0 for no eval. |
| `dp_shard_size` | `int | None` | `None` |  | Number of devices to shard across. If not set, will use all available devices. |
| `dp_replicate_size` | `int | None` | `None` |  | Number of devices to replicate across. |
| `sequence_parallel_degree` | `int | None` | `None` |  | Deprecated: use `context_parallel_size` instead |
| `context_parallel_size` | `int | None` | `None` |  | Set to a divisor of the number of GPUs available to split sequences into chunks of equal size. Use in long context training to prevent OOM when sequences cannot fit into a single GPU's VRAM. E.g., if 4 GPUs are available, set this value to 2 to split each sequence into two equal-sized subsequences, or set to 4 to split into four equal-sized subsequences. See https://docs.axolotl.ai/docs/sequence_parallelism.html for more details. |
| `heads_k_stride` | `int | None` | `None` |  | Optional; strides across the key dimension. Larger values use more memory but should make training faster. Must evenly divide the number of KV heads in your model. |
| `ring_attn_func` | `RingAttnFunc | None` | `None` |  | One of 'varlen_llama3', 'batch_ring', 'batch_zigzag', 'batch_stripe'. Defaults to 'varlen_llama3' in the sample packing case, and 'batch_ring' in the non-sample packing case. |
| `tensor_parallel_size` | `int | None` | `None` |  | Number of tensor parallel processes in TP group. Only supported with DeepSpeed AutoTP. |
| `special_tokens` | `SpecialTokensConfig | None` | `None` |  | Add or change special tokens. If you add tokens here, you don't need to add them to the `tokens` list. |
| `tokens` | `list[str] | None` | `None` |  | Add extra tokens to the tokenizer |
| `added_tokens_overrides` | `dict[int, str] | None` | `None` |  | Mapping token_id to new_token_string to override reserved added_tokens in the tokenizer. Only works for tokens that are not part of the base vocab (aka are added_tokens). Can be checked if they exist in tokenizer.json added_tokens. |
| `torch_compile` | `Literal['auto'] | bool | None` | `None` |  | Whether to use torch.compile and which backend to use. setting to `auto` will enable torch compile when torch>=2.6.0 |
| `torch_compile_backend` | `str | None` | `None` |  | Backend to use for torch.compile |
| `torch_compile_mode` | `Literal['default', 'reduce-overhead', 'max-autotune'] | None` | `None` |  |  |
| `max_steps` | `int | None` | `None` |  | Maximum number of iterations to train for. It precedes num_epochs which means that if both are set, num_epochs will not be guaranteed. e.g., when 1 epoch is 1000 steps => `num_epochs: 2` and `max_steps: 100` will train for 100 steps |
| `warmup_steps` | `int | None` | `None` |  | Number of warmup steps. Cannot use with warmup_ratio |
| `warmup_ratio` | `float | None` | `None` |  | Warmup ratio. Cannot use with warmup_steps |
| `eval_steps` | `int | float | None` | `None` |  | Leave empty to eval at each epoch, integer for every N steps. float for fraction of total steps |
| `evals_per_epoch` | `int | None` | `None` |  | Number of times per epoch to run evals, mutually exclusive with eval_steps |
| `eval_strategy` | `str | None` | `None` |  | Set to `no` to skip evaluation, `epoch` at end of each epoch, leave empty to infer from `eval_steps` |
| `save_steps` | `int | float | None` | `None` |  | Leave empty to save at each epoch, integer for every N steps. float for fraction of total steps |
| `saves_per_epoch` | `int | None` | `None` |  | Number of times per epoch to save a checkpoint, mutually exclusive with save_steps |
| `save_strategy` | `str | None` | `None` |  | Set to `no` to skip checkpoint saves, `epoch` at end of each epoch, `best` when better result is achieved, leave empty to infer from `save_steps` |
| `save_total_limit` | `int | None` | `None` |  | Checkpoints saved at a time |
| `save_first_step` | `bool | None` | `None` |  | Whether to checkpoint a model after the first step of training. Defaults to False. |
| `logging_steps` | `int | None` | `None` |  | Logging frequency |
| `early_stopping_patience` | `int | None` | `None` |  | Stop training after this many evaluation losses have increased in a row. https://huggingface.co/transformers/v4.2.2/_modules/transformers/trainer_callback.html#EarlyStoppingCallback |
| `load_best_model_at_end` | `bool | None` | `False` |  |  |
| `save_only_model` | `bool | None` | `False` |  | Save only the model weights, skipping the optimizer. Using this means you can't resume from checkpoints. |
| `use_tensorboard` | `bool | None` | `None` |  | Use tensorboard for logging |
| `profiler_steps` | `int | None` | `None` |  | Enable the pytorch profiler to capture the first N steps of training to the output_dir. see https://pytorch.org/blog/understanding-gpu-memory-1/ for more information. Snapshots can be visualized @ https://pytorch.org/memory_viz |
| `profiler_steps_start` | `int | None` | `0` |  | Which step to start the profiler at. Useful for only capturing a few steps mid-run. |
| `include_tokens_per_second` | `bool | None` | `None` |  | bool of whether to report tokens per second at the end of training. This is not supported with pre-training datasets. |
| `include_tkps` | `bool | None` | `True` |  | bool of whether to report tokens per second per-gpu during training by measuring throughput of non-padding tokens. |
| `neftune_noise_alpha` | `float | None` | `None` |  | NEFT https://arxiv.org/abs/2310.05914, set this to a number (paper default is 5) to add noise to embeddings. Currently only supported on Llama and Mistral |
| `orpo_alpha` | `float | None` | `None` |  | Parameter controlling the relative ratio loss weight in the ORPO loss. Passed to `beta` in `ORPOConfig` due to trl mapping. |
| `rpo_alpha` | `float | None` | `None` |  | Weighting of NLL term in loss from RPO paper |
| `simpo_gamma` | `float | None` | `None` |  | Target reward margin for the SimPO loss |
| `cpo_alpha` | `float | None` | `None` |  | Weight of the BC regularizer |
| `kto_desirable_weight` | `float | None` | `None` |  | Factor for desirable loss term in KTO loss |
| `kto_undesirable_weight` | `float | None` | `None` |  | Factor for undesirable loss term in KTO loss |
| `rl_beta` | `float | None` | `None` |  | The beta parameter for the RL training |
| `max_memory` | `dict[int | Literal['cpu', 'disk'], int | str] | None` | `None` |  | Defines the max memory usage per gpu on the system. Passed through to transformers when loading the model. |
| `gpu_memory_limit` | `int | str | None` | `None` |  | Limit the memory for all available GPUs to this amount (if an integer, expressed in gigabytes); default: unset |
| `low_cpu_mem_usage` | `bool | None` | `None` |  | Whether to use low_cpu_mem_usage |
| `chat_template` | `ChatTemplate | str | None` | `None` |  | The name of the chat template to use for training, following values are supported: tokenizer_default: Uses the chat template that is available in the tokenizer_config.json. If the chat template is not available in the tokenizer, it will raise an error. This is the default value. alpaca/inst/chatml/gemma/cohere/llama3/phi_3/deepseek_v2/jamba: These chat templates are available in the axolotl codebase at src/axolotl/utils/chat_templates.py. tokenizer_default_fallback_*: where * is the name of the chat template to fallback to. E.g. tokenizer_default_fallback_chatml. This is useful when the chat template is not available in the tokenizer. jinja: Uses a custom jinja template for the chat template. The custom jinja template should be provided in the chat_template_jinja field. The selected chat template will be saved to the tokenizer_config.json for easier inferencing |
| `chat_template_jinja` | `str | None` | `None` |  | Custom jinja template or path to jinja file for chat template. This will be only used if chat_template is set to `jinja` or `null` (in which case chat_template is automatically set to `jinja`). Default is null. |
| `chat_template_kwargs` | `dict[str, Any] | None` | `None` |  | Additional kwargs to pass to the chat template. This is useful for customizing the chat template. For example, you can pass `thinking=False` to add a generation prompt to the chat template. |
| `eot_tokens` | `list[str] | None` | `None` |  | Custom EOT (End-of-Turn) tokens to mask/unmask during training. These tokens mark the boundaries between conversation turns. For example: ['/INST', '</s>', '[/SYSTEM_PROMPT]']. If not specified, defaults to just the model's eos_token. This is useful for templates that use multiple delimiter tokens. |
| `default_system_message` | `str | None` | `None` |  | Changes the default system message. Currently only supports chatml. |
| `fix_untrained_tokens` | `int | list[int] | None` | `None` |  | Token index or indices to adjust embedding weights to the mean of the other tokens. This is useful when the model has untrained embeddings. |
| `is_preprocess` | `bool | None` | `None` |  |  |
| `preprocess_iterable` | `bool | None` | `None` |  |  |
| `total_num_tokens` | `int | None` | `None` |  | Total number of tokens - internal use |
| `total_supervised_tokens` | `int | None` | `None` |  |  |
| `sample_packing_eff_est` | `float | None` | `None` |  | You can set these packing optimizations AFTER starting a training at least once. The trainer will provide recommended values for these values. |
| `axolotl_config_path` | `str | None` | `None` |  |  |
| `is_falcon_derived_model` | `bool | None` | `None` |  | Internal use only - Used to identify which the model is based on |
| `is_llama_derived_model` | `bool | None` | `None` |  | Internal use only - Used to identify which the model is based on |
| `is_mistral_derived_model` | `bool | None` | `None` |  | Internal use only - Used to identify which the model is based on. Please note that if you set this to true, `padding_side` will be set to 'left' by default |
| `is_qwen_derived_model` | `bool | None` | `None` |  | Internal use only - Used to identify which the model is based on |
| `plugins` | `list[str] | None` | `None` |  | Add plugins to extend the pipeline. See `src/axolotl/integrations` for the available plugins or doc below for more details. https://docs.axolotl.ai/docs/custom_integrations.html |

## ModelInput Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `base_model` | `str` | `Required` |  | This is the huggingface model that contains *.pt, *.safetensors, or *.bin files. This can also be a relative path to a model on disk |
| `base_model_config` | `str | None` | `None` |  | If the base_model repo on hf hub doesn't include configuration .json files, You can set that here, or leave this empty to default to base_model |
| `cls_model_config` | `str | None` | `None` |  |  |
| `tokenizer_config` | `str | None` | `None` |  | Optional tokenizer configuration path in case you want to use a different tokenizer than the one defined in the base model |
| `tokenizer_use_fast` | `bool | None` | `None` |  | use_fast option for tokenizer loading from_pretrained, default to True |
| `tokenizer_legacy` | `bool | None` | `None` |  | Whether to use the legacy tokenizer setting, defaults to True |
| `tokenizer_use_mistral_common` | `bool | None` | `None` |  | Whether to use mistral-common tokenizer. If set to True, it will use the mistral-common tokenizer. |
| `tokenizer_type` | `str | None` | `None` |  | Corresponding tokenizer for the model AutoTokenizer is a good choice |
| `processor_type` | `str | None` | `None` |  | transformers processor class |
| `tokenizer_save_jinja_files` | `bool | None` | `True` |  | Whether to save jinja files for tokenizer, transformers default is True |
| `trust_remote_code` | `bool | None` | `None` |  | Trust remote code for untrusted source |
| `experimental_skip_move_to_device` | `bool | None` | `True` |  | Don't move the model to the device before sharding. Set to `false` to revert to legacy behavior. |
| `use_kernels` | `bool | None` | `None` |  | Use custom kernels, e.g. MegaBlocks. |
| `model_quantization_config` | `Literal['Mxfp4Config'] | None` | `None` |  | Model loading quantization config |
| `model_quantization_config_kwargs` | `dict[str, Any] | None` | `None` |  | kwargs for model quantization config |

## ModelOutput Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `output_dir` | `str` | `"./model-out"` |  | Where to save the full-finetuned model to |
| `hub_model_id` | `str | None` | `None` |  | push checkpoints to hub |
| `hub_strategy` | `str | None` | `None` |  | how to push checkpoints to hub |
| `save_safetensors` | `bool | None` | `True` |  | Save model as safetensors (require safetensors package). Default True |

## Hyperparameters Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `gradient_accumulation_steps` | `int | None` | `1` |  | If greater than 1, backpropagation will be skipped and the gradients will be accumulated for the given number of steps. |
| `micro_batch_size` | `int | None` | `1` |  | The number of samples to include in each batch. This is the number of samples sent to each GPU. Batch size per gpu = micro_batch_size * gradient_accumulation_steps |
| `batch_size` | `int | None` | `None` |  | Total batch size, we do not recommended setting this manually |
| `eval_batch_size` | `int | None` | `None` |  | per gpu micro batch size for evals, defaults to value of micro_batch_size |
| `auto_find_batch_size` | `bool | None` | `None` |  | whether to find batch size that fits in memory. Passed to underlying transformers Trainer |
| `train_on_inputs` | `bool | None` | `False` |  | Whether to mask out or include the human's prompt from the training labels |
| `group_by_length` | `bool | None` | `None` |  | Group similarly sized data to minimize padding. May be slower to start, as it must download and sort the entire dataset. Note that training loss may have an oscillating pattern with this enabled. |
| `learning_rate` | `str | float` | `Required` |  |  |
| `embedding_lr` | `float | None` | `None` |  |  |
| `embedding_lr_scale` | `float | None` | `None` |  |  |
| `weight_decay` | `float | None` | `0.0` |  | Specify weight decay |
| `optimizer` | `OptimizerNames | CustomSupportedOptimizers | None` | `"OptimizerNames.ADAMW_TORCH_FUSED"` |  | Specify optimizer |
| `optim_args` | `str | dict[str, Any] | None` | `None` |  | Dictionary of arguments to pass to the optimizer |
| `optim_target_modules` | `list[str] | Literal['all_linear'] | None` | `None` |  | The target modules to optimize, i.e. the module names that you would like to train, right now this is used only for GaLore algorithm |
| `torchdistx_path` | `str | None` | `None` |  | Path to torch distx for optim 'adamw_anyprecision' |
| `lr_scheduler` | `SchedulerType | Literal['one_cycle'] | Literal['rex'] | None` | `"SchedulerType.COSINE"` |  |  |
| `lr_scheduler_kwargs` | `dict[str, Any] | None` | `None` |  | Specify a scheduler and kwargs to use with the optimizer |
| `lr_quadratic_warmup` | `bool | None` | `None` |  |  |
| `cosine_min_lr_ratio` | `float | None` | `None` |  | decay lr to some percentage of the peak lr, e.g. cosine_min_lr_ratio=0.1 for 10% of peak lr |
| `cosine_constant_lr_ratio` | `float | None` | `None` |  | freeze lr at some percentage of the step, e.g. cosine_constant_lr_ratio=0.8 means start cosine_min_lr at 80% of training step |
| `lr_div_factor` | `float | None` | `None` |  | Learning rate div factor |
| `lr_groups` | `list[LrGroup] | None` | `None` |  |  |
| `adam_epsilon` | `float | None` | `None` |  | adamw hyperparams |
| `adam_epsilon2` | `float | None` | `None` |  | only used for CAME Optimizer |
| `adam_beta1` | `float | None` | `None` |  | adamw hyperparams |
| `adam_beta2` | `float | None` | `None` |  | adamw hyperparams |
| `adam_beta3` | `float | None` | `None` |  | only used for CAME Optimizer |
| `dion_lr` | `float | None` | `None` |  | Dion Optimizer learning rate |
| `dion_momentum` | `float | None` | `None` |  | Dion Optimizer momentum |
| `dion_rank_fraction` | `float | None` | `1.0` |  | Dion Optimizer: r/d fraction for low-rank approximation. Used to compute the low-rank dimension. |
| `dion_rank_multiple_of` | `int | None` | `1` |  | Dion Optimizer: Round up the low-rank dimension to a multiple of this number. This may be useful to ensure even sharding. |
| `max_grad_norm` | `float | None` | `None` |  | Gradient clipping max norm |
| `num_epochs` | `float` | `1.0` |  |  |

## Lora Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `load_in_8bit` | `bool | None` | `False` |  | This will attempt to quantize the model down to 8 bits and use adam 8 bit optimizer |
| `load_in_4bit` | `bool | None` | `False` |  | Use bitsandbytes 4 bit |
| `adapter` | `str | None` | `None` |  | If you want to use 'lora' or 'qlora' or leave blank to train all parameters in original model |
| `lora_model_dir` | `str | None` | `None` |  | If you already have a lora model trained that you want to load, put that here. This means after training, if you want to test the model, you should set this to the value of `output_dir`. Note that if you merge an adapter to the base model, a new subdirectory `merged` will be created under the `output_dir`. |
| `lora_r` | `int | None` | `None` |  |  |
| `lora_alpha` | `int | None` | `None` |  |  |
| `lora_fan_in_fan_out` | `bool | None` | `None` |  |  |
| `lora_target_modules` | `str | list[str] | None` | `None` |  |  |
| `lora_target_parameters` | `str | list[str] | None` | `None` |  |  |
| `lora_target_linear` | `bool | None` | `None` |  | If true, will target all linear modules |
| `lora_modules_to_save` | `list[str] | None` | `None` |  | If you added new tokens to the tokenizer, you may need to save some LoRA modules because they need to know the new tokens. For LLaMA and Mistral, you need to save `embed_tokens` and `lm_head`. It may vary for other models. `embed_tokens` converts tokens to embeddings, and `lm_head` converts embeddings to token probabilities. |
| `lora_dropout` | `float | None` | `0.0` |  |  |
| `peft_layers_to_transform` | `list[int] | None` | `None` |  | The layer indices to transform, otherwise, apply to all layers |
| `peft_layers_pattern` | `list[str] | None` | `None` |  |  |
| `peft` | `PeftConfig | None` | `None` |  |  |
| `peft_use_dora` | `bool | None` | `None` |  | Whether to use DoRA. |
| `peft_use_rslora` | `bool | None` | `None` |  | Whether to use RSLoRA. |
| `peft_layer_replication` | `list[tuple[int, int]] | None` | `None` |  | List of layer indices to replicate. |
| `peft_init_lora_weights` | `bool | str | None` | `None` |  | How to initialize LoRA weights. Default to True which is MS original implementation. |
| `peft_trainable_token_indices` | `list[int] | dict[str, list[int]] | None` | `None` |  | A list of token indices to fine-tune on the `embed_tokens` layer. Otherwise, a dict mapping an embedding layer name to its trainable token indices. See https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/lora#efficiently-train-tokens-alongside-lora |
| `qlora_sharded_model_loading` | `bool | None` | `False` |  | load qlora model in sharded format for FSDP using answer.ai technique. |
| `lora_on_cpu` | `bool | None` | `None` |  | Do the LoRA/PEFT loading on CPU -- this is required if the base model is so large it takes up most or all of the available GPU VRAM, e.g. during a model and LoRA merge |
| `gptq` | `bool | None` | `None` |  | Whether you are training a 4-bit GPTQ quantized model |
| `bnb_config_kwargs` | `dict[str, Any] | None` | `None` |  | optional overrides to the bnb 4bit quantization configuration |
| `loraplus_lr_ratio` | `float | None` | `None` |  | loraplus learning rate ratio lr_B / lr_A. Recommended value is 2^4. |
| `loraplus_lr_embedding` | `float | None` | `1e-06` |  | loraplus learning rate for lora embedding layers. Default value is 1e-6. |
| `merge_lora` | `bool | None` | `None` |  |  |

## ReLoRA Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `relora` | `bool | None` | `None` |  | Whether to use ReLoRA. Use with jagged_restart_*steps options. |
| `relora_prune_ratio` | `float | None` | `None` |  | threshold for optimizer magnitude when pruning |
| `relora_cpu_offload` | `bool | None` | `None` |  | True to perform lora weight merges on cpu during restarts, for modest gpu memory savings |

## Wandb Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `use_wandb` | `bool | None` | `None` |  |  |
| `wandb_name` | `str | None` | `None` |  | Set the name of your wandb run |
| `wandb_run_id` | `str | None` | `None` |  | Set the ID of your wandb run |
| `wandb_mode` | `str | None` | `None` |  | "offline" to save run metadata locally and not sync to the server, "disabled" to turn off wandb |
| `wandb_project` | `str | None` | `None` |  | Your wandb project name |
| `wandb_entity` | `str | None` | `None` |  | A wandb Team name if using a Team |
| `wandb_watch` | `str | None` | `None` |  |  |
| `wandb_log_model` | `str | None` | `None` |  | "checkpoint" to log model to wandb Artifacts every `save_steps` or "end" to log only at the end of training |

## MLFlow Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `use_mlflow` | `bool | None` | `None` |  |  |
| `mlflow_tracking_uri` | `str | None` | `None` |  | URI to mlflow |
| `mlflow_experiment_name` | `str | None` | `None` |  | Your experiment name |
| `mlflow_run_name` | `str | None` | `None` |  | Your run name |
| `hf_mlflow_log_artifacts` | `bool | None` | `None` |  | set to true to copy each saved checkpoint on each save to mlflow artifact registry |

## Comet Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `use_comet` | `bool | None` | `None` |  | Enable or disable Comet integration. |
| `comet_api_key` | `str | None` | `None` |  | API key for Comet. Recommended to set via `comet login`. |
| `comet_workspace` | `str | None` | `None` |  | Workspace name in Comet. Defaults to the user's default workspace. |
| `comet_project_name` | `str | None` | `None` |  | Project name in Comet. Defaults to Uncategorized. |
| `comet_experiment_key` | `str | None` | `None` |  | Identifier for the experiment. Used to append data to an existing experiment or control the key of new experiments. Default to a random key. |
| `comet_mode` | `str | None` | `None` |  | Create a new experiment ("create") or log to an existing one ("get"). Default ("get_or_create") auto-selects based on configuration. |
| `comet_online` | `bool | None` | `None` |  | Set to True to log data to Comet server, or False for offline storage. Default is True. |
| `comet_experiment_config` | `dict[str, Any] | None` | `None` |  | Dictionary for additional configuration settings, see the doc for more details. |

## OpenTelemetry Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `use_otel_metrics` | `bool | None` | `False` |  | Enable OpenTelemetry metrics collection and Prometheus export |
| `otel_metrics_host` | `str | None` | `"localhost"` |  | Host to bind the OpenTelemetry metrics server to |
| `otel_metrics_port` | `int | None` | `8000` |  | Port for the Prometheus metrics HTTP server |

## LISA Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `lisa_n_layers` | `int | None` | `None` |  | the number of activate layers in LISA |
| `lisa_step_interval` | `int | None` | `None` |  | how often to switch layers in LISA |
| `lisa_layers_attribute` | `str | None` | `"model.layers"` |  | path under the model to access the layers |

## Gradio Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `gradio_title` | `str | None` | `None` |  |  |
| `gradio_share` | `bool | None` | `None` |  |  |
| `gradio_server_name` | `str | None` | `None` |  |  |
| `gradio_server_port` | `int | None` | `None` |  |  |
| `gradio_max_new_tokens` | `int | None` | `None` |  |  |
| `gradio_temperature` | `float | None` | `None` |  |  |

## Ray Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `use_ray` | `bool` | `False` |  |  |
| `ray_run_name` | `str | None` | `None` |  |  |
| `ray_num_workers` | `int` | `1` |  |  |
| `resources_per_worker` | `dict` | `factory` |  |  |

## MultiModal Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `image_size` | `int | tuple[int, int] | None` | `None` |  | The size of the image to resize to. It can be an integer (resized into padded-square image) or a tuple (width, height).If not provided, we will attempt to load from preprocessor.size, otherwise, images won't be resized. |
| `image_resize_algorithm` | `Literal['bilinear', 'bicubic', 'lanczos'] | Resampling | None` | `None` |  | The resampling algorithm to use for image resizing. Default is bilinear. Please refer to PIL.Image.Resampling for more details. |

## JaggedLR Configuration

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `jagged_restart_steps` | `int | None` | `None` |  | how often to reset for jagged restarts |
| `jagged_restart_warmup_steps` | `int | None` | `None` |  | how many warmup steps to take after reset for jagged restarts |
| `jagged_restart_anneal_steps` | `int | None` | `None` |  | how many anneal steps to take before reset for jagged restarts |

## RemappedParameters

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `overrides_of_model_config` | `dict[str, Any] | None` | `None` |  | optional overrides to the base model configuration |
| `overrides_of_model_kwargs` | `dict[str, Any] | None` | `None` |  | optional overrides the base model loading from_pretrained |
| `type_of_model` | `str | None` | `None` |  | If you want to specify the type of model to load, AutoModelForCausalLM is a good choice too |
| `revision_of_model` | `str | None` | `None` |  | You can specify to choose a specific model revision from huggingface hub |

## DeprecatedParameters

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `max_packed_sequence_len` | `int | None` | `None` |  |  |
| `rope_scaling` | `Any | None` | `None` |  |  |
| `noisy_embedding_alpha` | `float | None` | `None` |  |  |
| `dpo_beta` | `float | None` | `None` |  |  |
| `evaluation_strategy` | `str | None` | `None` |  |  |

