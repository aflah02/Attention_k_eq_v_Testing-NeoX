# Keys-as-values attention review

Reviewed `attention_k_eq_v` at `0103584` against `main` at `f75b29d`, including the uncommitted checkpoint argument and its tests. The export fix was tested on the same revision with the updated working-tree patch. [Revisions](runs/unit-FlXwkS6R/revisions.txt) · [Initial patch](runs/unit-FlXwkS6R/working-tree.patch) · [Patch with export fix](runs/export-8M2689GQ/working-tree.patch) · [Docker image](runs/unit-FlXwkS6R/image.txt)

## Findings

1. **Fixed · A stale export YAML could silently produce incorrect Llama and Mistral models.** With four query heads, two KV heads, width 64 and mode `all`, the native projection has 96 rows. An ordinary one-KV-head model also expects 96 rows. When the YAML omitted the flag and requested one KV head, the old converter interpreted the two key heads as one key and one value. Across Llama/Mistral and sequential/pipeline checkpoints, the maximum absolute logit difference from NeoX was **0.4630** for sequential and **0.5005** for pipeline. The updated converter reads the saved mode before constructing the target model. All **16** compact exports were rejected before a destination was created, including stale KV-head counts with an omitted flag or an explicit `none`. All **8** ordinary and legacy controls reloaded and matched NeoX within **2.39e-7** across 6,144 FP32 logits per export. Legacy sequential checkpoints without the field and pipeline checkpoints distributed as layer files alone use the supplied YAML. [Converter](../../tools/ckpts/convert_neox_to_hf.py) · [Original discrepancy](runs/export-2T9N4nGi/exports.json) · [Results after the fix](runs/export-8M2689GQ/exports.json)
2. **Fixed · Five packed FlashAttention GPU tests failed during fixture setup.** The fixture bypasses the `ParallelSelfAttention` constructor and supplies separate Q, K and V projections. Setting `keys_as_values=False` and `num_kv_projections=2` gives the forward method the matching layout. All five cases now pass on an H100, comparing packed outputs and input gradients with separate per-document runs. The six compact-projection cases also passed. [Fixture](../../tests/unit/test_packed_sequence_model.py) · [Original failures](runs/packed-9fE8qTOA/branch.xml) · [Fixture patch](runs/packed-7nur2uNW/working-tree.patch) · [Fixed tests](runs/packed-7nur2uNW/branch.xml) · [Compact-projection tests](runs/packed-7nur2uNW/constructed.xml)
3. **Compatibility · The local checkpoint change breaks rollback to `main` even with the feature disabled.** A real sequential checkpoint saved with `attention_k_eq_v=none` raised `AttributeError` in the upstream reader. It calls `getattr` on each saved argument and its `NeoXArgs` has no such field. Removing only that field from the test copy let upstream load the same weights and reproduce the native logits exactly. If default-mode rollback is required, an absent field can represent the default on save, or the mode can live in separately versioned metadata. [Checkpoint writer and reader](../../megatron/checkpointing.py) · [Rollback result](runs/export-2T9N4nGi/rollback.json)

## Test results

| Check | Result |
| --- | --- |
| Repository CPU suite | **109 passed**, including six new cases covering saved compact modes for GPT-NeoX, Llama and Mistral. [JUnit](runs/unit-3Epk9UaJ/unit.xml) |
| Default behavior against `main` | Eight MHA/GQA configurations with the new argument omitted produced bit-identical outputs, KV caches, input gradients and parameter gradients. [Console](runs/unit-FlXwkS6R/console.log) |
| Packed FlashAttention and incremental decoding | **6 passed** on an H100 with compact projections, partial RoPE and Q/K/V normalization. Checked packed outputs and input gradients against separate documents, then incremental outputs and caches against full-sequence inference. Covered MHA, GQA and MQA with global attention and a two-token lookback. [Probe](test_packed.py) · [JUnit](runs/packed-9fE8qTOA/constructed.xml) |
| Hugging Face export controls | With the YAML flag omitted and the KV-head count correct, the converter identified the saved `all` mode in both layouts. With explicit `all` in the YAML it identified the configuration directly. [Export results](runs/export-8M2689GQ/exports.json) |

Both public-trainer runs used two layers, width 128, WikiText-2 and three optimizer steps. Every checked K-weight shard changed. Resuming from step 2 reproduced the logged step 3 loss and the full compact Q/K projection weights exactly. The checkpoint argument was present on every model-state shard inspected. [Per-shard measurements](runs/training-qUm5IKLY/training.json)

| Mode and configuration | Step 1 loss | Step 2 loss | Step 3 and resumed loss | Largest resumed projection difference |
| --- | ---: | ---: | ---: | ---: |
| `global`, FP32 MHA on one H100, sequential checkpoint | 10.88586 | 10.87529 | 10.97484 | 0 |
| `all`, BF16 sliding-window FlashAttention with GQA on two H100s, tensor and sequence parallelism, activation checkpointing | 10.85125 | 10.69017 | 10.08766 | 0 |

The generated configurations and complete train/resume output are in the [training run](runs/training-qUm5IKLY).

## Reproduce

From the checkout root, run each profile against the local `eleutherai/gpt-neox:main-te` image. The runner records the revisions, working-tree patch, image digest, console output and exit status in a new directory. Training and model conversion use temporary copies of the source and checkpoints. [Host runner](run.sh) · [Container commands](inside.sh)

```bash
bash logs/attention_k_eq_v_testing/run.sh unit
bash logs/attention_k_eq_v_testing/run.sh packed
bash logs/attention_k_eq_v_testing/run.sh training
bash logs/attention_k_eq_v_testing/run.sh export
```

The `packed` and `export` profiles both exit 0 with their respective fixes. The `export` profile also records the separate rollback observation. The GPU selectors are `GPU_ONE` and `GPU_PAIR`. The image contains PyTorch 2.3.0a0, CUDA 12.3, DeepSpeed 0.16.5 and Transformers 4.51.3. The CPU comparison, data, optional training packages and test helpers come from the neighboring [RoPE](../post_rope_qk_norm_testing/defaults.py), [WikiText-2](../inter_document_attention_1b_smoke/data), [optimizer](../weight_decay_exclude_testing/moe_packages) and [normalization](../grouped_rmsnorm_testing) directories.

Two earlier probe attempts are retained in `runs/`. The first packed probe used FP32 rotary tables with FP16 inputs. The first export launch stalled resolving its container hostname. The reported runs configure FP16 before layer construction and use a loopback rendezvous.
