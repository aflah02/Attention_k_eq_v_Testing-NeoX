"""Exercise fully constructed compact FlashAttention layers on an H100."""
from contextlib import nullcontext

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from tests.unit.test_attention_k_eq_v import _neox_args
from tests.unit.test_packed_sequence_model import _assert_packed_matches_per_document


@pytest.mark.parametrize("kv_heads", [1, 2, 4], ids=["mqa", "gqa", "mha"])
@pytest.mark.parametrize("mode,window", [("global", None), ("all", 2)])
def test_packed_and_incremental(monkeypatch, kv_heads, mode, window):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    torch.manual_seed(472)
    args = _neox_args(
        hidden_size=64, precision="fp16", num_kv_heads=kv_heads, attention_k_eq_v=mode,
        attention_config=[[["flash"], "all"]], sliding_window_width=window,
        pos_emb="rotary", rotary_pct=0.5, use_qk_norm=True, use_v_norm=True,
    )
    init = torch.nn.init.xavier_uniform_
    layer = ParallelSelfAttention(args, gpt2_attention_mask_func, init, init, 0,
                                  rotary=True).cuda().half()
    x = torch.randn(5, 1, 64, device="cuda", dtype=torch.float16) * 0.2
    _assert_packed_matches_per_document(layer, x.requires_grad_(), atol=5e-3)

    layer.eval()
    layer.use_cache = True
    mask = torch.ones(1, 1, 5, 5, device="cuda", dtype=torch.bool).triu(1)
    with torch.no_grad():
        (full, full_cache), _ = layer(x, mask)
        cache = None
        pieces = []
        for token in x.split(1):
            (out, cache), _ = layer(token, mask, layer_past=cache)
            pieces.append(out)
    torch.testing.assert_close(torch.cat(pieces), full, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(cache, full_cache, rtol=5e-3, atol=5e-3)
