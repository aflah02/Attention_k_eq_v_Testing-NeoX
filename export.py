"""Compare native and converted logits and exercise a rollback with a default checkpoint."""
import json
import runpy
import sys
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from transformers import AutoModelForCausalLM

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs

common = runpy.run_path("/checkout/logs/grouped_rmsnorm_testing/native.py")
CONFIG, batch, convert = common["CONFIG"], common["batch"], common["hf_convert"]
OUT = Path("/results")


def build(config, topology):
    args = NeoXArgs(**config)
    args.build_tokenizer()
    model = GPT2ModelPipe(args, topology=topology)
    if not args.pipe_parallel_size:
        model = model.to_sequential()
    model = model.cuda()
    engine = deepspeed.initialize(model=model, optimizer=torch.optim.AdamW(model.parameters()),
                                  dist_init_required=False, config={"train_batch_size": 1})[0]
    engine.eval()
    return args, engine


@torch.no_grad()
def test_exports(topology):
    rows = []
    for pipe in (0, 1):
        for mode, kv_heads in (("all", 2), ("none", 1)):
            config = CONFIG | dict(pipe_parallel_size=pipe, num_kv_heads=kv_heads)
            args, engine = build(config | dict(attention_k_eq_v=mode), topology)
            args.save = f"source-{pipe}-{mode}"
            native = engine.module(batch())
            save_ds_checkpoint(1, engine, args)
            source = Path(args.save) / "global_step1"
            saved = torch.load(source / "mp_rank_00_model_states.pt", map_location="cpu")
            assert saved["args"]["attention_k_eq_v"] == mode
            if pipe == 0 and mode == "none":
                torch.save(native.cpu(), "default-logits.pt")
            cases = {"matching": dict(attention_k_eq_v=mode)}
            if mode == "all":
                cases.update(omitted={}, stale_mqa={"num_kv_heads": 1},
                             explicit_none_mqa={"num_kv_heads": 1, "attention_k_eq_v": "none"})
            else:
                cases["legacy"] = {}
                legacy = Path(f"legacy-{pipe}")
                legacy.mkdir()
                if pipe:
                    for layer in source.glob("layer_*-model_*-model_states.pt"):
                        (legacy / layer.name).symlink_to(layer.resolve())
                else:
                    legacy_args = saved["args"].copy()
                    del legacy_args["attention_k_eq_v"]
                    torch.save(saved | {"args": legacy_args}, legacy / "mp_rank_00_model_states.pt")
            for target in ("llama", "mistral"):
                for name, change in cases.items():
                    dest = Path(f"hf-{pipe}-{mode}-{target}-{name}")
                    row = dict(layout="pipeline" if pipe else "sequential", mode=mode,
                               target=target, case=name, source_kv_heads=kv_heads,
                               requested_kv_heads=change.get("num_kv_heads", kv_heads))
                    try:
                        convert(legacy if name == "legacy" else source, dest, config | change, target)
                    except NotImplementedError as exc:
                        row.update(exported=False, error=f"{type(exc).__name__}: {exc}")
                        if mode == "none":
                            raise
                        assert f"attention_k_eq_v={mode!r}" in str(exc) and target in str(exc)
                        assert not dest.exists(), dest
                        if name != "matching":
                            assert "checkpoint" in str(exc)
                    else:
                        hf = AutoModelForCausalLM.from_pretrained(dest).cuda().eval()
                        logits = hf(batch()[0]).logits
                        row.update(exported=True, logits=logits.numel(),
                                   max_logit_delta=(logits - native).abs().max().item())
                        if mode == "none":
                            torch.testing.assert_close(logits, native, rtol=2e-5, atol=2e-6)
                        else:
                            assert name in ("stale_mqa", "explicit_none_mqa"), row
                    rows.append(row)
                    (OUT / "exports.json").write_text(json.dumps(rows, indent=2) + "\n")
                    print(row, flush=True)


@torch.no_grad()
def test_rollback(topology):
    config = CONFIG | dict(pipe_parallel_size=0, num_kv_heads=1)
    args, engine = build(config, topology)
    print("Rollback using", sys.modules[NeoXArgs.__module__].__file__, flush=True)
    assert not hasattr(args, "attention_k_eq_v")
    args.load = "source-0-none"
    try:
        iteration = load_checkpoint(args, engine, None, None, iteration=1)
    except AttributeError as exc:
        assert "attention_k_eq_v" in str(exc)
        result = {"default_checkpoint_error": str(exc)}
    else:
        result = {"loaded_iteration": iteration}
    rankfile = Path(args.load) / "global_step1/mp_rank_00_model_states.pt"
    state = torch.load(rankfile, map_location="cpu")
    assert state["args"].pop("attention_k_eq_v") == "none"
    torch.save(state, rankfile)
    assert load_checkpoint(args, engine, None, None, iteration=1) == 1
    expected = torch.load("default-logits.pt", map_location="cpu")
    actual = engine.module(batch()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    result["control_max_logit_delta_after_removing_field"] = (actual - expected).abs().max().item()
    (OUT / "rollback.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.manual_seed(417)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(417)
    try:
        if sys.argv[1] == "export":
            test_exports(topology)
        else:
            test_rollback(topology)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
