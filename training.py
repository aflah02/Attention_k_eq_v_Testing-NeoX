"""Train and resume compact projections through the public NeoX trainer."""
import json
import runpy
from pathlib import Path

import torch

# Reuse the same WikiText-2 trainer and loss checks as the neighboring review.
reference = runpy.run_path("/checkout/logs/grouped_rmsnorm_testing/training.py")
BASE = reference["CONFIG"].copy()
BASE.pop("rmsnorm_num_groups")
launch = reference["launch"]
OUT = Path("/results")

CASES = {
    "flash_tp2": dict(attention_k_eq_v="all", sliding_window_width=7),
    "global_tp1": dict(
        attention_k_eq_v="global", attention_config=[[["global"], "all"]],
        num_gpus=1, global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=0,
        num_kv_heads=4, sequence_parallel=False, precision="fp32", bf16={"enabled": False},
        checkpoint_activations=False,
    ),
}


def projection_weights(config, step):
    path = Path(config["save"]) / f"global_step{step}"
    clients = sorted(path.glob("mp_rank_*_model_states.pt"))
    assert clients
    for file in clients:
        state = torch.load(file, map_location="cpu")
        assert state["args"]["attention_k_eq_v"] == config["attention_k_eq_v"]
    files = sorted(path.glob("layer_*-model_*-model_states.pt"))
    tp = config["model_parallel_size"]
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    q = config["hidden_size"] // tp
    k = config["num_kv_heads"] * head_dim // tp
    weights, keys = {}, {}
    for file in files or clients:
        state = torch.load(file, map_location="cpu")
        for name, value in (state if files else state["module"]).items():
            if not name.endswith("attention.query_key_value.weight"):
                continue
            key = f"{file.name}/{name}"
            assert value.shape == (q + k, config["hidden_size"]), (key, value.shape)
            assert torch.isfinite(value).all(), key
            weights[key] = value.float()
            keys[key] = (weights[key][q:] if q != k else
                         weights[key].reshape(-1, 2, head_dim, config["hidden_size"])[:, 1])
    assert len(weights) == tp * config["num_layers"], weights.keys()
    return weights, keys


def exercise(name, overrides):
    config = BASE | overrides | {"save": f"checkpoints/{name}"}
    losses = launch(name, config, [1, 2, 3])
    _, initial = projection_weights(config, 0)
    direct, final = projection_weights(config, 3)
    assert final.keys() == initial.keys()
    updates = {key: (t - initial[key]).abs().max().item() for key, t in final.items()}
    assert min(updates.values()) > 0, updates
    resumed = config | {"load": config["save"], "iteration": 2, "save": f"checkpoints/{name}_resume"}
    resumed_loss, = launch(name + "_resume", resumed, [3])
    restored, _ = projection_weights(resumed, 3)
    assert restored.keys() == direct.keys()
    delta = max((value - restored[key]).abs().max().item() for key, value in direct.items())
    assert resumed_loss == losses[-1] and delta == 0, (losses, resumed_loss, delta)
    return dict(losses=losses, resumed_loss=resumed_loss, max_resume_projection_delta=delta,
                per_shard_key_updates=updates, local_projection_shape=list(next(iter(direct.values())).shape))


if __name__ == "__main__":
    results = {}
    for name, overrides in CASES.items():
        results[name] = exercise(name, overrides)
        (OUT / "training.json").write_text(json.dumps(results, indent=2) + "\n")
        print(name, results[name], flush=True)
