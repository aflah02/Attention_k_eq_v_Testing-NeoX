#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/attention_k_eq_v_testing
work=$(mktemp -d)
git archive "$(head -1 /results/revisions.txt)" | tar -x -C "$work"
cd "$work"
if [[ -s /results/working-tree.patch ]]; then git apply /results/working-tree.patch; fi
export GIT_DIR=/checkout/.git GIT_WORK_TREE="$work" PYTHONPATH="$work"
python - <<'PY'
import platform
from importlib.metadata import version
import torch
print("Python", platform.python_version(), "Torch", torch.__version__, "CUDA", torch.version.cuda)
print("DeepSpeed", version("deepspeed"), "Transformers", version("transformers"))
print("GPUs", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
base_checkout() {
    base=$(mktemp -d)
    git archive "$(tail -1 /results/revisions.txt)" | tar -x -C "$base"
}
tests=(python -m pytest -c tests/pytest.ini -p no:cacheprovider -q -ra)
case "$1" in
    unit)
        base_checkout
        parity=/checkout/logs/post_rope_qk_norm_testing/defaults.py
        (cd "$base" && PYTHONPATH="$base" python "$parity" record /tmp/reference.pt)
        python "$parity" compare /tmp/reference.pt
        exec "${tests[@]}" --junitxml=/results/unit.xml tests/unit/test_{attention_k_eq_v,qk_layernorm,v_norm,rotary_proportional,convert_neox_to_hf_pipeline}.py ;;
    packed)
        base_checkout
        (cd "$base" && PYTHONPATH="$base" "${tests[@]}" --junitxml=/results/main.xml tests/unit/test_packed_sequence_model.py -k flash_packed)
        status=0
        "${tests[@]}" --junitxml=/results/constructed.xml "$suite/test_packed.py" || status=$?
        "${tests[@]}" --junitxml=/results/branch.xml tests/unit/test_packed_sequence_model.py -k flash_packed || status=$?
        exit "$status" ;;
    training)
        export PYTHONPATH="$work:/checkout/logs/weight_decay_exclude_testing/moe_packages"
        data=/checkout/logs/inter_document_attention_1b_smoke/data
        mkdir -p data
        cp "$data"/gpt2-{vocab.json,merges.txt} data/
        for ext in idx bin; do cp "$data/wikitext2_raw/wikitext2_raw_text_document.$ext" "data/wiki.$ext"; done
        exec python "$suite/training.py" ;;
    export)
        base_checkout
        single=(torchrun --nnodes=1 --nproc-per-node=1 --master-addr=127.0.0.1 --master-port=29557)
        "${single[@]}" "$suite/export.py" export
        PYTHONPATH="$base" "${single[@]}" "$suite/export.py" rollback
        python - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("/results/exports.json").read_text())
wrong = [r for r in rows if r["mode"] == "all" and r["exported"]]
for row in wrong:
    print(f'{row["layout"]} {row["target"]} exported a compact checkpoint with {row["case"]} YAML, '
          f'maximum logit difference {row["max_logit_delta"]:.6f}')
if wrong:
    raise SystemExit(f"{len(wrong)} unsupported exports succeeded")
PY
        ;;
esac
