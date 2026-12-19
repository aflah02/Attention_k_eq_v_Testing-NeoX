#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
profile=${1:?choose unit, packed, training, or export}
image=${NEOX_IMAGE:-eleutherai/gpt-neox:main-te}
case "$profile" in
    unit) devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=) ;;
    packed|export) devices=(--gpus "device=${GPU_ONE:-0}") ;;
    training) devices=(--gpus "\"device=${GPU_PAIR:-0,1}\"") ;;
    *) exit 2 ;;
esac
mkdir -p "$suite/runs"
run=$(mktemp -d "$suite/runs/$profile-XXXXXXXX")
git -C "$repo" rev-parse HEAD main > "$run/revisions.txt"
git -C "$repo" diff --binary HEAD > "$run/working-tree.patch"
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image" > "$run/image.txt"
owner="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *'"name=rootless"'* ]]; then
    owner=0:0
fi
echo "Results in $run"
set +e
docker run --rm --pull=never --network none --shm-size=2g --user "$owner" "${devices[@]}" \
    --volume "$repo:/checkout:ro" --volume "$run:/results" --workdir /checkout \
    --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
    --env WANDB_MODE=disabled --env HF_HUB_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false \
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env 'GIT_CONFIG_VALUE_0=*' \
    --entrypoint bash "$image" "/checkout/logs/attention_k_eq_v_testing/inside.sh" "$profile" \
    2>&1 | tee "$run/console.log"
status=("${PIPESTATUS[@]}")
set -e
echo "${status[0]}" > "$run/exit_code"
if (( status[0] )); then exit "${status[0]}"; fi
exit "${status[1]}"
