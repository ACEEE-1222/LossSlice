#!/usr/bin/env bash
# Use one pre-launched OpenAI-compatible endpoint per replica.
set -euo pipefail
: "${LOSSLICE_ROOT:?Set LOSSLICE_ROOT to the benchmark directory}"
: "${SWE_AGENT_CONFIG:?Supply the SWE-agent model and deployment YAML}"
if (( $# == 0 )); then
    echo "Usage: $0 ENDPOINT_URL [ENDPOINT_URL ...]" >&2
    exit 2
fi
out="${SWE_OUT:-$LOSSLICE_ROOT/outputs/swebench}"
instances="${SWE_INSTANCES:-$LOSSLICE_ROOT/swebench/instances.json}"
python -m lossslice.scripts.shard_swebench prepare \
    --instances "$instances" --out "$out" --endpoints "$@"

workers=()
for ((i = 0; i < $#; i++)); do
    part="$out/replica-$i"
    "${SWE_AGENT_BIN:-sweagent}" run-batch \
        --config "$SWE_AGENT_CONFIG" --config "$part/endpoint.json" \
        --instances.type file --instances.path "$part/instances.json" \
        --num_workers "${SWE_WORKERS:-6}" --output_dir "$part/trajectories" \
        >"$part/agent.log" 2>&1 &
    workers+=("$!")
done
failed=0
for pid in "${workers[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "A replica failed. See $out/replica-*/agent.log" >&2
    exit 1
fi
python -m lossslice.scripts.shard_swebench merge --out "$out"
