#!/usr/bin/env bash
# The actor and judge URLs point to their chat completions endpoints.
set -euo pipefail
: "${LOSSLICE_ROOT:?Set LOSSLICE_ROOT to the benchmark directory}"
: "${BCP_ACTOR:?Supply the actor URL}"
: "${BCP_JUDGE:?Supply the judge URL}"
: "${BCP_DENSE:?Supply the retrieval URL}"
: "${BCP_GRADER:?Supply the official grading script}"
panel="${BCP_PANEL:-$LOSSLICE_ROOT/browsecomp}"
out="${BCP_OUT:-$LOSSLICE_ROOT/outputs/browsecomp.jsonl}"
mkdir -p "$(dirname "$out")"

exec python -m lossslice.eval.browsecomp_plus \
    --data "$panel/local_only_gold.jsonl" --index "$panel/documents.sqlite" \
    --actor "$BCP_ACTOR" --judge "$BCP_JUDGE" --dense-endpoint "$BCP_DENSE" \
    --official-grader "$BCP_GRADER" --out "$out" "$@"
