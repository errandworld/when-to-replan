#!/bin/bash
# One-time setup on a Delta login node, run from the repository root:
#
#   export DELTA_ALLOC=<allocation code>
#   bash hpc/delta/setup.sh
#
# Installs miniforge and the agent_env environment with the pilot's package versions, pulls the
# pinned Ollama image and the qwen model into /work/hdd, checks the model digest against
# configs/models.json, and runs the offline preflight. Safe to rerun: finished steps are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source hpc/delta/common.sh
if ! command -v apptainer >/dev/null; then
  echo "apptainer is not on PATH; try: module load apptainer" >&2
  exit 1
fi
mkdir -p "$OLLAMA_MODELS" "$APPTAINER_CACHEDIR"

echo "== Python environment $ENV_NAME in $CONDA_ROOT"
if [[ ! -x $CONDA_ROOT/bin/conda ]]; then
  tmp=$(mktemp -d)
  curl -fsSL -o "$tmp/miniforge.sh" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
  bash "$tmp/miniforge.sh" -b -p "$CONDA_ROOT"
  rm -rf "$tmp"
fi
if [[ ! -d $CONDA_ROOT/envs/$ENV_NAME ]]; then
  "$CONDA_ROOT/bin/mamba" create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi
set +u  # conda's activation scripts read unset variables
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
set -u
pip install "litellm==$LITELLM_VERSION" "mcp==$MCP_VERSION" -r requirements.txt
# A current setuptools makes the editable errandworld an import hook, which loses to the outer
# errandworld/ folder when Python runs from the repository root: errandworld then imports as a
# namespace package with no __file__, which app.orchestrator._server_env needs. A plain path entry,
# the kind the Mac's editable install has, lets the real package win.
python - "$PWD/errandworld" <<'PY'
import pathlib, site, sys
(pathlib.Path(site.getsitepackages()[0]) / "errandworld-repo.pth").write_text(sys.argv[1] + "\n")
PY
python -c 'import errandworld, sys; sys.exit(None if errandworld.__file__ else "errandworld imports as a namespace package")'

echo "== Ollama $OLLAMA_VERSION image"
if [[ ! -f $OLLAMA_SIF ]]; then
  apptainer pull "$OLLAMA_SIF" "docker://ollama/ollama:$OLLAMA_VERSION"
fi

echo "== $(qwen_tag) into $OLLAMA_MODELS"
# A short-lived server on this login node, only to download the model and read its digest.
port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
apptainer exec --env "OLLAMA_HOST=127.0.0.1:$port" --bind "$DELTA_BASE" "$OLLAMA_SIF" ollama serve \
  >hpc/delta/logs/setup-ollama.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
wait_for_ollama "$port"
# Pull only when the pinned model is missing: a pull would replace a model copied from the Mac.
if ! check_ollama "$port" 2>/dev/null; then
  ollama_at "$port" pull "$(qwen_tag)"
  if ! check_ollama "$port"; then
    echo "The registry now serves a different model under this tag: copy the pinned one from the Mac" >&2
    echo "(hpc/delta/README.md, 'If the digest does not match')." >&2
    exit 1
  fi
fi

echo "== Preflight (offline: no model calls)"
# shellcheck disable=SC2119  # no extra arguments: the offline checks only
OLLAMA_API_BASE="http://127.0.0.1:$port" preflight

echo "Setup done. Next: submit the job (hpc/delta/README.md)."
