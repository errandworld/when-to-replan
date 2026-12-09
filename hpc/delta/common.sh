# Settings and helpers shared by setup.sh and run_qwen.sbatch. Sourced from the repository root,
# never run on its own. Export DELTA_ALLOC (your allocation code, e.g. bbka) before sourcing it.
# shellcheck disable=SC2034  # the versions below are read by setup.sh

: "${DELTA_ALLOC:?export DELTA_ALLOC=<allocation code>, e.g. bbka (the accounts command lists it)}"

# Large files go to /work/hdd, Delta's area for job I/O. HOME (100 GB) only holds the conda install.
DELTA_BASE="${DELTA_BASE:-/work/hdd/$DELTA_ALLOC/$USER}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
ENV_NAME="${ENV_NAME:-agent_env}"
MODEL=qwen-27b  # key in configs/models.json

# The software the qwen pilot ran with (docs/pilot_notes.md). Change these only with the group.
PYTHON_VERSION=3.13
OLLAMA_VERSION=0.40.16
LITELLM_VERSION=1.110.2
MCP_VERSION=2.3.0

OLLAMA_SIF="$DELTA_BASE/ollama/ollama_$OLLAMA_VERSION.sif"
export OLLAMA_MODELS="$DELTA_BASE/ollama/models"
export APPTAINER_CACHEDIR="$DELTA_BASE/apptainer-cache"

# Server settings that must match the pilot: the 32k context it pinned, one request at a time,
# one model, kept loaded for the whole job.
export OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1

# The image sets OLLAMA_HOST=0.0.0.0:11434, and Apptainer lets an image's variables win over the
# host's, so OLLAMA_HOST (and, in the job, CUDA_VISIBLE_DEVICES) must go in with --env.

# The Ollama CLI from the pinned image, talking to the server on 127.0.0.1:$1.
ollama_at() {
  local port=$1
  shift
  apptainer exec --env "OLLAMA_HOST=127.0.0.1:$port" --bind "$DELTA_BASE" "$OLLAMA_SIF" ollama "$@"
}

# Wait until the server on 127.0.0.1:$1 answers, for at most $2 seconds (default 180).
wait_for_ollama() {
  local port=$1 deadline=$((SECONDS + ${2:-180}))
  until curl -sf "http://127.0.0.1:$port/api/version" >/dev/null; do
    if ((SECONDS >= deadline)); then
      echo "Ollama on port $port did not start; see its log" >&2
      return 1
    fi
    sleep 2
  done
}

# The Ollama tag of $MODEL in configs/models.json, e.g. qwen3.8:27b.
qwen_tag() {
  python -c 'import json, sys; print(json.load(open("configs/models.json"))[sys.argv[1]]["litellm"].removeprefix("ollama/"))' "$MODEL"
}

# Fail unless the server on 127.0.0.1:$1 runs OLLAMA_VERSION and holds the digest that
# configs/models.json pins for $MODEL (the full sha256 of the model manifest).
check_ollama() {
  python - "$1" "$OLLAMA_VERSION" "$MODEL" <<'PY'
import json, sys, urllib.request

port, want_version, model = sys.argv[1:]

def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as reply:
        return json.load(reply)

cfg = json.load(open("configs/models.json"))[model]
tag = cfg["litellm"].removeprefix("ollama/")
want = cfg["pinned_version"].split("sha256:")[1]
version = get("/api/version")["version"]
have = {m["name"]: m["digest"].removeprefix("sha256:") for m in get("/api/tags")["models"]}.get(tag)
problems = []
if version != want_version:
    problems.append(f"Ollama is {version}, the pilot ran {want_version}")
if have != want:
    problems.append(f"{tag} is {have[:12] if have else 'not pulled'}, configs/models.json pins {want[:12]}")
if problems:
    sys.exit(f"port {port}: " + "; ".join(problems))
print(f"port {port}: Ollama {version}, {tag} {want[:12]}")
PY
}

# Load the model on the server at 127.0.0.1:$1 and fail unless it sits wholly on the GPU with the
# pinned context. `ollama ps` columns: NAME ID SIZE PROCESSOR CONTEXT RUNNER UNTIL.
load_and_check() {
  local port=$1 tag line
  tag=$(qwen_tag)
  curl -sf "http://127.0.0.1:$port/api/generate" -d "{\"model\": \"$tag\", \"keep_alive\": -1}" >/dev/null
  line=$(ollama_at "$port" ps | awk -v t="$tag" '$1 == t')
  echo "port $port: $line"
  if [[ $line != *"100% GPU"* || $line != *" $OLLAMA_CONTEXT_LENGTH "* ]]; then
    echo "port $port: expected $tag at 100% GPU with context $OLLAMA_CONTEXT_LENGTH" >&2
    return 1
  fi
}

# runner.preflight for $MODEL, passing on any extra arguments (--live). Fails on any FAIL line but
# the runner dry run: that check lists the model's pilot episodes still to run, which is 0 once its
# pilot is finished, as qwen-27b's is.
preflight() {
  local out
  out=$(python -m runner.preflight --model "$MODEL" "$@" 2>&1) || true
  echo "$out"
  if grep '^FAIL' <<<"$out" | grep -vq '^FAIL  runner '; then
    echo "preflight failed" >&2
    return 1
  fi
}

# Fail if configs/caps.json still has an unset (null) cap: the main and repeat test runs are capped.
caps_are_set() {
  python - <<'PY'
import json, sys
unset = [k for k, v in json.load(open("configs/caps.json")).items() if not k.startswith("_") and v is None]
if unset:
    sys.exit(f"configs/caps.json has no cap for {', '.join(unset)}: fill it with runner.derive_caps and commit first")
PY
}

# runner.run refuses the test set from a tree with uncommitted changes, and the results of earlier
# runs in this checkout are such changes. Print --allow-commit-change when it is safe to resume past
# that refusal, print nothing for a clean tree, and fail otherwise. Safe means what the runner's check
# protects still holds: nothing outside results/$MODEL/ has changed, and every test record of $MODEL
# was made at the current commit.
resume_flag() {
  local changes other
  changes=$(git status --porcelain)
  [[ -z $changes ]] && return 0
  other=$(cut -c4- <<<"$changes" | grep -v "^results/$MODEL/" || true)
  if [[ -n $other ]]; then
    printf 'uncommitted changes outside results/%s/, not resuming:\n%s\n' "$MODEL" "$other" >&2
    return 1
  fi
  python - "$MODEL" "$(git rev-parse HEAD)" <<'PY' || return 1
import json, sys
from pathlib import Path

model, commit = sys.argv[1:]
others = set()
for path in Path("results", model).glob("*.jsonl"):
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("set", "test") == "test" and record.get("git_commit") not in (None, commit):
            others.add(record["git_commit"])
if others:
    sys.exit(f"test results of {model} from other commits {sorted(others)}: not resuming")
PY
  echo --allow-commit-change
}
