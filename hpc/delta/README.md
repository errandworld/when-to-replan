# Running qwen-27b on NCSA Delta

These scripts run the qwen-27b experiment on Delta's GPUs with the experiment code unchanged. On
Delta the login node has no GPU and there is no root, so a Slurm job starts Ollama from a container
and runs `python -m runner.run` next to it, exactly as on a laptop.

| File | What it does |
|---|---|
| `setup.sh` | Once, on the login node: conda env, Ollama image, qwen model, digest check, offline preflight |
| `run_qwen.sbatch` | The job: one Ollama server per GPU, one runner shard per server, the test set in README order |
| `common.sh` | Pinned versions, paths and the checks both scripts share |

Everything the pilot pinned is checked before any episode runs: Ollama 0.40.16, the model digest in
`configs/models.json`, the 32768-token context, the model wholly on the GPU, one request at a time
per server, and LiteLLM 1.110.2 and mcp 2.3.0 on Python 3.13. Each job's log records the node, GPUs,
driver and commit.

## 1. Log in and clone

```bash
ssh <NCSA username>@login.delta.ncsa.illinois.edu
accounts                                  # GPU account <code>-delta-gpu; <code> is your allocation code
echo 'export DELTA_ALLOC=<code>' >> ~/.bashrc && source ~/.bashrc
mkdir -p /work/hdd/$DELTA_ALLOC/$USER && cd /work/hdd/$DELTA_ALLOC/$USER
git clone git@github.com:errandworld/when-to-replan.git && cd when-to-replan
git checkout <the commit the group froze for the test set>
```

Cloning needs an SSH key made on Delta (`ssh-keygen -t ed25519`) and added to your GitHub account.

## 2. Set up (once)

```bash
bash hpc/delta/setup.sh                   # about 20 GB of downloads; safe to rerun
git status --short                        # must print nothing: the test set refuses a dirty tree
```

## 3. Submit

```bash
sbatch -A ${DELTA_ALLOC}-delta-gpu hpc/delta/run_qwen.sbatch
```

With no arguments the job runs the README's test-set order: main (run 1, capped, 810 episodes),
repeat (runs 2-3, capped, 270), uncapped (run 4, 135). It stops before loading any model if
`configs/caps.json` has an unset cap, since main and repeat must be capped. Arguments replace the
three steps with one `runner.run` call, for example `--set dev --per-cell 1`.

Delta charges GPU hours used times the partition's charge factor, 1.0 for `gpuA100x4`. The job asks
for 4 GPUs and at most 16 hours, so one job uses at most 64 GPU hours; pass `--time=HH:MM:SS` to
change that. The hours left are on the project's page at allocations.access-ci.org.

## 4. Watch it

```bash
squeue -u $USER                                   # R = running, with its node
tail -f hpc/delta/logs/slurm-<jobid>.out          # checks, then each step's start and end
tail -f hpc/delta/logs/<jobid>/main-1.log         # one line per finished episode of shard 1
cat results/qwen-27b/test__*.jsonl | wc -l        # episodes finished so far, out of 1215
```

## 5. If the job ends early

Submit the same command again: finished episodes are skipped. A second job finds the first one's
results as uncommitted files, which `runner.run` refuses for the test set. The job passes
`--allow-commit-change` only after checking what that refusal protects: nothing outside
`results/qwen-27b/` has changed, and every qwen test record was made at the current commit. The same
check lets the repeat and uncapped steps run after main. Records written past that check say
`git_dirty: true`; the change was only their own results.

## 6. Bring the results back

On the Mac, from the repository root:

```bash
rsync -av --include='test__*.jsonl' --include='traces/' --include='traces/test/***' --exclude='*' \
  <NCSA username>@login.delta.ncsa.illinois.edu:/work/hdd/<code>/<NCSA username>/when-to-replan/results/qwen-27b/ \
  results/qwen-27b/
```

## If the digest does not match

`setup.sh` stops if the registry now serves a different model under `qwen3.8:27b`. Copy the pinned
one from the Mac instead (about 17 GB), then rerun `setup.sh`, which then skips the pull:

```bash
cd ~/.ollama/models && m=manifests/registry.ollama.ai/library/qwen3.8/27b
rsync -av --files-from=<(echo "$m"; python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); [print("blobs/" + l["digest"].replace(":", "-")) for l in [m["config"], *m["layers"]]]' "$m") \
  ./ <NCSA username>@login.delta.ncsa.illinois.edu:/work/hdd/<code>/<NCSA username>/ollama/models/
```
