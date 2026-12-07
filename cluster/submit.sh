#!/bin/bash
# Queue one agent on the pilot's 15 long episodes, its recovery and compounding probes (or the recovery probe alone),
# its state-tracking and deferred-instruction probes (or either probe alone), the two B2 short-task
# runs or the B3 pool of plain test questions as a Slurm batch job that serves the agent's base model and runs against
# it (cluster/serve_and_run.sbatch).
#   cluster/submit.sh <agent id> <kind> <run suffix> [server.py args...]
#   where kind is episodes, probes, recovery, state-deferred, state, deferred, short or static
#   GPUS=2 cluster/submit.sh gemma-4-12b/none/react-think probes g412bthink_16k --dp 2 --reasoning-parser gemma4
#   ENVIRONMENT=alfworld cluster/submit.sh granite-4.1-3b/none/react probes granite413b_react
# ENVIRONMENT is the game, scienceworld (the default) or alfworld; ALFWorld has the probes, recovery, state-deferred,
# state, deferred and static kinds.
# Run ids are pilot_sw_long_<suffix>, or pilot_recovery_checked_<suffix> and pilot_compounding_<suffix> (ALFWorld:
# alfworld_recovery_<suffix> and alfworld_compounding_<suffix>), or probe_state_<suffix> and probe_deferred_<suffix>
# (ALFWorld: alfworld_state_<suffix> and alfworld_deferred_<suffix>), or b2_sw_cutoff_<suffix> and b2_sw_short_plain_<suffix>, or
# b3_static_<suffix>. The recovery probe reads the items whose right answers were checked in the game; ScienceWorld's
# earlier recovery runs (pilot_recovery_<suffix>) used items that were not. The state-tracking and deferred-instruction
# probes are single decisions (probe_continuation=0).
# Output budget: 8192 tokens for a thinking agent on every kind, which the runner retries without thinking when it
# fills them (decision D8.3), so the plain test questions are answered the way the episodes are run; for other
# agents 256, or 1024 on the plain test questions.
# The job's resources come from cluster/site.env: SLURM_CPUS (16 if unset), SLURM_MEM (96G), SLURM_GPU_TYPE (a GPU
# type to ask for, such as 2g.20gb; any type if unset) and SLURM_MAX_HOURS (the partition's time limit, which caps
# the hours each kind asks for; a run cut off by it continues where it stopped when the same command is run again).
set -euo pipefail
cd "$(dirname "$0")/.." && source cluster/site.env
agent="${1:?agent id from configs/agents.yaml}"; kind="${2:?episodes, probes, recovery, state-deferred, state, deferred, short or static}"; suffix="${3:?run id suffix}"; shift 3
read -r base thinking < <(.venv/bin/python - "$agent" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open("configs/agents.yaml"))
a = next(a for a in cfg["agents"] if a["id"] == sys.argv[1])
print(cfg["bases"][a["base"]]["hub_id"], a.get("thinking", False))
PY
)
[ "$thinking" = True ] && max_tokens=8192 || max_tokens=256
environment="${ENVIRONMENT:-scienceworld}"
# the run configs are written for ScienceWorld, so ALFWorld's runs also set the env
case "$environment" in
  scienceworld) recovery_items=recovery_checked.jsonl; recovery_run=pilot_recovery_checked; compounding_run=pilot_compounding; state_run=probe_state; deferred_run=probe_deferred; env_option="" ;;
  alfworld) recovery_items=recovery.jsonl; recovery_run=alfworld_recovery; compounding_run=alfworld_compounding; state_run=alfworld_state; deferred_run=alfworld_deferred; env_option=" -o env='{name: alfworld, settings: {}}'" ;;
  *) echo "unknown ENVIRONMENT '$environment': use scienceworld or alfworld" >&2; exit 1 ;;
esac
case "$environment:$kind" in
  alfworld:episodes | alfworld:short)
    echo "ALFWorld has no $kind runs yet: use probes, recovery, state-deferred, state, deferred or static" >&2; exit 1 ;;
esac
run="cluster/run.sh envs/$environment -m core.run"
probe_items="$DATA_ROOT/probes/$environment"
recovery_command="$run --config runs/pilot_recovery.yaml -o run_id=${recovery_run}_$suffix -o probes=$probe_items/$recovery_items$env_option -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$max_tokens -o workers=8"
state_command="$run --config runs/pilot_recovery.yaml -o run_id=${state_run}_$suffix -o probes=$probe_items/state.jsonl$env_option -o probe_continuation=0 -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$max_tokens -o workers=8"
deferred_command="$run --config runs/pilot_recovery.yaml -o run_id=${deferred_run}_$suffix -o probes=$probe_items/deferred.jsonl$env_option -o probe_continuation=0 -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$max_tokens -o workers=8"
# the game is in the name, so a ScienceWorld and an ALFWorld job of one agent queued together keep their own commands
commands="$DATA_ROOT/logs/${suffix}_${environment}_$kind.txt"
if [ "$kind" = episodes ]; then
  hours=8
  cat > "$commands" <<CMD
$run --config runs/pilot_sw_long.yaml -o run_id=pilot_sw_long_$suffix -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o tasks=$DATA_ROOT/catalogs/scienceworld_pilot.parquet -o suite.cap_per_type=2 -o sampling.max_tokens=$max_tokens -o workers=16
CMD
elif [ "$kind" = short ]; then
  hours=3
  cat > "$commands" <<CMD
$run --config runs/b2_sw_cutoff.yaml -o run_id=b2_sw_cutoff_$suffix -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$max_tokens -o workers=16
$run --config runs/b2_sw_short_plain.yaml -o run_id=b2_sw_short_plain_$suffix -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$max_tokens -o workers=16
CMD
elif [ "$kind" = probes ]; then
  hours=3
  cat > "$commands" <<CMD
$recovery_command
$run --config runs/pilot_recovery.yaml -o run_id=${compounding_run}_$suffix -o probes=$probe_items/compounding.jsonl$env_option -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$max_tokens -o workers=8
CMD
elif [ "$kind" = recovery ]; then
  hours=2
  cat > "$commands" <<CMD
$recovery_command
CMD
elif [ "$kind" = state-deferred ]; then
  hours=3
  cat > "$commands" <<CMD
$state_command
$deferred_command
CMD
elif [ "$kind" = state ]; then
  hours=2
  cat > "$commands" <<CMD
$state_command
CMD
elif [ "$kind" = deferred ]; then
  hours=2
  cat > "$commands" <<CMD
$deferred_command
CMD
elif [ "$kind" = static ]; then
  hours=1
  [ "$thinking" = True ] && static_max_tokens=$max_tokens || static_max_tokens=1024
  cat > "$commands" <<CMD
cluster/run.sh . -m core.run --config runs/b3_static.yaml -o run_id=b3_static_$suffix -o agents='[$agent]' -o endpoint.file=\$ENDPOINT -o sampling.max_tokens=$static_max_tokens -o workers=32
CMD
else
  echo "unknown kind '$kind': use episodes, probes, recovery, state-deferred, state, deferred, short or static" >&2; exit 1
fi
if [ -n "${SLURM_MAX_HOURS:-}" ] && [ "$hours" -gt "$SLURM_MAX_HOURS" ]; then
  echo "asking for $SLURM_MAX_HOURS of the $hours hours that $kind take; run the same command again to continue" >&2
  hours=$SLURM_MAX_HOURS
fi
sbatch --account "$SLURM_ACCOUNT" --partition "$SLURM_PARTITION" \
  --gres="gpu:${SLURM_GPU_TYPE:+$SLURM_GPU_TYPE:}${GPUS:-1}" --cpus-per-task="${SLURM_CPUS:-16}" --mem="${SLURM_MEM:-96G}" \
  --time="$hours:00:00" --job-name "$suffix-$environment-$kind" --output "$DATA_ROOT/logs/slurm-%j.out" \
  cluster/serve_and_run.sbatch "${base##*/}" "$base" "$commands" "$@"
