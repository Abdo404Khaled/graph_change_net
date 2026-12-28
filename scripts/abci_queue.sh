#!/bin/bash
# Queue every open experiment on ABCI: downloads, caches, ablations, new datasets, baselines.
#
#   bash scripts/abci_queue.sh <ABCI group> [reproduce.yaml group ...]
#
# Without group names it queues all of them. The two download jobs run first; whatever needs
# their data waits for them. Results that exist are skipped, so running this again after a
# failure or a timeout only queues what is missing. DRY_RUN=1 prints the qsub commands.
# AFTER=<job id> makes the jobs wait for one that is already queued.
set -euo pipefail
account="${1:?usage: bash scripts/abci_queue.sh <ABCI group> [group ...]}"
shift
cd "$(dirname "$0")/.."

if [ -f /etc/profile.d/modules.sh ]; then
  source /etc/profile.d/modules.sh
  module load python/3.12/3.12.9
fi
source .venv/bin/activate
[ -n "${DRY_RUN:-}" ] || pip install --quiet -r requirements.txt

submit() {
  if [ -n "${DRY_RUN:-}" ]; then
    echo "qsub $*" >&2
    echo "job"
  else
    qsub "$@"
  fi
}

declare -A after
wanted=("$@")
[ ${#wanted[@]} -gt 0 ] || wanted=(data_dreem data_verbal_wm rotation_ablations rotation_simplesleepnet
                                   dod dod_ablations dod_baselines
                                   data_dreem_own dod_baselines_own verbal_wm)
for group in "${wanted[@]}"; do
  read -r pending total < <(python reproduce.py "${group}" --pending)
  if [ "${pending}" -eq 0 ]; then
    echo "${group}: all ${total} done"
    continue
  fi
  queue=rt_HG walltime=24:00:00 needs=""
  case "${group}" in
    data_dreem_own) queue=rt_HC needs=data_dreem ;;
    data_*) queue=rt_HC ;;
    dod_baselines_own) needs=data_dreem_own ;;
    dod*) needs=data_dreem ;;
    verbal_wm) needs=data_verbal_wm walltime=12:00:00 ;;
    rotation_*) walltime=16:00:00 ;;
  esac
  options=(-P "${account}" -q "${queue}" -l "walltime=${walltime}" -N "${group:0:15}" -v "GROUP=${group}")
  before="${after[${needs:-none}]:-${AFTER:-}}"
  if [ -n "${before}" ]; then
    options+=(-W "depend=afterok:${before}")
  fi
  if [[ "${group}" == data_* ]]; then
    id=$(submit "${options[@]}" scripts/abci_group.sh)
  elif [ "${total}" -eq 1 ]; then
    id=$(submit "${options[@]}" scripts/abci_group.sh)
  else
    id=$(submit "${options[@]}" -J "1-${total}" scripts/abci_group.sh)
  fi
  after[${group}]="${id}"
  echo "${group}: ${id}, ${pending} of ${total} to run${needs:+, after ${needs}}"
done
