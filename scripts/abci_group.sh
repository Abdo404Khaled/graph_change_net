#!/bin/bash
#PBS -l select=1
#PBS -j oe
# One command of a group of reproduce.yaml per array index (the whole group without an array).
# Submitted by scripts/abci_queue.sh. Finished commands are skipped, so it can be resubmitted.
set -euo pipefail
: "${GROUP:?usage: see scripts/abci_queue.sh}"

cd "${PBS_O_WORKDIR}"
source /etc/profile.d/modules.sh
module load python/3.12/3.12.9
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export TQDM_MININTERVAL=30

index="${PBS_ARRAY_INDEX:-}"
mkdir -p logs
log="logs/${GROUP}${index:+_${index}}.log"
{
  echo "job ${PBS_JOBID} on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null || true
} | tee "${log}"
python reproduce.py "${GROUP}" --resume ${index:+--index "${index}"} 2>&1 | tee -a "${log}"
