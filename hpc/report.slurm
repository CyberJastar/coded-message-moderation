#!/bin/bash
# Post how the run ended to REPORT_WEBHOOK (hpc/report.sh). hpc/generate.sh queues this only when REPORT_WEBHOOK is
# set, and it runs no matter how the earlier jobs ended. Needs internet on the compute node. It doesn't need a GPU,
# so give it any partition your account can use.
#SBATCH --job-name=dm-report
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=hpc/logs/%x-%j.out
# Your cluster's settings: uncomment and fill these in (##SBATCH lines are ignored), or set SBATCH_PARTITION /
# SBATCH_ACCOUNT / SBATCH_QOS before submitting.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --qos=<qos>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
bash hpc/report.sh
