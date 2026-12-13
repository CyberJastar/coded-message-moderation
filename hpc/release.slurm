#!/bin/bash
# Publish the run as a GitHub release (hpc/release.sh). hpc/generate.sh queues this when RELEASE_JOB=1, to run after
# the summarize job succeeds. Needs write access to the repository and internet on the compute node; if your cluster
# has no internet there, leave RELEASE_JOB unset and run
#   GEN_JOB=<generate job id> SUM_JOB=<summarize job id> bash hpc/release.sh
# on the login node instead. It doesn't need a GPU, so give it any partition your account can use.
#SBATCH --job-name=dm-release
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x-%j.out
# Your cluster's settings: uncomment and fill these in (##SBATCH lines are ignored), or set SBATCH_PARTITION /
# SBATCH_ACCOUNT / SBATCH_QOS before submitting.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --qos=<qos>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
bash hpc/release.sh
