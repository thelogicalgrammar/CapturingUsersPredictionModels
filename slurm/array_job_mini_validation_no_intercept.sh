#!/bin/bash
#SBATCH -p rome
#SBATCH --array=0-49  # Number of jobs. Should be 1/4 of #lines in the manifest.
#SBATCH --cpus-per-task=16  # Minimum allocation. Might make sense to up this to 128 (on thin node) for file transfers.
#SBATCH --time=05:00
#SBATCH --requeue  # Resubmit job if crashed due to system
#SBATCH --output=logs/job_%A_%a.out
#SBATCH --error=logs/job_%A_%a.err

# Small cluster smoke-test for the "univariate_no_intercept" design: a
# sparse grid (5 deviations x 10 replicates, all 4 parameters) through
# experiment.py, meant to be spot-checked against the full archived results
# rather than to reproduce the paper's figures. Generate the manifest first
# with:
#
#   python slurm/generate_independent_data_parameter_file.py \
#       --experiment-design univariate_no_intercept \
#       --output slurm/tmp/mini_validation_no_intercept.txt \
#       --deviations -30 -15 0 15 30 \
#       --replicates 0-9
#
# Each manifest line is "param value k replicate scaling deviation"; k and
# scaling are always 1 and 1k for this design and are not passed on, since
# experiment.py's --experiment-design mode only supports univariate (k=1).
# Output goes to results/mini_validation/univariate_no_intercept/ (one CSV
# per run, same as the full-scale path) so it never mixes with a full run's
# output. Merge with slurm/compile_dimensionality_results.py (it only
# globs+concatenates, so it works unchanged on any per-run output
# directory, not just the multivariate design):
#
#   python slurm/compile_dimensionality_results.py \
#       --runs-dir results/mini_validation/univariate_no_intercept \
#       --output results/mini_validation/univariate_no_intercept.csv
#
# See slurm/plot_mini_validation_check.py to compare the compiled file
# against an archived reference CSV.

# Load suitable modules
module purge
module load 2025
module load OpenBLAS/0.3.29-GCC-14.2.0
module load Python/3.13.1-GCCcore-14.2.0

# Load virtualenvironment with appropriate libraries
source ~/env/bin/activate

# Thread control
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

MANIFEST=~/CapturingUsersPredictionModels/slurm/tmp/mini_validation_no_intercept.txt
OUTPUT_DIR=~/CapturingUsersPredictionModels/results/mini_validation/univariate_no_intercept

# Batch of 4 instances to run in this task
# Start-line for batch (notice 1-indexing)
START_LINE=$((SLURM_ARRAY_TASK_ID * 4 + 1))
PARAMS=()
for i in {0..3}; do
    PARAMS[$i]=$(sed -n "$((START_LINE + i))p" "$MANIFEST")
done

# Run experiment batch (4 processes in parallel!)
for i in {0..3}; do
    if [ -n "${PARAMS[$i]}" ]; then
        read -r PARAM VALUE K REPLICATE SCALING DEVIATION <<< "${PARAMS[$i]}"
        python experiment.py "$PARAM" "$VALUE" \
            --experiment-design univariate_no_intercept \
            --base-seed 6 \
            --scan-deviation "$DEVIATION" \
            --replicate "$REPLICATE" \
            --output-dir "$OUTPUT_DIR" &
    fi
done

wait

echo "Job $SLURM_ARRAY_TASK_ID completed"
