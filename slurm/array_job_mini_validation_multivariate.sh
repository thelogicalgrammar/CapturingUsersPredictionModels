#!/bin/bash
#SBATCH -p rome
#SBATCH --array=0-49  # Number of jobs. Should be 1/4 of #lines in the manifest.
#SBATCH --cpus-per-task=16  # Minimum allocation. Might make sense to up this to 128 (on thin node) for file transfers.
#SBATCH --time=05:00
#SBATCH --requeue  # Resubmit job if crashed due to system
#SBATCH --output=logs/job_%A_%a.out
#SBATCH --error=logs/job_%A_%a.err

# Small cluster smoke-test for the "multivariate_intercept" design: a sparse
# grid (5 deviations x all 5 covariate counts x 2 replicates, all 4
# parameters) through experiment_dimensionality.py (k > 1), meant to be
# spot-checked against the full archived results rather than to reproduce
# the paper's figures. Generate the manifest first with:
#
#   python slurm/generate_independent_data_parameter_file.py \
#       --experiment-design multivariate_intercept \
#       --output slurm/tmp/mini_validation_multivariate.txt \
#       --deviations -20 -10 0 10 20 \
#       --n-covariates 2 4 8 16 32 \
#       --replicates 0-1
#
# Each manifest line is "param value k replicate scaling deviation"; the
# multivariate_intercept design always uses scaling=sqrtk. Output goes to
# results/mini_validation/multivariate_intercept/ (one CSV per run, same as
# the full-scale path, since rows for different k carry different extra
# columns) so it never mixes with a full run's output. Merge with
# slurm/compile_dimensionality_results.py (it only globs+concatenates, so
# it works unchanged on this smaller directory):
#
#   python slurm/compile_dimensionality_results.py \
#       --runs-dir results/mini_validation/multivariate_intercept \
#       --output results/mini_validation/multivariate_intercept.csv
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

MANIFEST=~/CapturingUsersPredictionModels/slurm/tmp/mini_validation_multivariate.txt
OUTPUT_DIR=~/CapturingUsersPredictionModels/results/mini_validation/multivariate_intercept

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
        python experiment_dimensionality.py "$PARAM" "$VALUE" "$K" "$REPLICATE" "$SCALING" \
            --experiment-design multivariate_intercept \
            --base-seed 6 \
            --scan-deviation "$DEVIATION" \
            --output-dir "$OUTPUT_DIR" &
    fi
done

wait

echo "Job $SLURM_ARRAY_TASK_ID completed"
