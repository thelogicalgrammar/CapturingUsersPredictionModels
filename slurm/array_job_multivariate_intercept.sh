#!/bin/bash
#SBATCH -p rome
#SBATCH --array=0-2249  # Number of jobs. Should be 1/4 of #lines in the manifest.
#SBATCH --cpus-per-task=16  # Minimum allocation. Might make sense to up this to 128 (on thin node) for file transfers.
#SBATCH --time=05:00
#SBATCH --requeue  # Resubmit job if crashed due to system
#SBATCH --output=logs/job_%A_%a.out
#SBATCH --error=logs/job_%A_%a.err

# Runs the "multivariate_intercept" independent-data design through
# experiment_dimensionality.py (k > 1). Generate the manifest first with:
#
#   python slurm/generate_independent_data_parameter_file.py \
#       --experiment-design multivariate_intercept \
#       --output slurm/tmp/parameters_multivariate_intercept.txt
#
# Each manifest line is "param value k replicate scaling deviation"; the
# multivariate_intercept design always uses scaling=sqrtk and k from
# dimensionality_config.N_COVARIATES (2, 4, 8, 16, 32).
#
# experiment_dimensionality.py writes one atomic CSV per run under
# results/dim_runs/ instead of appending to a shared file (rows for
# different k carry different extra columns). Once all jobs finish,
# merge them with:
#
#   python slurm/compile_dimensionality_results.py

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

MANIFEST=~/CapturingUsersPredictionModels/slurm/tmp/parameters_multivariate_intercept.txt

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
            --scan-deviation "$DEVIATION" &
    fi
done

wait

echo "Job $SLURM_ARRAY_TASK_ID completed"
