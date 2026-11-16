# Copy to a local path outside Git and edit as needed.
export REPO=/workspace/lung-ct
export BASE=/workspace/unetrpp_lung_reproduction
export UPSTREAM="$BASE/upstream"
export VENV="$BASE/venv-py38"
export RAW=/workspace/lung_segmentation_data/MSD/Task06_Lung
# The parent of Task006_Lung, NOT Task006_Lung itself.
export PP="$BASE/preprocessed"
export WEIGHTS="$BASE/assets/model_final_checkpoint.model"
export RUNS="$BASE/runs"
export GPU=0
