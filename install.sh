source "$(conda info --base)/etc/profile.d/conda.sh"
set -e

ENV_NAME="turbOS"
conda init
conda activate "$ENV_NAME"

pip install -e .

python -m ipykernel install \
    --user \
    --name "$ENV_NAME" \
    --display-name "Python ($ENV_NAME)"