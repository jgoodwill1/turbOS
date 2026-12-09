#!/usr/bin/env bash
source "$(conda info --base)/etc/profile.d/conda.sh"
set -e

ENV_NAME="turbOS"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Updating $ENV_NAME"
    conda env update \
        -n "$ENV_NAME" --solver=libmamba \
        -f env.yml \
        --prune
else
    echo "Creating $ENV_NAME"
    conda env create \
        -f env.yml
fi

conda activate "$ENV_NAME"

pip install -e .

python -m ipykernel install \
    --user \
    --name "$ENV_NAME" \
    --display-name "Python ($ENV_NAME)"

echo "Environment ready."
