#!/bin/bash
# Create the Python 3.10 referral_pipeline environment and install requirements.
set -e
ENV_NAME="referral_pipeline"
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v conda >/dev/null || { echo "conda not found" >&2; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -qE "^${ENV_NAME}\s" || conda create -y -n "$ENV_NAME" python=3.10
conda activate "$ENV_NAME"
pip install --upgrade pip && pip install -r requirements.txt
echo "Done. Next: conda activate $ENV_NAME; export HF_TOKEN=hf_... (gated models)"
