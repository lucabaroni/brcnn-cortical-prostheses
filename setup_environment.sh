#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
interpreter="${PYTHON39:-python3.9}"
env_dir="${BRCNN_ENV:-$PWD/.venv-models}"
"$interpreter" -c 'import sys; assert sys.version_info[:2] == (3, 9), "Use Python 3.9"'
"$interpreter" -m venv "$env_dir"
source "$env_dir/bin/activate"
export PIP_SRC="$VIRTUAL_ENV/src"
python -m pip install --upgrade "pip<26" wheel "setuptools<81"
python -m pip install torch==1.13.1 torchvision==0.14.1
python -m pip install -r requirements.txt scikit-image==0.19.1 nnfabrik==0.2.1 datajoint==0.14.6 param==1.5.1 wandb==0.17.9 einops
python -m pip install 'git+https://github.com/CSNG-MFF/imagen.git@a4af248e161b896471d820f9f39e9374d99b1c69'
# These forks provide the layers and trainer used by the fitted checkpoints.
# Editable installs retain the nested packages in the historical distributions.
python -m pip install --no-deps -e 'git+https://github.com/lucabaroni/neuralpredictors.git@571c0b31f50c90596952129ec3c74f3c3ada4165#egg=neuralpredictors' \
    -e 'git+https://github.com/lucabaroni/nnvision.git@5d341b35ed9e3a7801629a73306ed27506a76701#egg=nnvision' \
    -e 'git+https://github.com/lucabaroni/featurevis_mod.git@38fc91a35c38fff9261210bb3b5c52b335420c6d#egg=featurevis' \
    -e 'git+https://github.com/lucabaroni/classical_exps.git@a8cba17e6025efb19bdd4379e28418e9fbb641b4#egg=classical_exps'
python -c 'from experiments.encoding.models_and_meis import macaque, simulation; from nnvision.training.trainers import nnvision_trainer; from classical_exps.functions.experiments import get_preferred_position'
