# Beyond Retinotopy:<br>Exploiting Native Visual Representations in Cortical Neuroprostheses for Vision Loss Remediation

Luca Baroni, Martin Picek, Saumil Patel, Andreas S. Tolias and Jan Antolik

This repository contains the code and results for experiments testing how accurately a model can predict a V1 neuron's response to a natural image given its retinotopic position and preferred orientation. The [companion stimulation repository](https://github.com/lucabaroni/beyond-retinotopy-stimulation) contains the code and setup instructions for the cortical stimulation experiments.

[![Schematic of natural V1 responses and how retinotopic position and orientation preference can guide cortical stimulation.](figures/cortical-prosthesis-overview.png)](figures/cortical-prosthesis-overview.png)

[![Architecture, cross-animal prediction accuracy, MEIs and grating size tuning.](figures/figure2.png)](figures/figure2.pdf)

![Target V1 responses to digits 5 and 0, with stimulation patterns and evoked responses for BRCNN and retinotopic stimulation.](figures/figure4-mnist-comparison.png)

## Reproduce the results on CPU

Clone the repository. Run the following commands from its root with Python 3.9. The analysis uses the bundled predictions, trial statistics, MEIs, grating responses and perturbation correlations.

```bash
git clone https://github.com/lucabaroni/brcnn-cortical-prostheses.git
cd brcnn-cortical-prostheses
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m experiments.encoding.accuracy macaque
python -m experiments.encoding.accuracy simulation
python -m experiments.encoding.size_summary
python -m experiments.encoding.seed_suppression
python -m experiments.encoding.plot_panels macaque recomputed/macaque-panels.pdf
python -m experiments.encoding.plot_panels simulation recomputed/simulation-panels.pdf
python -m experiments.capacity.summarize
python -m experiments.map_errors.score gaussian
python -m experiments.map_errors.score fixed
python -m experiments.map_errors.score combined
```

## Run the fitted models or repeat training

For neural-network inference and fitting, use the historical Python 3.9 / PyTorch 1.13 environment. The full setup uses Python 3.9, pip and Git on Linux. CUDA jobs require a compatible NVIDIA driver. Start in a shell outside the analysis virtual environment.

```bash
./setup_environment.sh
source .venv-models/bin/activate
```

**Macaque data.** Download and unpack the public archive. Point `MACAQUE_DATA` at the directory containing `images/`, `train/` and `test/`. The prediction command loads all four fitted models and checks each animal's predictions against the saved arrays.

```bash
curl -fL https://figshare.com/ndownloader/files/40805201 -o v1_data.zip
unzip -q v1_data.zip
export MACAQUE_DATA="$PWD/v1_data"
python -m experiments.encoding.macaque_predictions
```

**Simulated V1 data.** For inference from images or retraining, request the LSV1M natural-image export from the paper's corresponding author and set `LSV1M_DATA` to its directory. Inference uses `all_multi_trial_stims55x55.npy`, its centered and non-centered preprocessed versions, and `all_multi_trial_resps.npy`. Training also uses the single-trial images and excitatory/inhibitory L2/3 responses. The [preprocessing script](experiments/training/preprocess_simulation.py) writes the standardized arrays alongside the raw export. The final analyses above use only files included in the repository.

```bash
export LSV1M_DATA=/path/to/lsv1m-export
export PAPER_DEVICE=cuda:0
python -m experiments.encoding.simulation_predictions
python -m experiments.map_errors.infer --device cuda:0 --output recomputed/map-inference
python -m experiments.map_errors.score gaussian --archive recomputed/map-inference
python -m experiments.map_errors.score fixed --archive recomputed/map-inference
python -m experiments.map_errors.score combined
```

**Visual probes.** The MEI and grating commands use the bundled weights and preferences. Run the single-start simulated MEIs before the BCNN multi-start command. Fresh measurements go under `recomputed/`. Pass `--remeasure-preferences` to the macaque size experiment to repeat the full-field grating search and receptive-field center fits before measuring the curves.

```bash
python -m experiments.encoding.models_and_meis macaque
python -m experiments.encoding.models_and_meis simulation
python -m experiments.encoding.bcnn_multistart
python -m experiments.encoding.macaque_size
python -m experiments.encoding.simulation_size
```

**Model fits.** Run the following on a CUDA machine with the applicable raw dataset. The [macaque model-selection table](experiments/training/macaque_selection.csv) records the configurations and validation scores for all 40 trials per model family. The [size-tuning table](experiments/encoding/macaque_seed_summary.csv) gives results for each of the ten BRCNN initializations, separately for the training macaque (31) and held-out macaque (30). The simulation command covers the main BRCNN, map-error BRCNN and energy model. The fitting scripts read the saved configuration for the selected checkpoint.

```bash
python -m experiments.training.macaque_selection brcnn 19
python -m experiments.training.refit --help
python -m experiments.training.refit macaque_brcnn --seed 6
python -m experiments.training.refit simulation_bcnn
python -m experiments.training.simulation simulation_brcnn
```
