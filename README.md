# Beyond retinotopy: exploiting native visual representations in cortical neuroprostheses for vision loss remediation

Luca Baroni, Martin Picek, Saumil Patel, Andreas S. Tolias and Jan Antolik

This repository contains the code and results for experiments testing how accurately a model can predict a V1 neuron's response to a natural image given its retinotopic position and preferred orientation.

## Figure 1 · Natural vision and cortical prostheses

[![Figure 1. Schematic of natural V1 responses and how retinotopic position and orientation preference can guide cortical stimulation.](figures/figure1.png)](figures/figure1.png)

## Figure 2 · Macaque V1

[![Figure 2. Architecture, cross-animal prediction accuracy, MEIs and grating size tuning.](figures/figure2.png)](figures/figure2.pdf)

BRCNN had the highest mean CCnorm on both macaques. Panel E shows how its response changes with grating radius across 458 neurons. The accuracy and MEI panels use BRCNN seed 6, and the size-tuning panel uses seed 5.

## Figure 4 · Stimulation fidelity on handwritten digits

![Figure 4B excerpt showing target V1 responses to digits 5 and 0, with stimulation patterns and evoked responses for BRCNN and retinotopic stimulation.](figures/figure4-mnist-comparison.png)

Across the 30 MNIST digits, BRCNN stimulation had the highest mean per-image correlation with the natural-vision target, and retinotopic stimulation had the lowest (Figure 4C). Figure 4B shows two example digits at the calibrated stimulation intensities of 0.10 for BRCNN and 0.025 for retinotopic stimulation.

## Reproduce the results on CPU

Clone the cleanup branch. Run the following commands from its root with Python 3.9. The analysis uses the bundled predictions, trial statistics, MEIs, grating responses and perturbation correlations.

```bash
git clone --branch codex/manuscript-cleanup --single-branch https://github.com/lucabaroni/brcnn-cortical-prostheses.git
cd brcnn-cortical-prostheses
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m experiments.encoding.accuracy macaque
python -m experiments.encoding.accuracy simulation
python -m experiments.encoding.size_summary
python -m experiments.encoding.plot_panels macaque recomputed/figure2-panels.pdf
python -m experiments.encoding.plot_panels simulation recomputed/figure3-panels.pdf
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

**Simulated V1 data.** For inference from images or retraining, request the LSV1M natural-image export from the paper's corresponding author and set `LSV1M_DATA` to its directory. Inference uses `all_multi_trial_stims55x55.npy`, its centered and non-centered preprocessed versions, and `all_multi_trial_resps.npy`. Training also uses the single-trial images and excitatory/inhibitory L2/3 responses. The [preprocessing script](experiments/training/preprocess_simulation.py) writes the standardized arrays alongside the raw export. The final analyses above use only files included in this branch.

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

**Model fits.** Run the following on a CUDA machine with the applicable raw dataset. The refit command lists each macaque checkpoint, including the supplementary seeds, and the simulated BCNN. The simulation command covers the main BRCNN, map-error BRCNN and energy model. The fitting scripts read the saved configuration for the selected checkpoint.

```bash
python -m experiments.training.refit --help
python -m experiments.training.refit macaque_brcnn
python -m experiments.training.refit simulation_bcnn
python -m experiments.training.simulation simulation_brcnn
```
