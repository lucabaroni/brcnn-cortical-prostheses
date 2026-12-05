# Beyond retinotopy

Code and results for the visual encoding experiments in *Beyond retinotopy: exploiting native visual representations in cortical neuroprostheses for vision loss remediation*, by Luca Baroni, Martin Picek, Saumil Patel, Andreas S. Tolias and Jan Antolik. The paper asks how accurately a model can predict a V1 neuron's response to a natural image given its retinotopic position and preferred orientation. This branch follows the [updated manuscript](https://github.com/lucabaroni/BRCNN_stim_paper/tree/217bce9ef8e3f3de8dc64630e5a8481280c55d03). [Preprint and citation](https://doi.org/10.1101/2025.11.03.684808)

## Experiment index

| Paper | Experiment | Code and saved results |
| --- | --- | --- |
| Fig. 2B–C | Natural-image prediction in 238 training and 220 held-out macaque neurons, using 75 test images per animal. BRCNN, energy, position-only BCNN and one-layer BRCNN. | [Accuracy and image jackknife](experiments/encoding/accuracy.py) · [scores](experiments/encoding/macaque_scores.csv) · [paired comparisons](experiments/encoding/macaque_comparisons.csv) · [per-neuron CCnorm](experiments/encoding/macaque_neurons.csv) |
| Fig. 2D–E | Maximally exciting images (MEIs) for neurons 0, 72 and 79. Disk-grating size tuning across both macaques. | [MEI optimization and image archives](experiments/encoding/) · [458-neuron measurements](experiments/encoding/macaque_size.h5) · [size-tuning curves](experiments/encoding/size_tuning.csv) |
| Fig. 3D–E | Natural-image prediction in 25,000 training and 21,875 held-out simulated V1 neurons, using 250 images with 100 repeats. BRCNN, energy and BCNN. | [Model inference](experiments/encoding/simulation_predictions.py) · [scores](experiments/encoding/simulation_scores.csv) · [paired comparisons](experiments/encoding/simulation_comparisons.csv) · [per-neuron CCnorm](experiments/encoding/simulation_neurons.csv) |
| Fig. 3F–G | MEIs for neurons 0, 1 and 2. BRCNN size tuning in 100 held-out neurons (80 excitatory, 20 inhibitory). | [MEI optimization](experiments/encoding/models_and_meis.py) · [BCNN multi-start optimization](experiments/encoding/bcnn_multistart.py) · [grating experiment](experiments/encoding/simulation_size.py) · [measurements](experiments/encoding/simulation_size.npz) |
| Supplement, model capacity | Cross-animal generalization by BRCNN depth and hidden kernel size. The representative seven-layer, kernel-nine fit scored 0.519 on source neurons and 0.257 on target neurons (trial-averaged Pearson correlation). | [73 original sweep runs and run links](experiments/capacity/runs.csv) · [depth-by-kernel medians](experiments/capacity/depth_kernel_interaction.csv) · [analysis](experiments/capacity/summarize.py) |
| Fig. S1 | Gaussian and fixed-size errors in position, orientation or both, on held-out neurons, with 20 paired draws per nonzero level. | [Perturbation inference](experiments/map_errors/infer.py) · [noise-ceiling correction](experiments/map_errors/score.py) · [Gaussian results](experiments/map_errors/gaussian_ccnorm_scores.csv) · [fixed-size results](experiments/map_errors/fixed_ccnorm_scores.csv) |
| Methods | Macaque sparse-noise and grating preference estimates, fixed simulated-neuron readouts, and fitting the encoding models. | [Preference measurements](data/macaque_preferences.h5) · [estimation procedure](experiments/encoding/preferences.py) · [fitting code](experiments/training/) · [fitted checkpoints](checkpoints/) |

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

The accuracy and size summaries regenerate the CSVs in [encoding](experiments/encoding/). The plotting commands write the measured panels and the combined S1 figure under `recomputed/`. Each accuracy estimate divides a neuron's trial-averaged Pearson correlation by its estimated noise ceiling. Whiskers are 95% image-jackknife intervals. Comparisons use paired image deletions and Holm correction. S1 shading gives the central 95% range across perturbation draws.

### Figure 2 · Macaque V1

[![Figure 2. Architecture, cross-animal prediction accuracy, MEIs and grating size tuning.](figures/figure2.png)](figures/figure2.pdf)

The accuracy and MEI panels use BRCNN seed 6. The size-tuning panel uses seed 5. The training animal contributed 237 eligible neurons to CCnorm and the held-out animal contributed all 220. The 458-neuron size-tuning archive contains 40 logarithmically spaced radii from 0.01° to 2°. Methods describes nine. The archived curves and the plotting code use the measured 40.

### Figure 3 · Simulated V1

[![Figure 3. Simulation framework and encoding results for held-out images and neurons.](figures/figure3.png)](figures/figure3.pdf)

Panels D–G use BRCNN core v8, the January 2025 energy fit and BCNN trial 10. Mean held-out CCnorm is 0.613 for BRCNN, 0.367 for energy and 0.368 for BCNN. Panels A–C are the manuscript's framework illustration.

### Figure S1 · Errors in neuron preferences

[![Figure S1. Encoding accuracy under Gaussian and fixed-size errors in macaque and simulated V1.](figures/figureS1.png)](figures/figureS1.pdf)

At the largest combined Gaussian error (2° radial RMS and 90° orientation SD), macaque BRCNN falls from 0.402 to 0.064 and simulated BRCNN from 0.612 to 0.009. S1 uses three macaque refits per model family and one fit per family for simulated V1. The separate checkpoint names in the archive identify these fits.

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

**Provenance.** The recovered macaque readout archive records the 93 × 93 grid, 4-pixel dots and 25 grating frequencies from 1 to 7 cycles/degree. Methods gives 1.1–8.0. The archive identifies the measurement procedure but omits the identity of the upstream fitted reference model. The supplied readouts support exact downstream evaluation. The Figure 2 BRCNN checkpoint records six layers and hidden kernel seven, and Figure 3 core v8 records input kernel three. These differ from the architecture descriptions in Methods. The loaders use the saved checkpoint configurations. [Macaque preference provenance](data/macaque_preferences.json)
