"""Measure the 458 macaque readout locations and preferred grating orientations."""

import numpy as np


def measure(model, output, device=None):
    """Supply the 93-pixel all-neuron reference model in the archived neuron order."""
    from classical_exps.functions.experiments import (
        get_all_grating_parameters,
        get_preferred_position,
    )

    options = dict(
        h5_file=str(output),
        all_neurons_model=model.eval(),
        neuron_ids=np.arange(458),
        device=device,
        img_res=[93, 93],
        pixel_min=-1.7876,
        pixel_max=2.1919,
    )
    get_preferred_position(**options, dot_size_in_pixels=4, num_dots=200000, seed=0)
    get_all_grating_parameters(**options, spatial_frequencies=np.linspace(1, 7, 25))
