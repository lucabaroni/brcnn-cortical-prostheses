"""Fixed-readout model families used in the paper."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from models import BRCNN_no_scaling, EnergyModel, Encoder_no_scale
from neuralpredictors.layers.cores.conv2d import Stacked2dCore


def model_config(config):
    return {
        k: config[k]
        for k in [
            "layers",
            "hidden_kern",
            "input_kern",
            "hidden_channels",
            "upsampling",
            "num_rotations",
            "gamma_input",
            "gamma_hidden",
            "init_sigma_range",
            "rot_eq_batch_norm",
            "depth_separable",
            "do_not_sample",
            "freeze_positions_and_orientations",
        ]
    }


class FixedPositionReadout(nn.Module):
    """Sample one shared scalar map; position is the only neuron-specific quantity."""

    def __init__(self, positions):
        super().__init__()
        assert positions.ndim == 2 and positions.shape[1] == 2
        self.register_buffer("positions", positions.detach().clone())

    def forward(self, x, data_key=None, **kwargs):
        assert x.ndim == 4 and x.shape[1] == 1
        grid = self.positions[None, :, None, :].expand(len(x), -1, -1, -1)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="border", align_corners=True
        )[:, 0, :, 0]

    def regularizer(self, data_key=None):
        return self.positions.new_zeros(())


class StableEnergy(EnergyModel):
    """Historical shared-parameter energy model with finite sqrt derivative at zero."""

    def __init__(self, *args, input_offset=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("input_offset", torch.tensor(float(input_offset)))
        if self.nonlinearity_name == "square_root":
            self.nonlinearity = lambda x: torch.sqrt(x.clamp_min(1e-12))

    def forward(self, x, **kwargs):
        return super().forward(x - self.input_offset, **kwargs)


class PositiveScale(nn.Module):
    """Positive shared output gain, initialized to the supplied physical gain."""

    def forward(self, x):
        return F.softplus(x)

    def right_inverse(self, x):
        if not bool(torch.all(x > 0)):
            raise ValueError("Initial output gain must be positive")
        return x + torch.log(-torch.expm1(-x))


def build(config, data, device):
    torch.manual_seed(config["seed"])
    prefs = data["preferences"]
    n = len(prefs)
    info = {
        "all_sessions": {
            "input_dimensions": (1, 1, 46, 46),
            "input_channels": 1,
            "output_dimension": n,
        }
    }
    family = config["family"]
    if family == "brcnn":
        model = BRCNN_no_scaling(
            {}, seed=config["seed"], data_info=info, **model_config(config)
        )
    elif family == "cnn":
        assert (
            config["output_channels"] == 1
            and config["readout_type"] == "fixed_position_only"
        )
        core = Stacked2dCore(
            input_channels=1,
            hidden_channels=[config["feature_channels"]] * (config["layers"] - 1)
            + [config["output_channels"]],
            input_kern=config["input_kern"],
            hidden_kern=config["hidden_kern"],
            layers=config["layers"],
            stack=-1,
            gamma_input=config.get("gamma_input", 0.001),
            gamma_hidden=config.get("gamma_hidden", 0.0),
            input_regularizer="LaplaceL2norm",
            depth_separable=False,
        )
        # Deliberately never pass orientations to the CNN readout.
        return Encoder_no_scale(core, FixedPositionReadout(prefs[:, :2])).to(device)
    elif family == "energy":
        model = StableEnergy(
            {},
            seed=config["seed"],
            data_info=info,
            positions_x=prefs[:, 1],
            positions_y=prefs[:, 0],
            orientations=-prefs[:, 2] * math.pi,
            sigma_x_init=config["sigma_x_init"],
            sigma_y_init=config["sigma_y_init"],
            f_init=config["f_init"],
            filter_scale_init=config["filter_scale_init"],
            final_scale_init=1.0,
            resolution=(46, 46),
            xlim=(-1.335, 1.335),
            ylim=(-1.335, 1.335),
            common_rescaling=True,
            keep_fixed_pos_and_ori=True,
            nonlinearity=config["nonlinearity"],
            pnl_vmin=-10,
            pnl_vmax=10,
            pnl_nbis=50,
            pnl_smooth_reg_weight=0.0,
            input_offset=data["energy_input_offset"],
        )
        if config.get("positive_output_gain", False):
            if config["nonlinearity"] != "square_root":
                raise ValueError("Monotonic energy variant requires square_root output")
            torch.nn.utils.parametrize.register_parametrization(
                model, "final_scale", PositiveScale()
            )
        return model.to(device)
    else:
        raise ValueError(family)
    with torch.no_grad():
        model.readout["all_sessions"].mu[0, 0, :, 0, :].copy_(prefs)
    for parameter in model.readout.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def regularizer(model, family):
    return (
        model.core.regularizer()
        if family != "energy"
        else next(model.parameters()).new_zeros(())
    )


def shared_state(state, family):
    """Transfer only shared parameters, preserving new subject's fixed preferences."""
    if family in ["brcnn", "cnn"]:
        return {k: v for k, v in state.items() if k.startswith("core.")}
    return {
        k: v
        for k, v in state.items()
        if not k.startswith(("positions_", "orientations", "meshgrid_"))
    }


def fixed_geometry(model, family):
    if family == "cnn":
        return model.readout.positions.detach().clone()
    if family == "brcnn":
        return model.readout["all_sessions"].mu.detach().clone()
    return (
        torch.stack([model.positions_x, model.positions_y, model.orientations], -1)
        .detach()
        .clone()
    )
