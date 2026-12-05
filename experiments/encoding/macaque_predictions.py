"""Recompute the image predictions for Figure 2 from the Figshare archive."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.transform import rescale
import torch

from .models_and_meis import DATA, MAC_NAMES, macaque


def images_for_subject(subject, normalization):
    stats = json.loads((DATA / "normalization.json").read_text())[normalization]
    ids = np.array(json.loads((DATA / "held_out_macaque_ids.json").read_text()))
    if subject == 31:
        ids = np.setdiff1d(np.arange(458), ids)
    image_ids = np.load(DATA / f"macaque_{subject}.npz")["image_ids"]
    folder = Path(os.environ["MACAQUE_DATA"]) / "images"
    images = []
    for image_id in image_ids:
        with Image.open(folder / f"{image_id:06d}.png") as image:
            pixels = np.asarray(image.convert("L"), dtype=np.float32)[70:-70, 70:-70]
        images.append(
            rescale(
                pixels, 0.5, mode="reflect", anti_aliasing=False, preserve_range=True
            )
        )
    batch = (np.stack(images) - stats["image_mean"]) / stats["image_std"]
    return torch.from_numpy(batch[:, None]), ids, image_ids


if __name__ == "__main__":
    device = os.environ.get("PAPER_DEVICE", "cpu")
    for subject in [31, 30]:
        with np.load(DATA / f"macaque_{subject}.npz") as reference:
            for name, norm in zip(
                MAC_NAMES, ["early", "one", "comparison", "comparison"]
            ):
                images, ids, _ = images_for_subject(subject, norm)
                model = macaque(name, ids)[0].to(device)
                with torch.no_grad():
                    pred = torch.cat(
                        [
                            model(x.to(device), data_key="all_sessions").cpu()
                            for x in images.split(8)
                        ]
                    )
                np.testing.assert_allclose(
                    pred.numpy(), reference[name], rtol=5e-4, atol=5e-5
                )
                print(subject, name, "predictions verified")
