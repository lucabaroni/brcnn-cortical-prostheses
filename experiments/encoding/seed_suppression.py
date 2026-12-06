"""Count BRCNN fits with more than 5% suppression in each macaque."""

from pathlib import Path

import numpy as np


def main():
    with np.load(Path(__file__).with_name("macaque_seed_curves.npz")) as data:
        for subject in np.unique(data["subject"]):
            seeds = []
            for seed, response, eligible in zip(data["seed"], data["response"], data["eligible"]):
                curves = response[eligible & (data["subject"] == subject)]
                population = (curves / curves.max(axis=1, keepdims=True)).mean(axis=0)
                suppression = 1 - population[-1] / population.max()
                if suppression > 0.05:
                    seeds.append(int(seed))
            print(f"Macaque {subject}: {len(seeds)} of {len(data['seed'])} seeds exceeded 5% ({seeds})")


if __name__ == "__main__":
    main()
