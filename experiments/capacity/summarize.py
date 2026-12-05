"""Compare source and cross-subject correlations in the original macaque sweep."""

from pathlib import Path
import pandas as pd

runs = pd.read_csv(Path(__file__).with_name("runs.csv"))
print(runs.groupby(["layers", "hidden_kern"])[["source_test", "target_test"]].median())
print(
    runs.loc[
        runs.id == "cvhs4v6t",
        ["id", "layers", "hidden_kern", "source_test", "target_test"],
    ]
)
