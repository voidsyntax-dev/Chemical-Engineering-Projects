"""Shared loading, features and train/test splitting."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(HERE, "..", "crude-assays")
RESULTS = os.path.join(HERE, "results")

CUTS = ["naphtha", "kero", "diesel", "vgo", "residue"]
YIELDS = [f"{c}_yield_wt" for c in CUTS]
# naphtha sulfur is left out: it is a trace amount and barely affects value
SULFUR_CUTS = ["kero", "diesel", "vgo", "residue"]
SULFURS = [f"{c}_sulfur_wt" for c in SULFUR_CUTS]
TARGETS = YIELDS + SULFURS

LABELS = {
    "naphtha_yield_wt": "Naphtha yield",
    "kero_yield_wt": "Kerosene yield",
    "diesel_yield_wt": "Diesel yield",
    "vgo_yield_wt": "VGO yield",
    "residue_yield_wt": "Residue yield",
    "kero_sulfur_wt": "Kerosene sulfur",
    "diesel_sulfur_wt": "Diesel sulfur",
    "vgo_sulfur_wt": "VGO sulfur",
    "residue_sulfur_wt": "Residue sulfur",
}

EPS = 0.001  # wt% sulfur, keeps logs finite


def load(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "combined.csv"), encoding="utf-8-sig")
    # the four cheap tests are the only inputs, so rows missing one are dropped
    df = df.dropna(subset=["api", "sulfur_wt", "visc40_cst", "tan_mgkoh_g"]).reset_index(drop=True)
    return df


def features(df):
    """The four cheap lab tests, on scales where they behave roughly linearly."""
    return np.column_stack([
        df.api,
        np.log10(df.sulfur_wt + EPS),
        np.log10(df.visc40_cst),
        np.log10(df.tan_mgkoh_g + 0.01),
    ])


def to_model_space(df):
    """Targets as the models see them.

    Sulfur in a cut is learned as its ratio to whole-crude sulfur (which is
    measured), on a log scale. That ratio varies far less than the sulfur itself.
    """
    Y = np.empty((len(df), len(TARGETS)))
    for k, name in enumerate(TARGETS):
        v = df[name].to_numpy(float)
        if name in SULFURS:
            v = np.log((v + EPS) / (df.sulfur_wt.to_numpy() + EPS))
        Y[:, k] = v
    return Y


def from_model_space(P, df):
    """Back to wt%. Yields are made non-negative and rescaled to total 100."""
    out = np.array(P, float)
    ny = len(YIELDS)
    y = np.clip(out[..., :ny], 0, None)
    out[..., :ny] = 100 * y / y.sum(axis=-1, keepdims=True)
    s = df.sulfur_wt.to_numpy()[:, None]
    out[..., ny:] = np.clip(np.exp(out[..., ny:]) * (s + EPS) - EPS, 0, 12)
    return out


def from_model_space_column(v, df, j):
    """One target back to wt% (no rescaling), for the ends of an error bar."""
    if TARGETS[j] in YIELDS:
        return np.clip(v, 0, 100)
    return np.clip(np.exp(v) * (df.sulfur_wt.to_numpy() + EPS) - EPS, 0, 12)


def group_folds(groups, n_folds, seed):
    """Split so that every version of a crude lands in the same fold."""
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    fold_of = {g: i % n_folds for i, g in enumerate(unique)}
    fold = np.array([fold_of[g] for g in groups])
    for i in range(n_folds):
        yield np.where(fold != i)[0], np.where(fold == i)[0]
