"""The candidate predictors, from a one-variable rule of thumb up to ML.

Every model has fit(X, Y) and predict(X). Y may contain NaN (a crude with
almost no residue has no residue sulfur), so each target is fitted on the rows
that have it.
"""
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


class PerTarget:
    def __init__(self, make, columns=None):
        self.make, self.columns = make, columns

    def _x(self, X):
        return X if self.columns is None else X[:, self.columns]

    def fit(self, X, Y):
        self.models = []
        for k in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, k])
            self.models.append(self.make().fit(self._x(X)[ok], Y[ok, k]))
        return self

    def predict(self, X):
        return np.column_stack([m.predict(self._x(X)) for m in self.models])


class Average:
    """What you would guess knowing nothing about the crude."""

    def fit(self, X, Y):
        self.mean = np.nanmean(Y, axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean, (len(X), 1))


class GaussianProcess:
    """One GP per target. Also reports how unsure it is about each crude."""

    def fit(self, X, Y):
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        self.models = []
        for k in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, k])
            kernel = (ConstantKernel(1.0, (0.01, 100)) * Matern([2.0] * X.shape[1], (0.1, 100), nu=1.5)
                      + WhiteKernel(0.1, (0.005, 2)))
            gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0)
            self.models.append(gp.fit(Z[ok], Y[ok, k]))
        return self

    def predict(self, X, return_std=False):
        Z = self.scaler.transform(X)
        pairs = [m.predict(Z, return_std=True) for m in self.models]
        mean = np.column_stack([p[0] for p in pairs])
        if return_std:
            return mean, np.column_stack([p[1] for p in pairs])
        return mean


class Ensemble:
    """Average of the Gaussian process, extra trees and quadratic regression.

    The Gaussian process also supplies the "how unsure" figure.
    """

    def fit(self, X, Y):
        self.gp = GaussianProcess().fit(X, Y)
        self.others = [MODELS[name]().fit(X, Y) for name in ("Extra trees", "Quadratic regression")]
        return self

    def predict(self, X, return_std=False):
        mean, std = self.gp.predict(X, return_std=True)
        mean = (mean + sum(m.predict(X) for m in self.others)) / (1 + len(self.others))
        return (mean, std) if return_std else mean


MODELS = {
    "Average crude": Average,
    "API-gravity correlation": lambda: PerTarget(
        lambda: make_pipeline(PolynomialFeatures(2), Ridge(alpha=1e-3)), columns=[0]),
    "Nearest neighbours": lambda: PerTarget(
        lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(5, weights="distance"))),
    "Quadratic regression": lambda: PerTarget(
        lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=3.0))),
    "Extra trees": lambda: PerTarget(
        lambda: ExtraTreesRegressor(300, min_samples_leaf=2, random_state=0)),
    "Gradient boosting": lambda: PerTarget(
        lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, min_samples_leaf=8,
                                              max_leaf_nodes=15, random_state=0)),
    "Gaussian process": GaussianProcess,
    "Ensemble": Ensemble,
}
