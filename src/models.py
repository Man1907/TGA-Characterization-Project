"""Models for predicting Noack volatility from composition.

The physical baseline matters more than usual here. The patents give
Noack = 1000 * KV100^-2.7 as a specification UPPER BOUND, not a fit. Refitting
that functional form to the data gives the real baseline any ML model must
beat. On 15 FT base oils it reaches R2 = 0.986, so the bar is high.
"""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["kv100","visc_index","paraffins_pct","monocyclo_pct",
            "multicyclo_pct","pour_point_c"]
TARGET = "noack_wt_pct"


class PowerLawKV(BaseEstimator, RegressorMixin):
    """Noack = A * KV100^b, fitted in log space. The baseline to beat."""
    def __init__(self, col="kv100"):
        self.col = col
    def fit(self, X, y):
        kv = np.asarray(X[self.col] if hasattr(X, "columns") else X[:, 0], float)
        b, c = np.polyfit(np.log(kv), np.log(np.asarray(y, float)), 1)
        self.A_, self.b_ = float(np.exp(c)), float(b)
        return self
    def predict(self, X):
        kv = np.asarray(X[self.col] if hasattr(X, "columns") else X[:, 0], float)
        return self.A_ * kv ** self.b_
    def __repr__(self):
        a = getattr(self, "A_", None)
        return f"Noack = {a:.0f} * KV100^{self.b_:.2f}" if a else "PowerLawKV(unfitted)"


class ARDGaussianProcess(BaseEstimator, RegressorMixin):
    """GPR with the kernel sized at fit time (imputation changes the width).

    Anisotropic Matern: one length scale per feature, which doubles as a free
    relevance readout. WhiteKernel lets it attribute scatter to measurement
    noise instead of interpolating every point exactly.
    """
    def __init__(self, seed=0):
        self.seed = seed
    def fit(self, X, y):
        X = np.asarray(X, float)
        k = (ConstantKernel(1.0, (1e-3, 1e3))
             * Matern(length_scale=np.ones(X.shape[1]),
                      length_scale_bounds=(1e-2, 1e4), nu=1.5)
             + WhiteKernel(1e-2, (1e-6, 1e2)))
        self.gp_ = GaussianProcessRegressor(kernel=k, normalize_y=True,
                      n_restarts_optimizer=2, alpha=1e-8,
                      random_state=self.seed).fit(X, y)
        return self
    def predict(self, X, return_std=False):
        return self.gp_.predict(np.asarray(X, float), return_std=return_std)
    def length_scales(self):
        for p in self.gp_.kernel_.get_params().values():
            if isinstance(p, Matern):
                return np.atleast_1d(p.length_scale)
        return None


def _pre(features):
    return ColumnTransformer([("n", Pipeline([
        ("i", SimpleImputer(strategy="median")),
        ("s", StandardScaler())]), features)], remainder="drop")


def zoo(features=FEATURES, seed=0):
    """name -> estimator. Power law takes the raw frame, the rest a pipeline."""
    return {
        "power_law_kv": PowerLawKV(),
        "mean":  Pipeline([("p", _pre(features)), ("e", DummyRegressor(strategy="mean"))]),
        "ridge": Pipeline([("p", _pre(features)), ("e", RidgeCV(alphas=np.logspace(-3,3,13)))]),
        "gpr":   Pipeline([("p", _pre(features)), ("e", ARDGaussianProcess(seed))]),
        "gbm":   Pipeline([("p", _pre(features)),
                           ("e", GradientBoostingRegressor(n_estimators=250,
                                 max_depth=2, learning_rate=0.08, random_state=seed))]),
    }
