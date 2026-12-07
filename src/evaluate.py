"""Leave-one-out validation. With 15 oils, LOO is the only honest option."""
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    e = pred - y
    ss_tot = np.sum((y - y.mean()) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs(e) / np.maximum(np.abs(y), 1e-9)) * 100
    return dict(n=len(y), mae=np.mean(np.abs(e)),
                rmse=np.sqrt(np.mean(e ** 2)),
                r2=1 - np.sum(e ** 2) / ss_tot if ss_tot > 0 else np.nan,
                mape_pct=mape, max_abs_err=np.max(np.abs(e)))


def loo_predict(df, model, features, target):
    X, y = df[features], df[target].to_numpy(float)
    pred = np.empty(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = clone(model).fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
    return pred


def compare(df, models, features, target):
    """LOO metrics for every model, plus the out-of-fold predictions."""
    rows, preds = [], {}
    for name, model in models.items():
        p = loo_predict(df, model, features, target)
        preds[name] = p
        rows.append(dict(model=name, **metrics(df[target], p)))
    out = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return out, preds
