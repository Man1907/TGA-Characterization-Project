"""Isoconversional kinetics: KAS and FWO.

Both use all heating rates at fixed conversion and assume no reaction model.
That is the difference from Coats-Redfern, which fits one heating rate at a
time and trades activation energy against an assumed reaction order, producing
an Ea that drifts with the instrument setting rather than the chemistry.
"""
import numpy as np, pandas as pd

R = 8.314462618  # J/(mol K)


def isoconversional(table):
    """table: heating_rate, conversion, temperature_k. Returns Ea per conversion."""
    rows = []
    for a, g in table.groupby("conversion"):
        g = g.sort_values("heating_rate")
        T, b = g.temperature_k.to_numpy(float), g.heating_rate.to_numpy(float)
        inv = 1000.0 / T
        yK, yF = np.log(b / T ** 2), np.log(b)
        sK = np.polyfit(inv, yK, 1)[0]
        sF = np.polyfit(inv, yF, 1)[0]
        rows.append(dict(conversion=a,
            ea_kas=-sK * R, ea_fwo=-sF * R / 1.052,
            r2_kas=np.corrcoef(inv, yK)[0, 1] ** 2,
            r2_fwo=np.corrcoef(inv, yF)[0, 1] ** 2,
            t_min_c=T.min() - 273.15, t_max_c=T.max() - 273.15))
    return pd.DataFrame(rows).sort_values("conversion").reset_index(drop=True)
