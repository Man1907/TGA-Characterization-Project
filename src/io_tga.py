"""
Loader for the paired-run Excel layout your guide sent.

That file has two complete TGA runs side by side in one sheet, separated by
blank columns, with a two-row header (name then unit) and stray semicolons
left over from a text paste. Neither tga_io.load_tga_xlsx nor a plain
read_excel handles it, so this does.

It generalises: any number of runs laid out as side-by-side column blocks,
found by locating every column whose header says Temp.

    from load_guide_xlsx import load_paired_sheet
    runs = load_paired_sheet("1.xlsx")          # {"run_1": df, "run_2": df}
"""

import re

import numpy as np
import pandas as pd


def _clean_numeric(series):
    """Strip trailing semicolons and whitespace left by a text paste."""
    return pd.to_numeric(
        series.astype(str).str.replace(";", "", regex=False).str.strip(),
        errors="coerce",
    )


def _header_rows(raw, scan=6):
    """
    Find the row holding column names. The file has names on one row and units
    on the next, so we look for the row that mentions both a temperature and a
    mass column.
    """
    for i in range(min(scan, len(raw))):
        joined = " ".join(str(v).lower() for v in raw.iloc[i].tolist())
        if "temp" in joined and ("mass" in joined or "weight" in joined):
            return i
    return 0


def load_paired_sheet(path, sheet=0, drop_duplicate_temp=True):
    """
    Returns {run_name: DataFrame[temperature_c, time_min, mass_pct]}.

    Each run block is located by finding a column headed Temp, then taking the
    following Time and Mass columns. A bare 'Temp./C' index column with no
    Time/Mass beside it is skipped.
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    hdr = _header_rows(raw)
    names = [str(v).strip().lower() for v in raw.iloc[hdr].tolist()]

    temp_cols = [i for i, n in enumerate(names) if n.startswith("temp")]
    runs = {}
    run_idx = 0

    for ti in temp_cols:
        # A run block needs Time and Mass in the next two columns.
        nxt = names[ti + 1: ti + 3] if ti + 2 < len(names) else []
        if len(nxt) < 2 or "time" not in nxt[0] or "mass" not in nxt[1]:
            continue
        run_idx += 1
        block = pd.DataFrame({
            "temperature_c": _clean_numeric(raw[ti]),
            "time_min": _clean_numeric(raw[ti + 1]),
            "mass_pct": _clean_numeric(raw[ti + 2]),
        }).dropna()
        if block.empty:
            continue
        block = block.sort_values("temperature_c").reset_index(drop=True)

        beta = heating_rate(block)
        block.attrs.update({
            "source_file": str(path),
            "sample": f"run_{run_idx}",
            "heating_rate": beta,
            "t_max": float(block["temperature_c"].max()),
            "n_points": len(block),
            # Everything below is UNKNOWN in this file and has to be asked for.
            "sample_mass_mg": None,
            "atmosphere": None,
            "pan": None,
            "instrument": None,
            "product": None,
        })
        runs[f"run_{run_idx}"] = block

    if not runs:
        raise ValueError(
            f"{path}: found no Temp/Time/Mass column triples. "
            f"Header row {hdr} reads: {names}"
        )
    return runs


def heating_rate(block):
    """Fit degC per minute over the middle of the ramp, avoiding the ends."""
    t = block["time_min"].to_numpy(dtype=float)
    T = block["temperature_c"].to_numpy(dtype=float)
    if len(t) < 10 or np.ptp(t) <= 0:
        return None
    lo, hi = np.quantile(t, [0.2, 0.8])
    sel = (t >= lo) & (t <= hi)
    return round(float(np.polyfit(t[sel], T[sel], 1)[0]), 2)


def describe(runs):
    """One row per run, for a quick sanity check before trusting anything."""
    rows = []
    for name, b in runs.items():
        rows.append(dict(
            run=name,
            n=len(b),
            t_min=round(float(b["temperature_c"].min()), 1),
            t_max=round(float(b["temperature_c"].max()), 1),
            step_c=round(float(np.median(np.diff(b["temperature_c"]))), 2),
            beta=b.attrs.get("heating_rate"),
            mass_start=round(float(b["mass_pct"].iloc[0]), 3),
            mass_end=round(float(b["mass_pct"].iloc[-1]), 3),
        ))
    return pd.DataFrame(rows)
