"""All lubricant data in one place. Every row traceable to its source."""
import numpy as np, pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

BASE_COLS = ["sample_id","source","kv100","visc_index","aromatics_pct",
             "paraffins_pct","monocyclo_pct","multicyclo_pct","pour_point_c",
             "cloud_point_c","oxidator_bn_hr","noack_wt_pct"]

# US7282134B2 Tables II-VI, XII. Noack is TGA Noack, ASTM D6375.
_BASE = [
 ("US7282134-Ex1","US7282134",2.981,127,0.0128,89.2,10.8,0.0,-27,-18,None,32.48),
 ("US7282134-Ex2","US7282134",2.598,124,0.0107,91.1, 8.9,0.0,-32,-22,None,49.18),
 ("US7282134-Ex3c","US7282134",2.297,124,None ,91.3, 8.0,0.7,-33, -7,None,None),
 ("US7282134-Ex4","US7282134",4.104,145,0.0086,88.4,11.6,0.0,-20, -9,40.78,14.43),
 ("US7282134-Ex5","US7282134",4.397,158,None ,79.8,21.2,0.0,-31,  3,26.00,None),
 ("US7282134-Ex6","US7282134",4.415,147,None ,89.1,10.9,0.0,-12, -8,41.35,10.89),
 ("US7282134-Ex7","US7282134",4.524,149,0.0109,89.4,10.4,0.2,-17,-10,34.92,12.53),
 ("US7282134-Ex8","US7282134",6.260,158,None ,77.0,22.6,0.4,-12, -1,None, 2.30),
 ("US7282134-Ex9c","US7282134",6.972,153,0.0898,71.4,26.4,2.2,-41,-2,None, 5.50),
 ("US7282134-Ex10","US7282134",6.297,153,None ,82.5,17.5,0.0,-23, -6,None, 2.80),
 ("US7282134-Ex11","US7282134",6.295,154,0.0141,76.8,22.1,1.1,-14,-6,None, 3.19),
 ("US7282134-Ex12","US7282134",7.182,159,0.0056,71.3,27.1,1.6,-27,  6,None, 4.90),
 ("US7282134-Ex13c","US7282134",7.023,155,0.0037,69.0,28.4,2.6,-33,-4,None, 5.40),
 ("US7282134-Ex14","US7282134",7.468,170,0.0093,81.4,18.6,0.0, -9, 10,None, 4.30),
 ("US7282134-Ex15","US7282134",7.953,165,None ,87.2,12.6,0.2,-12, 13,None, 2.72),
 ("US7282134-Ex16","US7282134",9.679,168,None ,84.4,14.7,0.9,  1, 26,34.64, 0.90),
 ("US7282134-Ex17c","US7282134",3.776,175,None ,96.0,4.0,0.0,-18,-5,31.87,None),
 ("US7282134-Ex18c","US7282134",5.488,182,None ,98.3,1.7,0.0, -9,None,None,None),
 ("US7282134-Ex19c","US7282134",3.447,165,None ,100.0,0.0,0.0,-15,None,None,None),
 ("US7282134-Ex20c","US7282134",4.180,130,0.0220,24.6,43.6,31.8,-18,-14,None,None),
 ("US7282134-Ex21c","US7282134",6.970,137,0.0350,24.8,51.2,24.0,-18,  5,None,None),
 # US7476645 Table VI. FT-4B/FT-8B duplicate Ex6/Ex15 and are excluded.
 ("US7476645-FT-4A","US7476645",3.940,143,0.004,89.0,11.0,0.0,-19,None,None,14.60),
]

# US7476645 Tables VII-IX. Finished blends: base oil + PAO + DI package + PPD.
_BLENDS = [
 ("0W20-FT4A-PAO40",  7.093,170,14.36,"FT-4A",73.36,"PAO-40", 15.99,10.35,0.3),
 ("10W30-FT8B-PAO100",12.540,172,3.65,"FT-8B",78.50,"PAO-100",10.85,10.35,0.3),
 ("FT4A-PAO8",        7.555,145, 7.19,"FT-4A",31.83,"PAO-8",  57.52,10.35,0.0),
 ("FT4A-PAO25",       6.981,169,13.77,"FT-4A",69.87,"PAO-25", 19.47,10.35,0.3),
 ("FT4B-PAO100",     11.320,161, 9.60,"FT-4B",66.15,"PAO-100",23.20,10.35,0.3),
 ("allFTBO-0W20",     7.090,167, 8.86,"FT-4B/8B",89.35,"none", 0.00,10.35,0.3),
]

# WO 2005/066314 A1 Table IV (scanned; read from the page images, pp. 48-50).
# TGA Noack of seven engine oils; Example 7 has none and is left out. Blend
# KV100/VI are printed only for Examples 6, 11, 12 (NaN otherwise). Three
# different commercial DI packages: "PCMO DI Pkg. #1" at 10.35 wt% (taken to
# be the US7476645 package, same treat rate and PPD), #2 at 13.4, #3 at 11.3.
# Compositions are in src/blending.py.
BLEND_COLS_WO = ["sample_id","kv100","visc_index","noack_wt_pct","di_pct",
                 "di_package","vii_pct","ppd_pct"]
_BLENDS_WO = [
 ("WO066314-Ex6",  6.366, 165, 11.00, 13.40, "B",  0.0, 0.3),
 ("WO066314-Ex8",  np.nan, np.nan, 3.1, 11.30, "C",  0.0, 0.0),
 ("WO066314-Ex9",  np.nan, np.nan, 2.9, 11.30, "C",  0.0, 0.0),
 ("WO066314-Ex10", np.nan, np.nan, 2.0, 11.30, "C",  0.0, 0.0),
 ("WO066314-Ex11", 17.05, 157, 6.24, 10.35, "A", 10.0, 0.2),
 ("WO066314-Ex12", 19.07, 149, 6.31, 10.35, "A", 10.0, 0.2),
]
DI_PACKAGES = {
 "A": "Unnamed 'standard passenger car' DI package, 10.35 wt% (US 7,476,645; "
      "WO 2006/019821 'GF-3 Additive #2', whose Comparative Engine Oil 2 is the "
      "US 7,476,645 all-GTL 0W-20 formulation; taken to be WO 2005/066314 "
      "'PCMO DI Pkg. #1', also 10.35 wt%)",
 "B": "WO 2005/066314 'PCMO DI Pkg. #2', 13.4 wt%",
 "C": "WO 2005/066314 'PCMO DI Pkg. #3', 11.3 wt% (taken to be WO 2006/019821 "
      "'GF-3 Additive #1', also 11.30 wt%)",
 "D": "Mid-SAPS passenger-car package (US 9,222,049), 10 and 12.5 wt%",
}

# Further blends from two more patents. Noack method differs by source:
# US 9,222,049 measures blends AND their base oils by ASTM D5800 (Noack
# evaporator), so its mass balance is internally consistent; WO 2006/019821
# does not state the method for Table 5. Blend VI is not printed (NaN).
# US9222049-C4 carries 0.5 wt% styrene-isoprene viscosity-modifier
# concentrate (Infineum SV 151). It is NOT counted in vii_pct: that term is
# the 10 wt% OCP concentrate of WO 2005/066314, a different product, and a
# 0.5 wt% row would otherwise set it alone when package A is held out
# (at the OCP rate it would add ~0.2 wt%, below this patent's scatter).
BLEND_COLS_MORE = BLEND_COLS_WO + ["source", "noack_method"]
_SRC_821 = "WO 2006/019821 A2, Tables 4-5 (scan)"
_SRC_049 = "US 9,222,049 B2, Table 2"
_BLENDS_MORE = [
 ("WO019821-EO1",  6.67, np.nan,  9.0, 11.30, "C", 0.0, 0.0, _SRC_821, "not stated"),
 ("US9222049-Ex1", 5.15, np.nan, 13.4, 10.0,  "D", 0.0, 0.2, _SRC_049, "ASTM D5800"),
 ("US9222049-Ex2", 5.40, np.nan, 14.5, 12.5,  "D", 0.0, 0.2, _SRC_049, "ASTM D5800"),
 ("US9222049-C1",  6.31, np.nan, 13.3, 12.5,  "D", 0.0, 0.2, _SRC_049, "ASTM D5800"),
 ("US9222049-C2",  5.89, np.nan, 14.0, 12.5,  "D", 0.0, 0.2, _SRC_049, "ASTM D5800"),
 ("US9222049-C3",  5.47, np.nan, 23.4, 12.5,  "D", 0.0, 0.2, _SRC_049, "ASTM D5800"),
 ("US9222049-C4",  5.55, np.nan, 25.6, 12.5,  "D", 0.0, 0.2, _SRC_049, "ASTM D5800"),
]

# Base-oil mixtures with NO additives (US 8,658,018 B2 Table III, ASTM D5800;
# components in its Tables I-II). Used only to check the component sum, which
# the mass balance assumes is exact without a DI package. Not training rows:
# with x_DI = 0 they carry no information for the excess fit.
BASE_MIXES = [   # (id, [(component, wt%)], measured Noack)
 ("US8658018-A",  [("FT-A-US8658018", 50), ("EM-330SN", 50)], 22.02),
 ("US8658018-B",  [("FT-C-US8658018", 50), ("EM-330SN", 50)], 16.66),
 ("US8658018-C",  [("FT-A-US8658018", 70), ("EM-330SN", 30)], 28.31),
 ("US8658018-D",  [("FT-C-US8658018", 70), ("EM-330SN", 30)], 21.08),
 ("US8658018-E",  [("EM-100SN", 67), ("EM-CORE150", 33)], 25.00),
]

# Al-Bayaty 2015 Table 1: residual fraction vs temperature (K), 5 heating rates.
_BETA  = np.array([5.,10.,20.,30.,40.])
_RESID = np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9])
_T = np.array([
 [643.8,664.9,683.0,689.25,712.0],[628.2,643.8,655.8,668.0,693.0],
 [618.8,629.5,643.8,653.0,678.0],[608.4,618.8,632.1,638.0,665.5],
 [595.4,605.8,618.8,628.0,653.0],[584.7,595.1,605.8,615.5,638.0],
 [573.0,578.0,592.5,601.7,623.0],[558.4,563.6,575.6,585.5,603.0],
 [534.7,541.2,551.9,560.5,575.0]])


# Readable names. sample_id stays the traceable key; `name` is what people see.
# Every FT oil here is a Fischer-Tropsch wax, hydroisomerised over Pt/SAPO-11:
# a gas-to-liquids (GTL) iso-paraffin base oil, API Group III+ by properties.
# "Class" names the commercial category, never a specific product, because
# the patents' oils were pilot-plant samples, not marketed grades.
# PAO trade names are the ones US7476645 Example 2 itself lists.
NAMES = {
 "US7282134-Ex1":   ("GTL base oil 3.0 cSt",                 "GTL / Group III+ base oil, 3 cSt grade"),
 "US7282134-Ex2":   ("GTL base oil 2.6 cSt",                 "GTL / Group III+ base oil, 2.5 cSt grade"),
 "US7282134-Ex3c":  ("GTL base oil 2.3 cSt (comparative)",   "GTL / Group III+ base oil"),
 "US7282134-Ex4":   ("GTL base oil 4.1 cSt",                 "GTL / Group III+ base oil, 4 cSt grade"),
 "US7282134-Ex5":   ("GTL base oil 4.4 cSt (no Noack)",      "GTL / Group III+ base oil, 4 cSt grade"),
 "US7282134-Ex6":   ("GTL base oil 4.4 cSt (FT-4B)",         "GTL / Group III+ base oil, 4 cSt grade"),
 "US7282134-Ex7":   ("GTL base oil 4.5 cSt",                 "GTL / Group III+ base oil, 4 cSt grade"),
 "US7282134-Ex8":   ("GTL base oil 6.3 cSt (#8)",            "GTL / Group III+ base oil, 6 cSt grade"),
 "US7282134-Ex9c":  ("GTL base oil 7.0 cSt (#9, comparative)",  "GTL / Group III+ base oil, 7 cSt grade"),
 "US7282134-Ex10":  ("GTL base oil 6.3 cSt (#10)",           "GTL / Group III+ base oil, 6 cSt grade"),
 "US7282134-Ex11":  ("GTL base oil 6.3 cSt (#11)",           "GTL / Group III+ base oil, 6 cSt grade"),
 "US7282134-Ex12":  ("GTL base oil 7.2 cSt (#12)",           "GTL / Group III+ base oil, 7 cSt grade"),
 "US7282134-Ex13c": ("GTL base oil 7.0 cSt (#13, comparative)", "GTL / Group III+ base oil, 7 cSt grade"),
 "US7282134-Ex14":  ("GTL base oil 7.5 cSt",                 "GTL / Group III+ base oil, 8 cSt grade"),
 "US7282134-Ex15":  ("GTL base oil 8.0 cSt (FT-8B)",         "GTL / Group III+ base oil, 8 cSt grade"),
 "US7282134-Ex16":  ("GTL base oil 9.7 cSt",                 "GTL / Group III+ base oil, 10 cSt grade"),
 "US7282134-Ex17c": ("GTL base oil 3.8 cSt (comparative)",   "GTL / Group III+ base oil"),
 "US7282134-Ex18c": ("GTL base oil 5.5 cSt (comparative)",   "GTL / Group III+ base oil"),
 "US7282134-Ex19c": ("GTL base oil 3.4 cSt (comparative)",   "GTL / Group III+ base oil"),
 "US7282134-Ex20c": ("Group III hydrocracked base oil 4.2 cSt", "Group III base oil, high naphthenes"),
 "US7282134-Ex21c": ("Group III hydrocracked base oil 7.0 cSt", "Group III base oil, high naphthenes"),
 "US7476645-FT-4A": ("GTL base oil 3.9 cSt (FT-4A)",         "GTL / Group III+ base oil, 4 cSt grade"),
 "0W20-FT4A-PAO40":   ("0W-20 synthetic engine oil: GTL 4 + PAO 40 (Durasyn 174)",
                       "Fully synthetic passenger-car engine oil, SAE 0W-20"),
 "10W30-FT8B-PAO100": ("10W-30 synthetic engine oil: GTL 8 + PAO 100 (Mobil SHF-1003)",
                       "Fully synthetic passenger-car engine oil, SAE 10W-30"),
 "FT4A-PAO8":         ("0W-20 all-PAO engine oil: PAO 4 + PAO 8 (Chevron Phillips)",
                       "Fully synthetic passenger-car engine oil, SAE 0W-20"),
 "FT4A-PAO25":        ("0W-20 synthetic engine oil: GTL 4 + PAO 25 (Chevron Phillips)",
                       "Fully synthetic passenger-car engine oil, SAE 0W-20"),
 "FT4B-PAO100":       ("5W-30 synthetic engine oil: GTL 4 + PAO 100 (Mobil SHF-1003)",
                       "Fully synthetic passenger-car engine oil, SAE 5W-30"),
 "allFTBO-0W20":      ("0W-20 all-GTL engine oil: GTL 4 + GTL 8",
                       "Fully synthetic passenger-car engine oil, SAE 0W-20"),
 "WO066314-Ex6":  ("0W-20 all-GTL engine oil: GTL 4.4 (DI package B)",
                   "Fully synthetic passenger-car engine oil, SAE 0W-20"),
 "WO066314-Ex8":  ("5W-20 all-GTL engine oil: GTL 6.3 (DI package C)",
                   "Fully synthetic passenger-car engine oil, SAE 5W-20"),
 "WO066314-Ex9":  ("5W-30 all-GTL engine oil: GTL 6.3 + GTL 9.8 (DI package C)",
                   "Fully synthetic passenger-car engine oil, SAE 5W-30"),
 "WO066314-Ex10": ("10W-30 all-GTL engine oil: GTL 6.3 + GTL 9.8 (DI package C)",
                   "Fully synthetic passenger-car engine oil, SAE 10W-30"),
 "WO066314-Ex11": ("10W-50 engine oil: GTL 6.3 + Group II 600R + OCP VI improver",
                   "Part-synthetic passenger-car engine oil, SAE 10W-50"),
 "WO066314-Ex12": ("15W-50 engine oil: GTL 6.3 + Group II 600R + OCP VI improver",
                   "Part-synthetic passenger-car engine oil, SAE 15W-50"),
 "WO019821-EO1":  ("0W-20 all-GTL engine oil: GTL 4.5 + GTL 9.8 (DI package C)",
                   "Fully synthetic passenger-car engine oil, SAE 0W-20"),
 "US9222049-Ex1": ("0W-XX GTL engine oil: GTL 4, 10 % mid-SAPS DI (package D)",
                   "Fully synthetic passenger-car engine oil, SAE 0W-XX"),
 "US9222049-Ex2": ("0W-XX GTL engine oil: GTL 4, 12.5 % mid-SAPS DI (package D)",
                   "Fully synthetic passenger-car engine oil, SAE 0W-XX"),
 "US9222049-C1":  ("Group III engine oil: Yubase 4 (package D)",
                   "Mineral Group III passenger-car engine oil"),
 "US9222049-C2":  ("0W-20 Group III engine oil: Yubase 4+ (package D)",
                   "Mineral Group III passenger-car engine oil, SAE 0W-20"),
 "US9222049-C3":  ("Group II/III engine oil: Yubase 3 + Yubase 4 (package D)",
                   "Mineral Group II/III passenger-car engine oil"),
 "US9222049-C4":  ("Group II/III engine oil: Yubase 3 + Yubase 4 + 0.5 % VM (package D)",
                   "Mineral Group II/III passenger-car engine oil"),
}
# WO066314 Table IV names its base oils by that application's example
# numbers and Chevron sample IDs. "Example 2" is NGQ9608 (KV100 4.415, VI 147
# in Table IV), which is US7282134 Example 6 (FT-4B), not WO Table II's
# Example 2 (PGQ1118). "Example 5" is NGQ9988 = US7282134 Example 11.
# "Example 4" carries the ID NGQ9998, which appears in no table; WO Table III's
# Example 4 is NGQ9941 = US7282134 Example 10 (Noack 2.8), used here.
# FT4A-PAO8: US7476645 Table VIII column 1 prints "FT-4A 31.83 / PAO-8 57.52",
# but every property (KV100 7.555, VI 145, Noack 7.19, CCS 5534, MRV 11,768)
# repeats Table IX's all-PAO 0W-20, which is PAO-4 31.83 + PAO-8 57.52. The
# same sample appears twice; Table VIII's "FT-4A" is read here as a misprint.
# The sample_id is kept unchanged for traceability.

def _with_names(df):
    nm = df.sample_id.map(lambda s: NAMES.get(s, (s, ""))[0])
    cl = df.sample_id.map(lambda s: NAMES.get(s, (s, ""))[1])
    return df.assign(name=nm, oil_class=cl)


def base_oils(with_noack_only=False):
    df = _with_names(pd.DataFrame(_BASE, columns=BASE_COLS))
    if with_noack_only:
        return df.dropna(subset=["noack_wt_pct"]).reset_index(drop=True)
    return df


def blends():
    """US7476645 Tables VII-IX (DI package A, no VI improver)."""
    return _with_names(pd.DataFrame(_BLENDS, columns=["sample_id","kv100","visc_index",
        "noack_wt_pct","comp_a","wt_a","comp_b","wt_b","di_pct","ppd_pct"]))


def blends_wo066314():
    """WO 2005/066314 A1 Table IV, the six oils with a TGA Noack."""
    return _with_names(pd.DataFrame(_BLENDS_WO, columns=BLEND_COLS_WO))


def blends_more():
    """WO 2006/019821 Engine Oil 1 and US 9,222,049 Table 2 (D5800 Noack)."""
    return _with_names(pd.DataFrame(_BLENDS_MORE, columns=BLEND_COLS_MORE))


# Raw-curve oils. KV100 is not used anywhere: the workbook does not say which
# Mobil Jet Oil grade it is. If it is Mobil Jet Oil II, the datasheet gives
# KV100 5.1 mm2/s and MIL-PRF-23699 STD approval.
JET_OIL_NAME = "Mobil Jet Oil (aviation turbine oil)"
JET_OIL_CLASS = "Synthetic ester aviation gas-turbine oil, MIL-PRF-23699 class"
ALBAYATY_NAME = "Mineral gasoline-engine oil (Jumbo Oils)"
ALBAYATY_CLASS = "Fresh mineral automotive engine oil; TGA in helium, ceramic pan"


def kinetics_table():
    """Long format: heating_rate (C/min), conversion, temperature_k."""
    return pd.DataFrame([dict(heating_rate=b, conversion=1-r, temperature_k=_T[i,j])
                         for i, r in enumerate(_RESID) for j, b in enumerate(_BETA)])


def jet_oil(path=None):
    """Mobil Jet Oil, base and +1% BHT. Returns {label: DataFrame} or None."""
    from .io_tga import load_paired_sheet
    path = Path(path) if path else (DATA / "jet_oil.xlsx")
    if not path.exists():
        return None
    runs = load_paired_sheet(path)
    k = list(runs)
    return {"base": runs[k[0]], "bht_1pct": runs[k[1]]}
