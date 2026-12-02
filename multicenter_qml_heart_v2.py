"""
Multi-centre external validation of quantum and classical heart-disease classifiers  (version 2)
================================================================================================

Research question: does a quantum classifier trained on the Cleveland Clinic data (the reference
data set used by almost every QML heart-disease paper) keep its performance on patients from
other hospitals, and is it ever better than a tuned classical model there?

Hospitals (sites) included by default
-------------------------------------
  cleveland    Cleveland Clinic Foundation, Cleveland, Ohio, USA        (UCI, reference / training site)
  hungarian    Hungarian Institute of Cardiology, Budapest, Hungary     (UCI)
  switzerland  University Hospitals of Zurich and Basel, Switzerland    (UCI)
  va           VA Medical Center, Long Beach, California, USA           (UCI)
  india        Multispecialty hospital, India (Doppala et al. 2022)     (Mendeley Data, 1000 patients)
Optional (add with --sites +tehran):
  tehran       Shaheed Rajaei Cardiovascular Center, Tehran, Iran       (UCI Z-Alizadeh Sani, 303 patients;
               Y/N text columns are converted to 0/1 and the Cleveland features are re-derived)

All sites are harmonised to the 13 Cleveland features. A feature that a hospital did not record is
"not recorded" (100 % missing) at that site and is visible in the missingness figure.

What the script does
--------------------
1. Finds or downloads every site, harmonises it, checks codings, duplicates and overlap with the
   reference site.                                       -> tables T0*, data figures
2. Data analysis per site (size, prevalence, missingness, distribution shift, univariate AUC,
   feature profile per hospital).                        -> tables T1-T3, figures
3. Feature sets: published (ca, cp, thal, exang, slope; selected by Abdulsalam et al.) and transportable
   (features recorded at every included site, then RFE on the training data).
4. Models (one configuration per model type; every kernel model has C tuned by inner CV):
   classical LR, SVM-RBF, RF, GBM, MLP; quantum QSVC-Z, QSVC-ZZ, Bagging-QSVC, VQC and QNN
   (VQC/QNN with the Qiskit backend only). Circuits follow Abdulsalam et al. (2023);
   --published-settings fixes C = 1000 for the quantum kernels, as in that paper (sensitivity check).
5. Evaluation, for every feature set:
     reference CV : repeated stratified K-fold CV on Cleveland
     local CV     : the same models trained and tested inside every other hospital
     external     : trained on all of Cleveland, tested on every other hospital and on the pooled sites
     statistics   : bootstrap 95% CIs, DeLong test, paired bootstrap, corrected resampled t-test
     noise        : finite shots and global depolarising noise (C re-tuned), per site
     bandwidth    : angle-scale sweep and kernel concentration, per site

Requirements: numpy, pandas, scipy, scikit-learn, matplotlib  (openpyxl for the Tehran .xlsx and Excel export)
Optional    : qiskit (1.x), qiskit-machine-learning, qiskit-algorithms   (VQC, QNN, Qiskit kernel)
"""

import argparse
import ast
import fnmatch
import importlib
import json
import math
import os
import platform
import re
import shutil
import sys
import textwrap
import time
import traceback
import urllib.parse
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, matthews_corrcoef,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42      # editable text in the PDF figures
matplotlib.rcParams["ps.fonttype"] = 42

VERSION = "2.4"

# ----------------------------------------------------------------------------------------
# Features (Cleveland / UCI coding is the common language of all sites)
# ----------------------------------------------------------------------------------------
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLS[:-1]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
PUBLISHED5 = ["ca", "cp", "thal", "exang", "slope"]
FEATURE_LABEL = {
    "age": "Age (years)", "sex": "Sex (1 = male)", "cp": "Chest-pain type (1-4)",
    "trestbps": "Resting systolic BP (mmHg)", "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl", "restecg": "Resting ECG (0-2)",
    "thalach": "Maximum heart rate (bpm)", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak, mm)", "slope": "Slope of peak ST segment (1-3)",
    "ca": "Major vessels by fluoroscopy (0-3)", "thal": "Thallium scan (3/6/7)",
}
FS_LABEL = {"published": "published feature set", "transportable": "transportable feature set"}

CLASSICAL_COLOR = {"LR": "#8DA0CB", "SVM-RBF": "#3D5A9E", "RF": "#4C4C6D", "GBM": "#7F7F99", "MLP": "#A3B4D9"}
QUANTUM_COLOR = {"QSVC-Z": "#1A8F85", "QSVC-ZZ": "#F4A259", "Bagging-QSVC": "#E36397", "VQC": "#8E7DBE",
                 "QNN": "#C9A227"}
MODEL_COLOR = {**CLASSICAL_COLOR, **QUANTUM_COLOR}
SITE_COLOR = {"cleveland": "#1B1F3B", "hungarian": "#3D5A9E", "switzerland": "#E36397", "va": "#F4A259",
              "india": "#2EC4B6", "tehran": "#8E7DBE", "pooled": "#5A6480"}


# ----------------------------------------------------------------------------------------
# Site registry: where every hospital's data come from and how they are harmonised
# ----------------------------------------------------------------------------------------
UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/45/heart+disease"
POOLED = "pooled"


@dataclass
class Site:
    key: str                 # slug used in file names and LaTeX labels
    name: str                # full name used in figure titles and captions
    short: str               # short label for crowded axes
    country: str
    n_expected: int
    loader: str              # name of the loader function
    patterns: tuple          # file-name patterns that identify the raw file
    urls: tuple              # download candidates (a file or a zip archive)
    page: str                # landing page for manual download
    citation: str            # data citation (also written to the LaTeX tables)
    bibkeys: str             # suggested BibTeX keys
    extract: tuple = ()      # extra patterns to keep when a zip is unpacked
    note: str = ""


SITES = {
    "cleveland": Site(
        "cleveland", "Cleveland Clinic Foundation (Cleveland, USA)", "Cleveland", "USA", 303, "load_uci",
        ("processed.cleveland.data",), (UCI_BASE + "processed.cleveland.data", UCI_ZIP), UCI_PAGE,
        "Detrano et al., Am J Cardiol 64:304-310 (1989); Janosi, Steinbrunn, Pfisterer, Detrano, "
        "UCI Heart Disease (1989), doi:10.24432/C52P4X", "detrano1989,janosi1989uci",
        ("processed.*.data",), "Reference (training) site; used by almost all QML heart-disease studies."),
    "hungarian": Site(
        "hungarian", "Hungarian Institute of Cardiology (Budapest, Hungary)", "Hungary", "Hungary", 294,
        "load_uci", ("processed.hungarian.data",), (UCI_BASE + "processed.hungarian.data", UCI_ZIP), UCI_PAGE,
        "Janosi, Steinbrunn, Pfisterer, Detrano, UCI Heart Disease (1989), doi:10.24432/C52P4X",
        "detrano1989,janosi1989uci", ("processed.*.data",)),
    "switzerland": Site(
        "switzerland", "University Hospitals of Zurich and Basel (Switzerland)", "Switzerland", "Switzerland", 123,
        "load_uci", ("processed.switzerland.data",), (UCI_BASE + "processed.switzerland.data", UCI_ZIP), UCI_PAGE,
        "Janosi, Steinbrunn, Pfisterer, Detrano, UCI Heart Disease (1989), doi:10.24432/C52P4X",
        "detrano1989,janosi1989uci", ("processed.*.data",), "Very high prevalence; cholesterol not recorded."),
    "va": Site(
        "va", "VA Medical Center (Long Beach, USA)", "VA Long Beach", "USA", 200, "load_uci",
        ("processed.va.data",), (UCI_BASE + "processed.va.data", UCI_ZIP), UCI_PAGE,
        "Janosi, Steinbrunn, Pfisterer, Detrano, UCI Heart Disease (1989), doi:10.24432/C52P4X",
        "detrano1989,janosi1989uci", ("processed.*.data",)),
    "india": Site(
        "india", "Multispecialty hospital (India)", "India", "India", 1000, "load_india",
        ("cardiovascular_disease_dataset*.csv", "*cardiovascular*disease*.csv"),
        ("https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/dzz48mvjht-1.zip",),
        "https://data.mendeley.com/datasets/dzz48mvjht/1",
        "Doppala & Bhattacharyya, Cardiovascular_Disease_Dataset, Mendeley Data V1 (2021), "
        "doi:10.17632/dzz48mvjht.1; Doppala et al., J Healthc Eng 2022:2585235 (2022)",
        "doppala2021data,doppala2022", (),
        "Codes from Doppala et al. (2022, Table 2): chest pain 0-3 (UCI 1-4), slope 1-3; thal not recorded; "
        "hospital name and collection period not reported."),
    "tehran": Site(
        "tehran", "Shaheed Rajaei Cardiovascular Center (Tehran, Iran)", "Tehran", "Iran", 303, "load_tehran",
        ("z-alizadeh*sani*.xlsx", "*alizadeh*.xlsx"),
        ("https://archive.ics.uci.edu/static/public/412/z+alizadeh+sani.zip",),
        "https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani",
        "Alizadehsani, Roshanzamir, Sani, Z-Alizadeh Sani [Dataset], UCI (2013), doi:10.24432/C5Q31T",
        "alizadehsani2013uci", (),
        "Optional site. Angiography-confirmed CAD (>= 50% stenosis). Y/N columns converted to 0/1; cp, fbs and "
        "restecg re-derived; cholesterol derived as LDL + HDL + TG/5; thalach, exang, oldpeak, slope, ca, "
        "thal not recorded."),
}
DEFAULT_SITES = ("cleveland", "hungarian", "switzerland", "va", "india")


def site_name(key):
    return "all external hospitals (pooled)" if key == POOLED else SITES[key].name


def site_short(key):
    return "Pooled" if key == POOLED else SITES[key].short


# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
@dataclass
class Config:
    data_dir: str = "heart_data"
    out_dir: str = "results_multicenter"
    sites: tuple = DEFAULT_SITES
    reference_site: str = "cleveland"     # training / reference hospital
    seed: int = 42
    backend: str = "auto"                 # auto | qiskit | numpy
    feature_sets: tuple = ("published", "transportable")
    missing_threshold: float = 0.30       # max missing rate per site for "transportable"
    transportable_k: int = 5              # number of features (= qubits) kept by RFE
    cv_splits: int = 5
    cv_repeats: int = 3                   # reference-site CV
    run_local_cv: bool = True             # CV inside every other hospital
    local_cv_repeats: int = 1
    local_cv_variational: bool = False    # VQC/QNN inside every hospital is slow; off by default
    n_bootstrap: int = 1000
    comparator: str = "SVM-RBF"           # classical model used for paired tests
    # quantum kernel settings
    tune_quantum_C: bool = True           # C chosen by inner CV (False: fixed C = qsvc_C, as published)
    qsvc_C: float = 1000.0                # value used by Abdulsalam et al. (2023)
    qsvc_C_grid: tuple = (0.1, 1.0, 10.0, 100.0, 1000.0)
    feature_map_reps: int = 2
    zz_entanglement: str = "linear"
    angle_scale: float = 1.0              # x in [0,1] -> x*scale before the feature map
    bagging_estimators: int = 100
    bagging_max_samples: float = 1.0      # as in Abdulsalam et al. (sklearn BaggingClassifier defaults):
    bagging_max_features: float = 1.0     # full-size bootstrap samples and all features for every member
    # variational models (settings of Abdulsalam et al., 2023)
    run_variational: bool = True
    vqc_maxiter: int = 55
    qnn_maxiter: int = 100
    # noise and bandwidth experiments
    run_noise: bool = True
    shots_list: tuple = (None, 2000, 500, 100)
    shots_repeats: int = 5
    depol_list: tuple = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05)
    run_bandwidth: bool = True
    bandwidth_scales: tuple = (0.25, 0.5, 1.0, 2.0, 3.14159)
    # figures
    fig_formats: tuple = ("pdf", "png")
    fig_titles: bool = True
    fig_dpi: int = 300
    quick: bool = False

    def apply_quick(self):
        self.quick = True
        self.cv_splits, self.cv_repeats = 3, 1
        self.local_cv_repeats = 1
        self.n_bootstrap = 200
        self.bagging_estimators = 10
        self.vqc_maxiter, self.qnn_maxiter = 10, 15
        self.shots_list = (None, 500)
        self.shots_repeats = 2
        self.depol_list = (0.0, 0.01)
        self.bandwidth_scales = (0.5, 1.0, 2.0)


# ----------------------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------------------
class Logger:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def mean_ci(values, alpha=0.05):
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan, np.nan
    m, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    h = stats.t.ppf(1 - alpha / 2, len(v) - 1) * sd / math.sqrt(len(v)) if len(v) > 1 else 0.0
    return m, sd, m - h, m + h


def fmt_ci(m, lo, hi, digits=3):
    def ok(v):
        try:
            return v is not None and not pd.isna(v) and math.isfinite(float(v))
        except (TypeError, ValueError):
            return False
    if not ok(m):
        return "n/a"
    if not (ok(lo) and ok(hi)):
        return f"{float(m):.{digits}f}"
    return f"{float(m):.{digits}f} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return s or "x"


def tex(text):
    """Escape a plain string for LaTeX text mode."""
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "≥": r"$\geq$", "≤": r"$\leq$", "±": r"$\pm$", "−": "-", "–": "--", "—": "---", "→": r"$\to$",
           "Δ": r"$\Delta$", "×": r"$\times$"}
    return "".join(rep.get(ch, ch) for ch in str(text))


def _norm(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def _pick(df, *names):
    m = {_norm(c): c for c in df.columns}
    for n in names:
        if _norm(n) in m:
            return df[m[_norm(n)]]
    return None


def _yn(s):
    """Map Y/N, yes/no, 1/0 (text or numbers) to 1.0/0.0."""
    def f(v):
        t = str(v).strip().lower()
        if t in ("y", "yes", "1", "1.0", "true"):
            return 1.0
        if t in ("n", "no", "0", "0.0", "false"):
            return 0.0
        return np.nan
    return s.map(f)


# ----------------------------------------------------------------------------------------
# Data acquisition
# ----------------------------------------------------------------------------------------
def _find(dirs, patterns):
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in sorted(files):
                if any(fnmatch.fnmatch(f.lower(), p.lower()) for p in patterns):
                    return os.path.join(root, f)
    return None


def _download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    with urllib.request.urlopen(req, timeout=90) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh)


def _extract(zpath, target, patterns, depth=0):
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if not base:
                continue
            if any(fnmatch.fnmatch(base.lower(), p.lower()) for p in patterns):
                with open(os.path.join(target, base), "wb") as fh:
                    fh.write(z.read(name))
            elif base.lower().endswith(".zip") and depth < 2:       # nested archive (Mendeley "Download all")
                inner = os.path.join(target, base)
                with open(inner, "wb") as fh:
                    fh.write(z.read(name))
                _extract(inner, target, patterns, depth + 1)


def ensure_site(site, cfg, log):
    """Return the path of the site's raw file: local copy first, then the download candidates."""
    search = [cfg.data_dir, "uci_heart_data", os.path.join(cfg.data_dir, site.key)]
    path = _find(search, site.patterns)
    if path:
        return path
    sdir = os.path.join(cfg.data_dir, site.key)
    os.makedirs(sdir, exist_ok=True)
    for url in site.urls:
        dest = os.path.join(sdir, os.path.basename(urllib.parse.urlparse(url).path) or "download.bin")
        try:
            log(f"  [{site.key}] downloading {url}")
            _download(url, dest)
            if zipfile.is_zipfile(dest):
                _extract(dest, sdir, tuple(site.patterns) + tuple(site.extract))
            path = _find([sdir], site.patterns)
            if path:
                return path
        except Exception as exc:  # noqa: BLE001
            log(f"    failed ({exc})")
    log(f"  [{site.key}] NOT FOUND. Download it manually from {site.page}\n"
        f"          and put the file ({' or '.join(site.patterns)}) in '{sdir}' (sub-folders are fine).")
    return None


# ----------------------------------------------------------------------------------------
# Loaders: every site -> the 13 Cleveland features + target (1 = heart disease)
# ----------------------------------------------------------------------------------------
def _finish(df, key):
    for c in FEATURES:
        if c not in df:
            df[c] = np.nan
    df = df[FEATURES + ["target"]].apply(pd.to_numeric, errors="coerce")
    for c in ["chol", "trestbps"]:            # 0 is not a physiological value: missing
        df.loc[df[c] == 0, c] = np.nan
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    df["site"] = key
    return df


def load_uci(path, key, log):
    df = pd.read_csv(path, header=None, names=COLS, na_values=["?"], skipinitialspace=True)
    df = df.apply(pd.to_numeric, errors="coerce").replace(-9, np.nan)
    df["target"] = (df["num"] > 0).astype(float).where(df["num"].notna())
    notes = {f: "as recorded (UCI coding)" for f in FEATURES}
    notes["target"] = "num > 0"
    if key == "switzerland":
        notes["chol"] = "recorded as 0 (= not recorded)"
    return _finish(df, key), notes


def _codes(s, allowed, feat, key, log, shift=0):
    """Keep documented codes (after an optional shift); anything else becomes missing, with a warning."""
    s = pd.to_numeric(s, errors="coerce") + shift
    bad = s.notna() & ~s.isin(allowed)
    if bad.any():
        log(f"    WARNING [{key}] {feat}: {int(bad.sum())} value(s) outside the documented codes "
            f"{sorted(allowed)}: {sorted(set(s[bad].tolist()))[:8]} -> set to missing")
    return s.where(~bad)


def load_india(path, key, log):
    raw = pd.read_csv(path)
    out, notes = pd.DataFrame(index=raw.index), {}

    def col(feat, *names):
        s = _pick(raw, *names)
        if s is None:
            log(f"    WARNING [{key}] column for '{feat}' not found (looked for {names})")
            return pd.Series(np.nan, index=raw.index)
        notes[feat] = s.name
        return pd.to_numeric(s, errors="coerce")

    out["age"] = col("age", "age")
    out["sex"] = _codes(col("sex", "gender", "sex"), [0, 1], "sex", key, log)
    cp = col("cp", "chestpain", "chest_pain", "chestpaintype", "cp")
    if set(cp.dropna().unique()) <= {1, 2, 3, 4} and 0 not in set(cp.dropna().unique()):
        out["cp"] = _codes(cp, [1, 2, 3, 4], "cp", key, log)
        notes["cp"] = f"{notes.get('cp', 'cp')} (already 1-4)"
    else:   # documented coding 0 typical, 1 atypical, 2 non-anginal, 3 asymptomatic -> UCI 1..4
        out["cp"] = _codes(cp, [1, 2, 3, 4], "cp", key, log, shift=1)
        notes["cp"] = f"{notes.get('cp', 'chestpain')} + 1"
    out["trestbps"] = col("trestbps", "restingbp", "restingbloodpressure", "trestbps")
    out["chol"] = col("chol", "serumcholestrol", "serumcholesterol", "cholesterol", "chol")
    out["fbs"] = _codes(col("fbs", "fastingbloodsugar", "fbs"), [0, 1], "fbs", key, log)
    out["restecg"] = _codes(col("restecg", "restingrelectro", "restingelectro", "restecg"), [0, 1, 2],
                            "restecg", key, log)
    out["thalach"] = col("thalach", "maxheartrate", "thalach")
    out["exang"] = _codes(col("exang", "exerciseangia", "exerciseangina", "exang"), [0, 1], "exang", key, log)
    out["oldpeak"] = col("oldpeak", "oldpeak")
    out["slope"] = _codes(col("slope", "slope"), [1, 2, 3], "slope", key, log)
    out["ca"] = _codes(col("ca", "noofmajorvessels", "ca"), [0, 1, 2, 3], "ca", key, log)
    out["thal"] = np.nan
    notes["thal"] = "not recorded"
    out["target"] = _codes(col("target", "target"), [0, 1], "target", key, log)
    for f, code in [("sex", "0 = female, 1 = male"), ("trestbps", "mmHg"), ("chol", "mg/dl"),
                    ("fbs", "1 = > 120 mg/dl"), ("restecg", "0/1/2 as UCI"), ("exang", "1 = yes"),
                    ("slope", "1/2/3 as UCI"), ("ca", "0-3"), ("target", "1 = disease")]:
        if f in notes:
            notes[f] = f"{notes[f]} ({code})"
    return _finish(out, key), notes


def load_tehran(path, key, log):
    raw = pd.read_excel(path)
    out, notes = pd.DataFrame(index=raw.index), {}

    def get(*names):
        s = _pick(raw, *names)
        if s is None:
            log(f"    WARNING [{key}] column {names} not found")
            return pd.Series(np.nan, index=raw.index)
        return s

    out["age"] = pd.to_numeric(get("Age"), errors="coerce")
    notes["age"] = "Age"
    out["sex"] = get("Sex").map(lambda v: {"male": 1.0, "m": 1.0, "fmale": 0.0, "female": 0.0, "f": 0.0}
                                .get(str(v).strip().lower(), np.nan))
    notes["sex"] = "Sex (Male = 1, Fmale = 0)"
    typ, aty, non = _yn(get("Typical Chest Pain")), _yn(get("Atypical")), _yn(get("Nonanginal"))
    out["cp"] = np.select([typ == 1, aty == 1, non == 1], [1.0, 2.0, 3.0], default=4.0)
    notes["cp"] = "Typical Chest Pain -> 1, Atypical -> 2, Nonanginal -> 3, none -> 4 (asymptomatic)"
    out["trestbps"] = pd.to_numeric(get("BP"), errors="coerce")
    notes["trestbps"] = "BP"
    tg = pd.to_numeric(get("TG"), errors="coerce")
    tc = pd.to_numeric(get("LDL"), errors="coerce") + pd.to_numeric(get("HDL"), errors="coerce") + tg / 5
    out["chol"] = tc.where(tg < 400)
    notes["chol"] = "derived: LDL + HDL + TG/5 (Friedewald; missing if TG >= 400)"
    fbs = pd.to_numeric(get("FBS"), errors="coerce")
    out["fbs"] = (fbs > 120).astype(float).where(fbs.notna())
    notes["fbs"] = "FBS > 120 mg/dl"
    lvh = _yn(get("LVH"))
    st = pd.concat([_yn(get("St Elevation")), _yn(get("St Depression")), _yn(get("Tinversion"))], axis=1).max(axis=1)
    out["restecg"] = np.select([lvh == 1, st == 1], [2.0, 1.0], default=0.0)
    notes["restecg"] = "LVH -> 2, ST elevation/depression or T inversion -> 1, else 0"
    for f in ["thalach", "exang", "oldpeak", "slope", "ca", "thal"]:
        out[f] = np.nan
        notes[f] = "not recorded"
    out["target"] = get("Cath").map(lambda v: {"cad": 1.0, "normal": 0.0}.get(str(v).strip().lower(), np.nan))
    notes["target"] = "Cath (Cad = 1, Normal = 0)"
    return _finish(out, key), notes


LOADERS = {"load_uci": load_uci, "load_india": load_india, "load_tehran": load_tehran}


def load_all(cfg, log, out):
    frames, harmon, sources = {}, {}, {}
    for key in cfg.sites:
        if key not in SITES:
            raise SystemExit(f"Unknown site '{key}'. Known sites: {', '.join(SITES)}")
        site = SITES[key]
        path = ensure_site(site, cfg, log)
        if path is None:
            if key == cfg.reference_site:
                raise SystemExit(f"The reference site '{key}' is required. See the message above.")
            log(f"  [{key}] skipped (file not available)")
            continue
        df, notes = LOADERS[site.loader](path, key, log)
        frames[key], harmon[key], sources[key] = df, notes, path
        flag = "" if len(df) == site.n_expected else f"   <-- expected {site.n_expected}, please check the file"
        log(f"  {site.short:14s} n={len(df):4d}  disease={int(df.target.sum()):4d} ({df.target.mean():.1%})  "
            f"file: {path}{flag}")
    if len(frames) < 2:
        raise SystemExit("At least two sites are needed (the reference site and one external site).")
    # harmonisation table
    H = pd.DataFrame({k: [harmon[k].get(f, "") for f in FEATURES + ["target"]] for k in frames},
                     index=FEATURES + ["target"])
    H.index.name = "feature"
    H.to_csv(os.path.join(out["tab"], "T0a_harmonisation.csv"))
    # category counts (to check codings by eye)
    rows = []
    for k, d in frames.items():
        for f in CATEGORICAL + ["target"]:
            vc = d[f].value_counts(dropna=False).sort_index()
            for v, n in vc.items():
                rows.append({"site": k, "feature": f, "value": "missing" if pd.isna(v) else v, "count": int(n)})
    pd.DataFrame(rows).to_csv(os.path.join(out["tab"], "T0b_category_counts.csv"), index=False)
    # duplicates and overlap with the reference site (leakage check)
    ref = frames[cfg.reference_site][FEATURES].round(2).fillna(-999)
    ref_set = set(map(tuple, ref.to_numpy()))
    rows = []
    for k, d in frames.items():
        t = list(map(tuple, d[FEATURES].round(2).fillna(-999).to_numpy()))
        rows.append({"site": k, "n": len(d), "duplicate_rows_within_site": len(t) - len(set(t)),
                     "rows_identical_to_reference": "" if k == cfg.reference_site else sum(x in ref_set for x in t)})
    ov = pd.DataFrame(rows)
    ov.to_csv(os.path.join(out["tab"], "T0c_duplicates_overlap.csv"), index=False)
    for r in ov.itertuples():
        if r.duplicate_rows_within_site or (r.rows_identical_to_reference not in ("", 0)):
            log(f"  NOTE [{r.site}] duplicates within site: {r.duplicate_rows_within_site}; "
                f"identical to reference: {r.rows_identical_to_reference}")
    return frames, H, sources, ov


# ----------------------------------------------------------------------------------------
# Figure registry: fixed file names, LaTeX labels, captions and paper sections
# ----------------------------------------------------------------------------------------
SECTIONS = [
    ("sec:data", "Data and harmonisation"),
    ("sec:res-internal", "Results: internal validation at the reference hospital"),
    ("sec:res-local", "Results: models trained inside each hospital"),
    ("sec:res-external", "Results: external validation (trained on the reference hospital)"),
    ("sec:res-tests", "Results: quantum versus classical comparisons"),
    ("sec:res-noise", "Results: robustness to hardware noise"),
    ("sec:res-bandwidth", "Results: kernel bandwidth and concentration"),
    ("sec:res-cost", "Results: computational cost"),
]
SECTION_TITLE = dict(SECTIONS)


class FigureRegistry:
    """Saves every figure under a stable name  <key>[_<site>][_<featureset>]  and records its LaTeX metadata.

    file   : figures/<name>.pdf and figures/<name>.png
    label  : fig:<key>[:<site>][:<featureset>]
    snippet: latex/figs/<name>.tex   (figure environment, caption, label)
    """

    def __init__(self, fig_dir, cfg):
        self.fig_dir, self.cfg, self.entries = fig_dir, cfg, []

    def save(self, fig, key, title, caption, section, site=None, fs=None, main=False, width=1.0):
        parts = [key] + ([site] if site else []) + ([fs] if fs else [])
        name = "_".join(slug(p) for p in parts)
        label = "fig:" + ":".join(slug(p) for p in parts)
        if self.cfg.fig_titles and title:
            width_in = fig.get_size_inches()[0]
            wrapped = textwrap.fill(title, width=max(40, int(width_in * 11.5)))
            n_lines = wrapped.count("\n") + 1
            fig.suptitle(wrapped, fontsize=11, fontweight="bold")
            top = 1 - (0.32 * n_lines + 0.15) / fig.get_size_inches()[1]
            fig.tight_layout(rect=(0, 0, 1, max(0.75, top)))
        else:
            fig.tight_layout()
        files = []
        for ext in self.cfg.fig_formats:
            p = os.path.join(self.fig_dir, f"{name}.{ext}")
            fig.savefig(p, dpi=self.cfg.fig_dpi, bbox_inches="tight")
            files.append(os.path.basename(p))
        plt.close(fig)
        self.entries.append({"name": name, "label": label, "title": title, "caption": caption,
                             "section": section, "site": site or "", "feature_set": fs or "",
                             "placement": "main" if main else "supplementary", "width": width, "files": files})
        return name

    def png(self, name):
        return f"{name}.png" if "png" in self.cfg.fig_formats else f"{name}.{self.cfg.fig_formats[0]}"

    def ordered(self):
        order = {s: i for i, (s, _) in enumerate(SECTIONS)}
        return sorted(self.entries, key=lambda e: (order.get(e["section"], 99), self.entries.index(e)))


# ----------------------------------------------------------------------------------------
# Data analysis (tables + figures)
# ----------------------------------------------------------------------------------------
def univariate_auc(x, y):
    m = ~np.isnan(x)
    if m.sum() < 10 or len(np.unique(y[m])) < 2 or len(np.unique(x[m])) < 2:
        return np.nan
    a = roc_auc_score(y[m], x[m])
    return max(a, 1 - a)  # direction-free discrimination


def analyse_data(frames, cfg, out, R, log):
    tabdir = out["tab"]
    sites = list(frames)
    shorts = [site_short(s) for s in sites]
    rows = []
    for s, d in frames.items():
        rec = [f for f in FEATURES if d[f].notna().any()]
        rows.append({"site": s, "hospital": SITES[s].name, "country": SITES[s].country, "n": len(d),
                     "disease": int(d.target.sum()), "prevalence_pct": round(100 * d.target.mean(), 1),
                     "age_mean": round(d.age.mean(), 1), "age_sd": round(d.age.std(), 1),
                     "male_pct": round(100 * d.sex.mean(), 1), "features_recorded": len(rec),
                     "not_recorded": ", ".join(f for f in FEATURES if f not in rec) or "-",
                     "role": "reference" if s == cfg.reference_site else "external"})
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(tabdir, "T1_site_summary.csv"), index=False)

    miss = pd.DataFrame({s: frames[s][FEATURES].isna().mean() for s in sites})
    miss.index.name = "feature"
    (100 * miss).round(1).to_csv(os.path.join(tabdir, "T2_missing_percent.csv"))

    uauc = pd.DataFrame({s: [univariate_auc(frames[s][f].to_numpy(float), frames[s].target.to_numpy())
                             for f in FEATURES] for s in sites}, index=FEATURES)
    uauc.round(3).to_csv(os.path.join(tabdir, "T3_univariate_auc.csv"))
    site_list = ", ".join(tex(site_short(s)) for s in sites)

    # class balance
    fig, ax = plt.subplots(figsize=(1.4 * len(sites) + 2.5, 3.8))
    pos = t1.disease.to_numpy()
    neg = (t1.n - t1.disease).to_numpy()
    ax.bar(shorts, neg, color="#8DA0CB", label="No disease")
    ax.bar(shorts, pos, bottom=neg, color="#FF6B6B", label="Disease")
    for i, (p, n) in enumerate(zip(pos, neg)):
        ax.text(i, p + n + 0.01 * t1.n.max(), f"n={p + n}\n{p / (p + n):.0%}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.18 * t1.n.max())
    ax.set_ylabel("Patients")
    ax.legend(frameon=False, loc="upper left")
    plt.setp(ax.get_xticklabels(), rotation=15)
    R.save(fig, "class-balance", "Sample size and disease prevalence — all hospitals",
           f"Number of patients and prevalence of heart disease at each hospital ({site_list}). "
           f"{tex(site_short(cfg.reference_site))} is the reference (training) site.", "sec:data", main=True,
           width=0.8)

    # missingness / not recorded
    fig, ax = plt.subplots(figsize=(1.2 * len(sites) + 3.5, 5))
    im = ax.imshow(100 * miss.to_numpy(), cmap="Reds", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(sites)), shorts, rotation=20)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(sites)):
            v = 100 * miss.iloc[i, j]
            ax.text(j, i, "n.r." if v == 100 else f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 60 else "black")
    fig.colorbar(im, ax=ax, label="% missing")
    R.save(fig, "missingness", "Missing and not-recorded features — all hospitals",
           "Percentage of missing values for each Cleveland feature after harmonisation. "
           "``n.r.'' marks a feature that the hospital did not record at all.", "sec:data", main=True, width=0.75)

    # distribution shift
    fig, axes = plt.subplots(1, len(NUMERIC), figsize=(3.0 * len(NUMERIC), 3.8))
    for ax, f in zip(axes, NUMERIC):
        data = [frames[s][f].dropna().to_numpy() for s in sites]
        keep = [i for i, x in enumerate(data) if len(x)]
        bp = ax.boxplot([data[i] for i in keep], patch_artist=True, widths=0.6)
        for patch, i in zip(bp["boxes"], keep):
            patch.set_facecolor(SITE_COLOR.get(sites[i], "#CADCFC"))
            patch.set_alpha(0.55)
        ax.set_xticks(range(1, len(keep) + 1), [shorts[i] for i in keep], rotation=40, fontsize=8)
        ax.set_title(FEATURE_LABEL[f], fontsize=9)
    R.save(fig, "distribution-shift", "Distribution of numeric features — all hospitals",
           "Distribution shift of the numeric features across hospitals (box plots; features that a hospital "
           "did not record are omitted).", "sec:data", main=False)

    # univariate AUC
    fig, ax = plt.subplots(figsize=(1.2 * len(sites) + 3.5, 5))
    im = ax.imshow(uauc.to_numpy(), cmap="viridis", vmin=0.5, vmax=0.85, aspect="auto")
    ax.set_xticks(range(len(sites)), shorts, rotation=20)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(sites)):
            v = uauc.iloc[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if (not np.isnan(v) and v < 0.7) else "black")
    fig.colorbar(im, ax=ax, label="Univariate AUC (direction-free)")
    R.save(fig, "univariate-auc", "Univariate AUC of each feature — all hospitals",
           "Direction-free univariate ROC AUC of every feature at every hospital; a feature whose value "
           "changes between hospitals is a candidate cause of poor transport.", "sec:data", main=True, width=0.75)

    # per-hospital feature profile (regenerated for every input data set)
    for s in sites:
        d = frames[s]
        fig, axes = plt.subplots(1, len(NUMERIC), figsize=(3.0 * len(NUMERIC), 3.4))
        for ax, f in zip(axes, NUMERIC):
            v0, v1 = d.loc[d.target == 0, f].dropna(), d.loc[d.target == 1, f].dropna()
            if len(v0) + len(v1) == 0:
                ax.text(0.5, 0.5, "not recorded", ha="center", va="center", transform=ax.transAxes, color="#A3322D")
                ax.set_xticks([])
            else:
                bp = ax.boxplot([v0, v1], patch_artist=True, widths=0.55)
                for patch, c in zip(bp["boxes"], ["#8DA0CB", "#FF6B6B"]):
                    patch.set_facecolor(c)
                ax.set_xticks([1, 2], ["No disease", "Disease"], fontsize=8)
            ax.set_title(FEATURE_LABEL[f], fontsize=9)
        R.save(fig, "feature-profile", f"Numeric features by outcome — {site_name(s)}",
               f"Numeric features of patients with and without heart disease at {tex(site_name(s))} "
               f"(n = {len(d)}, prevalence {d.target.mean():.0%}).", "sec:data", site=s, main=False)

    log("Data analysis tables and figures written.")
    return t1, miss, uauc


def transportable_candidates(miss, cfg):
    worst = miss.max(axis=1)
    return [f for f in FEATURES if worst[f] <= cfg.missing_threshold]


# ----------------------------------------------------------------------------------------
# Preprocessing (fitted on training data only)
# ----------------------------------------------------------------------------------------
class Preprocessor:
    """Impute (median / mode) -> optional RFE selection -> Min-Max to [0,1] with clipping."""

    def __init__(self, candidates, select_k=None, seed=0):
        self.candidates = list(candidates)
        self.select_k = select_k
        self.seed = seed
        self.features = list(candidates)

    def _impute(self, df):
        X = df[self.candidates].copy()
        for c in self.candidates:
            X[c] = X[c].fillna(self.fill_[c])
        return X

    def fit(self, df):
        self.fill_ = {}
        for c in self.candidates:
            col = df[c]
            if col.notna().sum() == 0:
                self.fill_[c] = 0.0
            elif c in CATEGORICAL:
                self.fill_[c] = float(col.mode().iloc[0])
            else:
                self.fill_[c] = float(col.median())
        Xi = self._impute(df)
        if self.select_k and self.select_k < len(self.candidates):
            Z = StandardScaler().fit_transform(Xi.to_numpy(float))
            rfe = RFE(LogisticRegression(max_iter=5000), n_features_to_select=self.select_k)
            rfe.fit(Z, df["target"].to_numpy())
            self.features = [c for c, keep in zip(self.candidates, rfe.support_) if keep]
        else:
            self.features = list(self.candidates)
        self.scaler_ = MinMaxScaler().fit(Xi[self.features].to_numpy(float))
        return self

    def transform(self, df):
        Xi = self._impute(df)
        Z = self.scaler_.transform(Xi[self.features].to_numpy(float))
        return np.clip(Z, 0.0, 1.0)


# ----------------------------------------------------------------------------------------
# Quantum kernels
# ----------------------------------------------------------------------------------------
def qiskit_available():
    try:
        importlib.import_module("qiskit")
        importlib.import_module("qiskit_machine_learning")
        return True
    except Exception:  # noqa: BLE001
        return False


def _pairs(n, entanglement):
    if n < 2:
        return []
    if entanglement == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if entanglement == "circular":
        return [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if n > 2 else [])
    return [(i, i + 1) for i in range(n - 1)]  # linear


def numpy_statevectors(X, fmap, reps, entanglement):
    """Exact statevectors of Qiskit's ZFeatureMap / ZZFeatureMap (alpha=2, default data maps).

    One repetition = H on every qubit, then P(2*x_i) on qubit i, then (ZZ only) for every pair
    (i, j): CX(i,j) P(2*(pi-x_i)*(pi-x_j)) on j, CX(i,j).  All phase gates are diagonal, so a
    repetition is H^{(x)n} followed by a diagonal phase vector.
    """
    X = np.atleast_2d(X)
    n = X.shape[1]
    dim = 2 ** n
    bits = ((np.arange(dim)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)  # (dim, n)
    H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Hn = np.array([[1.0]])
    for _ in range(n):
        Hn = np.kron(Hn, H1)
    pairs = _pairs(n, entanglement) if fmap == "ZZ" else []
    out = np.empty((len(X), dim), dtype=complex)
    for k, x in enumerate(X):
        phase = bits @ (2.0 * x)
        for i, j in pairs:
            xor = np.abs(bits[:, i] - bits[:, j])
            phase = phase + 2.0 * (np.pi - x[i]) * (np.pi - x[j]) * xor
        psi = np.zeros(dim, dtype=complex)
        psi[0] = 1.0
        for _ in range(reps):
            psi = Hn @ psi
            psi = psi * np.exp(1j * phase)
        out[k] = psi
    return out


def layers_of_feature_map(n, fmap, reps, entanglement):
    """Approximate circuit depth of U(x) (used by the global-depolarising noise model)."""
    per_rep = 2 + (3 * len(_pairs(n, entanglement)) if fmap == "ZZ" else 0)
    return reps * per_rep


class KernelEngine:
    """Fidelity kernel |<phi(a)|phi(b)>|^2 via Qiskit (FidelityStatevectorKernel) or NumPy."""

    def __init__(self, backend, fmap="Z", reps=2, entanglement="linear"):
        self.backend, self.fmap, self.reps, self.entanglement = backend, fmap, reps, entanglement
        self._qk = {}

    def _qiskit_kernel(self, n):
        if n not in self._qk:
            from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap
            from qiskit_machine_learning.kernels import FidelityStatevectorKernel
            if self.fmap == "Z":
                fm = ZFeatureMap(feature_dimension=n, reps=self.reps)
            else:
                fm = ZZFeatureMap(feature_dimension=n, reps=self.reps, entanglement=self.entanglement)
            self._qk[n] = FidelityStatevectorKernel(feature_map=fm)
        return self._qk[n]

    def gram(self, A, B=None):
        A = np.atleast_2d(A)
        if self.backend == "qiskit":
            k = self._qiskit_kernel(A.shape[1])
            K = k.evaluate(A) if B is None else k.evaluate(A, np.atleast_2d(B))
            return np.real(np.asarray(K, dtype=float))
        SA = numpy_statevectors(A, self.fmap, self.reps, self.entanglement)
        SB = SA if B is None else numpy_statevectors(np.atleast_2d(B), self.fmap, self.reps, self.entanglement)
        return np.abs(SA.conj() @ SB.T) ** 2


def add_kernel_noise(K, n_qubits, layers, depol_p=0.0, shots=None, rng=None, symmetric=False):
    """Global depolarising noise on the fidelity circuit U(x)U(x')^dagger and/or finite shots.

    Depolarising: K -> f*K + (1-f)/2^n with f=(1-p)^(2*layers)  (Thanasilp et al., 2024).
    Shots: each entry is the fraction of all-zero outcomes in `shots` samples (binomial).
    """
    K = np.array(K, dtype=float)
    if depol_p and depol_p > 0:
        f = (1.0 - depol_p) ** (2 * layers)
        K = f * K + (1.0 - f) / (2 ** n_qubits)
    if shots:
        rng = rng or np.random.default_rng(0)
        Ks = rng.binomial(int(shots), np.clip(K, 0.0, 1.0)) / float(shots)
        if symmetric:
            Ks = np.triu(Ks, 1)
            Ks = Ks + Ks.T
        K = Ks
    if symmetric:
        np.fill_diagonal(K, 1.0)
    return K


def kernel_selfcheck(log):
    """Compare the NumPy statevectors with Qiskit's FidelityStatevectorKernel."""
    if not qiskit_available():
        log("Kernel self-check skipped (Qiskit not installed): NumPy backend will be used.")
        return None
    rng = np.random.default_rng(0)
    worst = 0.0
    for fmap in ("Z", "ZZ"):
        for n in (2, 4, 5):
            X = rng.uniform(0, 1, (6, n))
            Kq = KernelEngine("qiskit", fmap, 2, "linear").gram(X)
            Kn = KernelEngine("numpy", fmap, 2, "linear").gram(X)
            worst = max(worst, float(np.abs(Kq - Kn).max()))
    ok = worst < 1e-8
    log(f"Kernel self-check (Qiskit vs NumPy, Z and ZZ maps): max |diff| = {worst:.2e} -> "
        f"{'OK' if ok else 'MISMATCH, Qiskit kernel will be used'}")
    return f"{worst:.1e}"


# ----------------------------------------------------------------------------------------
# Models (uniform interface: fit(X, y) -> self ; score(X) -> continuous ; predict(X))
# ----------------------------------------------------------------------------------------
class SklearnModel:
    """Wraps a scikit-learn estimator. SVCs are scored with decision_function (threshold 0),
    everything else with predict_proba (threshold 0.5)."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, y)
        inner = getattr(self.est, "best_estimator_", self.est)
        self.is_probabilistic = (not isinstance(inner, SVC)) and hasattr(inner, "predict_proba")
        self.threshold = 0.5 if self.is_probabilistic else 0.0
        return self

    def score(self, X):
        if self.is_probabilistic:
            return self.est.predict_proba(X)[:, 1]
        return self.est.decision_function(X)

    def predict(self, X):
        s = self.score(X)
        return (s >= 0.5).astype(int) if self.is_probabilistic else (s > 0).astype(int)


class QuantumKernelSVC:
    """SVC on a precomputed quantum fidelity kernel (identical to qiskit-ml QSVC)."""

    is_probabilistic = False
    threshold = 0.0

    def __init__(self, engine, angle_scale=1.0, C=1000.0, C_grid=None, depol_p=0.0, shots=None, seed=0):
        self.engine, self.scale, self.C, self.C_grid = engine, angle_scale, C, C_grid
        self.depol_p, self.shots, self.seed = depol_p, shots, seed

    def _noise(self, K, n, symmetric):
        layers = layers_of_feature_map(n, self.engine.fmap, self.engine.reps, self.engine.entanglement)
        return add_kernel_noise(K, n, layers, self.depol_p, self.shots, self.rng_, symmetric)

    def fit(self, X, y, K_exact=None):
        self.rng_ = np.random.default_rng(self.seed)
        self.Xtr_ = np.asarray(X, float) * self.scale
        K = self.engine.gram(self.Xtr_) if K_exact is None else K_exact
        self.K_train_exact_ = K
        K = self._noise(K, self.Xtr_.shape[1], symmetric=True)
        C = self.C
        if self.C_grid:
            C = self._choose_C(K, np.asarray(y))
        self.C_ = C
        self.svc_ = SVC(kernel="precomputed", C=C).fit(K, y)
        return self

    def _choose_C(self, K, y):
        skf = StratifiedKFold(n_splits=min(5, int(np.bincount(y).min())), shuffle=True, random_state=self.seed)
        best, best_auc = self.C_grid[0], -1
        for C in self.C_grid:
            aucs = []
            for tr, va in skf.split(K, y):
                m = SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr, tr)], y[tr])
                s = m.decision_function(K[np.ix_(va, tr)])
                if len(np.unique(y[va])) == 2:
                    aucs.append(roc_auc_score(y[va], s))
            if aucs and np.mean(aucs) > best_auc:
                best, best_auc = C, float(np.mean(aucs))
        return best

    def test_kernel(self, X, K_exact=None):
        Xs = np.asarray(X, float) * self.scale
        K = self.engine.gram(Xs, self.Xtr_) if K_exact is None else K_exact
        return self._noise(K, Xs.shape[1], symmetric=False)

    def score(self, X, K_exact=None):
        return self.svc_.decision_function(self.test_kernel(X, K_exact))

    def predict(self, X):
        return (self.score(X) > 0).astype(int)


class BaggingQSVC:
    """Bagging of quantum-kernel SVCs as in sklearn BaggingClassifier(max_samples, max_features,
    bootstrap=True).  Defaults (1.0, 1.0) are those of the original study: every member is trained on a
    bootstrap sample of the full training-set size, drawn with replacement, and on all features (so all
    members share one n-qubit feature map).  max_features < 1 gives each member a random feature subset
    (a smaller feature map).  Score = fraction of positive votes (hard voting, as sklearn does for SVCs)."""

    is_probabilistic = True
    threshold = 0.5

    def __init__(self, engine, n_estimators=100, max_samples=1.0, max_features=1.0, angle_scale=1.0,
                 C=1000.0, seed=0, C_grid=None):
        self.engine, self.n, self.ms, self.mf = engine, n_estimators, max_samples, max_features
        self.scale, self.C, self.seed, self.C_grid = angle_scale, C, seed, C_grid

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.Xtr_ = np.asarray(X, float) * self.scale
        y = np.asarray(y)
        n, d = self.Xtr_.shape
        n_rows, n_feat = max(2, int(self.ms * n)), max(1, int(self.mf * d))
        self.C_ = self.C
        if self.C_grid:   # one C for all members, chosen by inner CV on the full-feature kernel
            helper = QuantumKernelSVC(self.engine, 1.0, C_grid=self.C_grid, seed=self.seed)
            self.C_ = helper._choose_C(self.engine.gram(self.Xtr_), y)
        self.gram_cache_ = {}
        self.members_ = []
        for _ in range(self.n):
            while True:
                rows = rng.integers(0, n, n_rows)
                if len(np.unique(y[rows])) == 2:
                    break
            feats = tuple(sorted(rng.choice(d, n_feat, replace=False)))
            if feats not in self.gram_cache_:
                self.gram_cache_[feats] = self.engine.gram(self.Xtr_[:, feats])
            K = self.gram_cache_[feats][np.ix_(rows, rows)]
            svc = SVC(kernel="precomputed", C=self.C_).fit(K, y[rows])
            self.members_.append((rows, feats, svc))
        return self

    def score(self, X):
        Xs = np.asarray(X, float) * self.scale
        cache, votes = {}, np.zeros(len(Xs))
        for rows, feats, svc in self.members_:
            if feats not in cache:
                cache[feats] = self.engine.gram(Xs[:, feats], self.Xtr_[:, feats])
            votes += svc.predict(cache[feats][:, rows])
        return votes / len(self.members_)

    def predict(self, X):
        return (self.score(X) >= 0.5).astype(int)


def _algorithm_globals_seed(seed):
    for mod in ("qiskit_machine_learning.utils", "qiskit_algorithms.utils"):
        try:
            importlib.import_module(mod).algorithm_globals.random_seed = seed
        except Exception:  # noqa: BLE001
            pass


def _make_sampler():
    try:
        from qiskit.primitives import Sampler  # V1 reference sampler (Qiskit 1.x), as in the paper code
        return Sampler()
    except Exception:  # noqa: BLE001
        from qiskit.primitives import StatevectorSampler
        return StatevectorSampler()


def _optimizers():
    try:
        from qiskit_algorithms.optimizers import SPSA, L_BFGS_B
    except Exception:  # noqa: BLE001
        from qiskit_machine_learning.optimizers import SPSA, L_BFGS_B
    return SPSA, L_BFGS_B


class VariationalModel:
    """Paper VQC / QNN: StandardScaler -> PCA(2) -> MinMax[0,1] -> 2-qubit circuit (fitted on train)."""

    is_probabilistic = True
    threshold = 0.5

    def __init__(self, kind, maxiter, seed=0):
        self.kind, self.maxiter, self.seed = kind, maxiter, seed
        self.proba_mode = "unknown"

    def _reduce_fit(self, X):
        self.std_ = StandardScaler().fit(X)
        self.pca_ = PCA(n_components=2, random_state=self.seed).fit(self.std_.transform(X))
        self.mm_ = MinMaxScaler().fit(self.pca_.transform(self.std_.transform(X)))

    def _reduce(self, X):
        return np.clip(self.mm_.transform(self.pca_.transform(self.std_.transform(X))), 0, 1)

    def fit(self, X, y):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import ZFeatureMap, TwoLocal, RealAmplitudes
        _algorithm_globals_seed(self.seed)
        SPSA, L_BFGS_B = _optimizers()
        self._reduce_fit(X)
        Z = self._reduce(X)
        y = np.asarray(y).astype(int)
        sampler = _make_sampler()
        rng = np.random.default_rng(self.seed)
        if self.kind == "VQC":
            from qiskit_machine_learning.algorithms import VQC
            fm = ZFeatureMap(feature_dimension=2, reps=2)
            ansatz = TwoLocal(2, ["ry", "rz"], "cz", reps=3)
            init = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
            self.model_ = VQC(feature_map=fm, ansatz=ansatz, optimizer=SPSA(maxiter=self.maxiter),
                              sampler=sampler, initial_point=init)
        else:
            from qiskit_machine_learning.algorithms import NeuralNetworkClassifier
            from qiskit_machine_learning.neural_networks import SamplerQNN
            fm = ZFeatureMap(2)
            ansatz = RealAmplitudes(2, reps=2)
            qc = QuantumCircuit(2)
            qc.append(fm, range(2))
            qc.append(ansatz, range(2))

            def parity(x):
                return "{:b}".format(x).count("1") % 2

            qnn = SamplerQNN(circuit=qc, input_params=fm.parameters, weight_params=ansatz.parameters,
                             interpret=parity, output_shape=2, sampler=sampler)
            init = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
            self.model_ = NeuralNetworkClassifier(neural_network=qnn, optimizer=L_BFGS_B(maxiter=self.maxiter),
                                                  loss="absolute_error", initial_point=init)
        self.model_.fit(Z, y)
        return self

    def score(self, X):
        Z = self._reduce(X)
        try:
            p = np.asarray(self.model_.predict_proba(Z))
            self.proba_mode = "predict_proba"
            return p[:, 1] if p.ndim == 2 else p
        except Exception:  # noqa: BLE001
            pass
        try:
            p = np.asarray(self.model_.neural_network.forward(Z, self.model_.weights))
            self.proba_mode = "forward"
            return p[:, 1]
        except Exception:  # noqa: BLE001
            self.proba_mode = "hard labels (AUC not reliable)"
            return np.asarray(self.model_.predict(Z)).ravel().astype(float)

    def predict(self, X):
        return (self.score(X) >= 0.5).astype(int)


@dataclass
class ModelSpec:
    name: str
    family: str          # classical | quantum
    factory: object
    quantum_kind: str = ""


def build_specs(cfg, backend):
    s = cfg.seed
    eng_z = lambda: KernelEngine(backend, "Z", cfg.feature_map_reps)                       # noqa: E731
    eng_zz = lambda: KernelEngine(backend, "ZZ", cfg.feature_map_reps, cfg.zz_entanglement)  # noqa: E731
    grid = cfg.qsvc_C_grid if cfg.tune_quantum_C else None
    specs = [
        ModelSpec("LR", "classical", lambda: SklearnModel(LogisticRegression(max_iter=5000))),
        ModelSpec("SVM-RBF", "classical", lambda: SklearnModel(GridSearchCV(
            SVC(), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}, cv=5, scoring="roc_auc",
            n_jobs=-1))),
        ModelSpec("RF", "classical", lambda: SklearnModel(GridSearchCV(
            RandomForestClassifier(n_estimators=300, random_state=s),
            {"max_depth": [None, 3, 5], "min_samples_leaf": [1, 5]}, cv=5, scoring="roc_auc", n_jobs=-1))),
        ModelSpec("GBM", "classical", lambda: SklearnModel(HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=s))),
        ModelSpec("MLP", "classical", lambda: SklearnModel(MLPClassifier(max_iter=1000, random_state=s))),
        ModelSpec("QSVC-Z", "quantum", lambda: QuantumKernelSVC(
            eng_z(), cfg.angle_scale, C=cfg.qsvc_C, C_grid=grid, seed=s), "kernel"),
        ModelSpec("QSVC-ZZ", "quantum", lambda: QuantumKernelSVC(
            eng_zz(), cfg.angle_scale, C=cfg.qsvc_C, C_grid=grid, seed=s), "kernel"),
        ModelSpec("Bagging-QSVC", "quantum", lambda: BaggingQSVC(
            eng_z(), cfg.bagging_estimators, cfg.bagging_max_samples, cfg.bagging_max_features,
            cfg.angle_scale, cfg.qsvc_C, seed=s, C_grid=grid), "kernel"),
    ]
    if cfg.run_variational and backend == "qiskit":
        specs += [ModelSpec("VQC", "quantum", lambda: VariationalModel("VQC", cfg.vqc_maxiter, s), "variational"),
                  ModelSpec("QNN", "quantum", lambda: VariationalModel("QNN", cfg.qnn_maxiter, s), "variational")]
    return specs


# ----------------------------------------------------------------------------------------
# Metrics and statistics
# ----------------------------------------------------------------------------------------
METRICS = ["AUC", "PR_AUC", "Accuracy", "Balanced_Acc", "Sensitivity", "Specificity",
           "Precision", "NPV", "F1", "MCC", "Brier"]


def compute_metrics(y, score, pred, probabilistic):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    both = len(np.unique(y)) == 2
    return {
        "AUC": roc_auc_score(y, score) if both else np.nan,
        "PR_AUC": average_precision_score(y, score) if both else np.nan,
        "Accuracy": (tp + tn) / len(y),
        "Balanced_Acc": np.nanmean([sens, spec]),
        "Sensitivity": sens, "Specificity": spec, "Precision": prec, "NPV": npv,
        "F1": 2 * prec * sens / (prec + sens) if (prec + sens) and not np.isnan(prec) else 0.0,
        "MCC": matthews_corrcoef(y, pred) if both else np.nan,
        "Brier": float(np.mean((np.clip(score, 0, 1) - y) ** 2)) if probabilistic else np.nan,
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def _fast_auc(y, s):
    r = stats.rankdata(s)
    npos = y.sum()
    nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def bootstrap_metrics(y, score, pred, probabilistic, B, rng):
    """Stratified bootstrap percentile 95% CIs for every metric."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return {}
    draws = {m: [] for m in METRICS}
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yy, ss, pp = y[idx], np.asarray(score)[idx], np.asarray(pred)[idx]
        tp = int(((pp == 1) & (yy == 1)).sum()); fn = int(((pp == 0) & (yy == 1)).sum())
        tn = int(((pp == 0) & (yy == 0)).sum()); fp = int(((pp == 1) & (yy == 0)).sum())
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        prec = tp / (tp + fp) if tp + fp else np.nan
        npv = tn / (tn + fn) if tn + fn else np.nan
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        draws["AUC"].append(_fast_auc(yy, ss))
        draws["PR_AUC"].append(average_precision_score(yy, ss))
        draws["Accuracy"].append((tp + tn) / len(yy))
        draws["Balanced_Acc"].append((sens + spec) / 2)
        draws["Sensitivity"].append(sens); draws["Specificity"].append(spec)
        draws["Precision"].append(prec); draws["NPV"].append(npv)
        draws["F1"].append(2 * prec * sens / (prec + sens) if prec and (prec + sens) else 0.0)
        draws["MCC"].append((tp * tn - fp * fn) / den if den else 0.0)
        draws["Brier"].append(float(np.mean((np.clip(ss, 0, 1) - yy) ** 2)) if probabilistic else np.nan)
    return {m: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for m, v in draws.items()
            if not np.all(np.isnan(np.asarray(v, float)))}


def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def delong_test(y, s1, s2):
    """Paired DeLong test for two correlated ROC AUCs (Sun & Xu 2014 fast algorithm)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")
    m = int(y.sum())
    n = len(y) - m
    preds = np.vstack([np.asarray(s1, float)[order], np.asarray(s2, float)[order]])
    tx = np.array([_midrank(p[:m]) for p in preds])
    ty = np.array([_midrank(p[m:]) for p in preds])
    tz = np.array([_midrank(p) for p in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return aucs, diff, 1.0
    z = diff / math.sqrt(var)
    return aucs, diff, float(2 * stats.norm.sf(abs(z)))


def paired_bootstrap_auc_diff(y, s1, s2, B, rng):
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(_fast_auc(y[idx], np.asarray(s1)[idx]) - _fast_auc(y[idx], np.asarray(s2)[idx]))
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def corrected_resampled_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected t-test for repeated K-fold CV."""
    d = np.asarray(diffs, float)
    J = len(d)
    if J < 2 or d.std(ddof=1) == 0:
        return np.nan, np.nan
    var = (1 / J + n_test / n_train) * d.var(ddof=1)
    t = d.mean() / math.sqrt(var)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))



# ----------------------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------------------
def make_preprocessor(fs_name, candidates, cfg):
    if fs_name == "published":
        return Preprocessor(PUBLISHED5, None, cfg.seed)
    return Preprocessor(candidates, cfg.transportable_k, cfg.seed)


def fit_score(spec, Xtr, ytr, Xte):
    model = spec.factory()
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    s = np.asarray(model.score(Xte), float)
    t_pred = time.perf_counter() - t0
    thr = getattr(model, "threshold", 0.5)
    pred = (s > thr).astype(int) if thr == 0.0 else (s >= thr).astype(int)
    extra = getattr(model, "proba_mode", "")
    return model, s, pred, t_fit, t_pred, extra


def cross_validate(df, site, scope, fs_name, candidates, specs, cfg, log, repeats):
    """Repeated stratified K-fold CV inside one hospital (scope = reference | local)."""
    y_all = df["target"].to_numpy()
    minority = int(min(y_all.sum(), len(y_all) - y_all.sum()))
    k = min(cfg.cv_splits, minority)
    if k < 2:
        log(f"    [{fs_name}] {site}: too few patients in one class for CV — skipped")
        return pd.DataFrame(), {}
    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats, random_state=cfg.seed)
    rows, oof = [], {sp.name: np.full(len(y_all), np.nan) for sp in specs}
    for f, (tr, va) in enumerate(rskf.split(df, y_all)):
        prep = make_preprocessor(fs_name, candidates, cfg).fit(df.iloc[tr])
        Xtr, Xva = prep.transform(df.iloc[tr]), prep.transform(df.iloc[va])
        for sp in specs:
            try:
                model, s, pred, tf, tp, extra = fit_score(sp, Xtr, y_all[tr], Xva)
            except Exception as exc:  # noqa: BLE001  (e.g. a class too small for an inner CV)
                log(f"    WARNING [{fs_name}] {site} fold {f + 1}: {sp.name} failed ({exc})")
                continue
            met = compute_metrics(y_all[va], s, pred, getattr(model, "is_probabilistic", False))
            rows.append({"feature_set": fs_name, "site": site, "scope": scope, "model": sp.name,
                         "family": sp.family, "fold": f, "n_train": len(tr), "n_test": len(va), "fit_s": tf,
                         "predict_s": tp, "score_mode": extra, **met})
            if f < k:  # first repeat -> out-of-fold scores for the ROC plot
                oof[sp.name][va] = s
    log(f"    [{fs_name}] CV at {site_short(site)} ({scope}, {k}x{repeats} folds) done")
    return pd.DataFrame(rows), oof


def external_validation(frames, fs_name, candidates, specs, cfg, log):
    ref = cfg.reference_site
    train = frames[ref]
    ext_sites = [s for s in frames if s != ref]
    prep = make_preprocessor(fs_name, candidates, cfg).fit(train)
    Xtr, ytr = prep.transform(train), train["target"].to_numpy()
    tests = {s: (prep.transform(frames[s]), frames[s]["target"].to_numpy()) for s in ext_sites}
    if len(ext_sites) > 1:
        pooled = pd.concat([frames[s] for s in ext_sites], ignore_index=True)
        tests[POOLED] = (prep.transform(pooled), pooled["target"].to_numpy())
    rows, scores, preds_rows, fitted = [], {}, [], {}
    rng = np.random.default_rng(cfg.seed)
    for sp in specs:
        model = sp.factory()
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        t_fit = time.perf_counter() - t0
        fitted[sp.name] = model
        for site, (X, y) in tests.items():
            t0 = time.perf_counter()
            s = np.asarray(model.score(X), float)
            t_pred = time.perf_counter() - t0
            thr = getattr(model, "threshold", 0.5)
            pred = (s > thr).astype(int) if thr == 0.0 else (s >= thr).astype(int)
            prob = getattr(model, "is_probabilistic", False)
            met = compute_metrics(y, s, pred, prob)
            ci = bootstrap_metrics(y, s, pred, prob, cfg.n_bootstrap, rng)
            row = {"feature_set": fs_name, "model": sp.name, "family": sp.family, "site": site,
                   "n": len(y), "prevalence": float(np.mean(y)), "fit_s": t_fit, "predict_s": t_pred,
                   "score_mode": getattr(model, "proba_mode", ""), **met}
            for m, (lo, hi) in ci.items():
                row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
            rows.append(row)
            scores[(sp.name, site)] = (y, s, pred)
            if site != POOLED:
                for i in range(len(y)):
                    preds_rows.append({"feature_set": fs_name, "model": sp.name, "site": site, "patient_index": i,
                                       "y_true": int(y[i]), "score": float(s[i]), "y_pred": int(pred[i])})
        log(f"    [{fs_name}] external: {sp.name:24s} fit {t_fit:7.2f}s  "
            + "  ".join(f"{site_short(r['site'])[:7]}={r['AUC']:.3f}" for r in rows if r["model"] == sp.name))
    return pd.DataFrame(rows), scores, pd.DataFrame(preds_rows), prep, tests, fitted


def pairwise_tests(ext_scores, specs, fs_name, cfg):
    rng = np.random.default_rng(cfg.seed + 1)
    rows, comp = [], cfg.comparator
    sites = list(dict.fromkeys(k[1] for k in ext_scores))
    for sp in specs:
        if sp.family != "quantum":
            continue
        for site in sites:
            if (comp, site) not in ext_scores or (sp.name, site) not in ext_scores:
                continue
            y, s_q, _ = ext_scores[(sp.name, site)]
            _, s_c, _ = ext_scores[(comp, site)]
            if len(np.unique(y)) < 2:
                continue
            aucs, diff, p = delong_test(y, s_q, s_c)
            lo, hi = paired_bootstrap_auc_diff(y, s_q, s_c, cfg.n_bootstrap, rng)
            rows.append({"feature_set": fs_name, "site": site, "quantum_model": sp.name, "comparator": comp,
                         "AUC_quantum": aucs[0], "AUC_comparator": aucs[1], "delta_AUC": diff,
                         "delta_lo": lo, "delta_hi": hi, "DeLong_p": p})
    return pd.DataFrame(rows)


def internal_tests(cv_df, cfg, fs_name):
    rows = []
    for site, g in cv_df.groupby("site", sort=False):
        comp = g[g.model == cfg.comparator].sort_values("fold")
        if comp.empty:
            continue
        for m in g[g.family == "quantum"].model.unique():
            q = g[g.model == m].sort_values("fold")
            common = np.intersect1d(q.fold, comp.fold)
            d = (q.set_index("fold").loc[common, "AUC"] - comp.set_index("fold").loc[common, "AUC"]).to_numpy()
            t, p = corrected_resampled_ttest(d, q.n_train.mean(), q.n_test.mean())
            rows.append({"feature_set": fs_name, "site": site, "scope": g.scope.iloc[0], "quantum_model": m,
                         "comparator": cfg.comparator, "mean_delta_AUC": float(np.nanmean(d)), "t": t,
                         "p_corrected": p})
    return pd.DataFrame(rows)


def noise_experiment(tests, prep, frames, fs_name, cfg, backend, log):
    """Exact kernels are computed once; shots / depolarising noise are applied on top (C re-tuned per setting)."""
    train = frames[cfg.reference_site]
    Xtr, ytr = prep.transform(train), train["target"].to_numpy()
    rows = []
    for fmap in ("Z", "ZZ"):
        eng = KernelEngine(backend, fmap, cfg.feature_map_reps, cfg.zz_entanglement)
        Xs = Xtr * cfg.angle_scale
        K_tr = eng.gram(Xs)
        K_te = {s: eng.gram(X * cfg.angle_scale, Xs) for s, (X, _) in tests.items()}
        for p in cfg.depol_list:
            for shots in cfg.shots_list:
                reps = cfg.shots_repeats if shots else 1
                for r in range(reps):
                    # global depolarising noise only rescales the kernel (equivalent to changing C):
                    # C is re-tuned on every noisy kernel so that noise is not confounded with regularisation.
                    m = QuantumKernelSVC(eng, cfg.angle_scale, C_grid=cfg.qsvc_C_grid, depol_p=p, shots=shots,
                                         seed=cfg.seed + 1000 * r).fit(Xtr, ytr, K_exact=K_tr)
                    for site, (X, y) in tests.items():
                        s = m.score(X, K_exact=K_te[site])
                        auc = roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan
                        rows.append({"feature_set": fs_name, "feature_map": fmap, "depol_p": p,
                                     "shots": shots if shots else "exact", "repeat": r, "site": site,
                                     "AUC": auc, "Accuracy": float(np.mean((s > 0).astype(int) == y))})
        log(f"    [{fs_name}] noise experiment done for QSVC-{fmap}")
    return pd.DataFrame(rows)


def bandwidth_experiment(frames, tests, prep, fs_name, cfg, backend, log):
    train = frames[cfg.reference_site]
    y = train["target"].to_numpy()
    Xtr = prep.transform(train)
    rows = []
    skf = StratifiedKFold(n_splits=cfg.cv_splits, shuffle=True, random_state=cfg.seed)
    for fmap in ("Z", "ZZ"):
        eng = KernelEngine(backend, fmap, cfg.feature_map_reps, cfg.zz_entanglement)
        for sc in cfg.bandwidth_scales:
            K = eng.gram(Xtr * sc)
            off = K[~np.eye(len(K), dtype=bool)]
            aucs = []
            grid = cfg.qsvc_C_grid if cfg.tune_quantum_C else None
            for tr, va in skf.split(Xtr, y):      # C re-tuned inside every training fold
                mf = QuantumKernelSVC(eng, sc, C=cfg.qsvc_C, C_grid=grid, seed=cfg.seed).fit(
                    Xtr[tr], y[tr], K_exact=K[np.ix_(tr, tr)])
                aucs.append(roc_auc_score(y[va], mf.score(Xtr[va], K_exact=K[np.ix_(va, tr)])))
            m = QuantumKernelSVC(eng, sc, C=cfg.qsvc_C, C_grid=grid, seed=cfg.seed).fit(Xtr, y, K_exact=K)
            for site, (X, yt) in tests.items():
                ext_auc = roc_auc_score(yt, m.score(X)) if len(np.unique(yt)) == 2 else np.nan
                rows.append({"feature_set": fs_name, "feature_map": fmap, "angle_scale": sc, "site": site,
                             "kernel_offdiag_mean": float(off.mean()), "kernel_offdiag_sd": float(off.std()),
                             "random_level": 1 / 2 ** Xtr.shape[1], "reference_cv_AUC": float(np.mean(aucs)),
                             "external_AUC": float(ext_auc)})
        log(f"    [{fs_name}] bandwidth sweep done for QSVC-{fmap}")
    return pd.DataFrame(rows)


def summarise_cv(cv_df):
    rows = []
    if cv_df.empty:
        return pd.DataFrame()
    for (fs, site, m), g in cv_df.groupby(["feature_set", "site", "model"], sort=False):
        row = {"feature_set": fs, "site": site, "scope": g.scope.iloc[0], "model": m, "family": g.family.iloc[0],
               "folds": len(g), "fit_s_mean": g.fit_s.mean()}
        for met in METRICS:
            mu, sd, lo, hi = mean_ci(g[met].to_numpy(float))
            lo, hi = (max(lo, -1.0), min(hi, 1.0)) if met == "MCC" else (max(lo, 0.0), min(hi, 1.0))
            row.update({f"{met}_mean": mu, f"{met}_sd": sd, f"{met}_lo": lo, f"{met}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Figures for results (every figure goes through the registry)
# ----------------------------------------------------------------------------------------
def _fs_text(fs, feats):
    return f"{FS_LABEL.get(fs, fs)} ({', '.join(feats)}; {len(feats)} qubits for the kernel models)"


def fig_cv_bars(cv_sum, site, fs, feats, R, cfg):
    mets = ["AUC", "Accuracy", "Sensitivity", "Specificity", "F1", "MCC"]
    d = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.site == site)]
    if d.empty:
        return
    models = list(d.model)
    fig, axes = plt.subplots(2, 3, figsize=(15, 0.42 * len(models) * 2 + 2.5))
    for ax, m in zip(axes.ravel(), mets):
        means, lo, hi = d[f"{m}_mean"].to_numpy(), d[f"{m}_lo"].to_numpy(), d[f"{m}_hi"].to_numpy()
        err = np.nan_to_num(np.vstack([means - lo, hi - means]))
        ax.barh(range(len(models)), means, xerr=err, color=[MODEL_COLOR.get(x, "#999") for x in models], capsize=3)
        ax.set_yticks(range(len(models)), models, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(m)
        low = np.nanmin(lo) if np.isfinite(np.nanmin(lo)) else 0
        ax.set_xlim(min(0, low - 0.05) if m == "MCC" else max(0, low - 0.1), 1.0)
        ax.grid(axis="x", alpha=0.3)
    ref = site == cfg.reference_site
    n = int(d.folds.iloc[0])
    what = "Internal validation" if ref else "Local cross-validation"
    R.save(fig, "cv-metrics", f"{what} (repeated CV): AUC, accuracy, sensitivity, specificity, F1, MCC — "
           f"{site_name(site)}",
           f"{what} at {tex(site_name(site))}: models trained and tested inside this hospital with repeated "
           f"stratified cross-validation ({n} folds in total); bars show the mean and whiskers the 95\\% CI. "
           f"Features: {tex(_fs_text(fs, feats))}.",
           "sec:res-internal" if ref else "sec:res-local", site=site, fs=fs, main=ref and fs == "transportable")


def fig_roc(y_by_model, specs_family, key, title, caption, section, site, fs, R, main=False):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (y, s) in y_by_model.items():
        msk = ~np.isnan(s)
        if msk.sum() == 0 or len(np.unique(y[msk])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y[msk], s[msk])
        ax.plot(fpr, tpr, color=MODEL_COLOR.get(name, "#999"), lw=1.6,
                ls="-" if specs_family.get(name) == "quantum" else "--",
                label=f"{name} ({roc_auc_score(y[msk], s[msk]):.3f})")
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.legend(fontsize=7, loc="lower right")
    R.save(fig, key, title, caption, section, site=site, fs=fs, main=main, width=0.6)


def fig_auc_heatmap(ref_sum, ext_df, fs, R, cfg):
    d_ext = ext_df[ext_df.feature_set == fs]
    cols = ["ref-cv"] + list(dict.fromkeys(d_ext.site))
    col_names = [f"{site_short(cfg.reference_site)}\n(internal CV)"] + \
                [f"{site_short(s)}\n(external)" for s in cols[1:]]
    r = ref_sum[ref_sum.feature_set == fs]
    models = list(r.model) or list(dict.fromkeys(d_ext.model))
    M = np.full((len(models), len(cols)), np.nan)
    L = [["" for _ in cols] for _ in models]
    for i, m in enumerate(models):
        q = r[r.model == m]
        if len(q):
            q = q.iloc[0]
            M[i, 0] = q["AUC_mean"]
            L[i][0] = f"{q['AUC_mean']:.2f}\n[{q['AUC_lo']:.2f}–{q['AUC_hi']:.2f}]"
        for j, s in enumerate(cols[1:], start=1):
            q = d_ext[(d_ext.model == m) & (d_ext.site == s)]
            if len(q):
                q = q.iloc[0]
                M[i, j] = q["AUC"]
                L[i][j] = f"{q['AUC']:.2f}\n[{q.get('AUC_lo', np.nan):.2f}–{q.get('AUC_hi', np.nan):.2f}]"
    fig, ax = plt.subplots(figsize=(1.75 * len(cols) + 3.5, 0.55 * len(models) + 2.0))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), col_names, fontsize=8)
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(cols)):
            ax.text(j, i, L[i][j], ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="ROC AUC")
    R.save(fig, "auc-heatmap", f"ROC AUC with 95% CI: internal vs every external hospital — {FS_LABEL.get(fs, fs)}",
           f"ROC AUC (95\\% CI) of every model at the reference hospital ({tex(site_name(cfg.reference_site))}, "
           f"internal cross-validation) and at every external hospital when trained on the reference data "
           f"({tex(FS_LABEL.get(fs, fs))}).", "sec:res-external", fs=fs, main=True)


def fig_transport(local_sum, ext_df, fs, R, cfg):
    """Local CV AUC (what the hospital could reach itself) vs external AUC (Cleveland model) for every site."""
    d_ext = ext_df[(ext_df.feature_set == fs) & (ext_df.site != POOLED)]
    sites = list(dict.fromkeys(d_ext.site))
    if local_sum.empty or not sites:
        return
    models = list(dict.fromkeys(d_ext.model))
    ncol = 2 if len(sites) == 4 else min(3, len(sites))
    nrow = int(math.ceil(len(sites) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol + 1.8, (0.36 * len(models) + 1.3) * nrow + 0.6),
                             sharey=True, squeeze=False)
    for ax in axes.ravel()[len(sites):]:
        ax.axis("off")
    for ax, s in zip(axes.ravel(), sites):
        for i, m in enumerate(models):
            e = d_ext[(d_ext.site == s) & (d_ext.model == m)]["AUC"]
            l = local_sum[(local_sum.feature_set == fs) & (local_sum.site == s) & (local_sum.model == m)]["AUC_mean"]
            e = e.iloc[0] if len(e) else np.nan
            l = l.iloc[0] if len(l) else np.nan
            ax.plot([e, l], [i, i], color="#BBBBBB", lw=2, zorder=1)
            ax.scatter([l], [i], color=MODEL_COLOR.get(m, "#999"), s=45, zorder=2,
                       label="Local CV" if i == 0 else "")
            ax.scatter([e], [i], color="white", edgecolor=MODEL_COLOR.get(m, "#999"), lw=2, s=45, zorder=2,
                       label=f"Trained on {site_short(cfg.reference_site)}" if i == 0 else "")
        ax.set_title(site_name(s), fontsize=9)
        ax.set_xlabel("ROC AUC")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(0.3, 1.0)
        ax.tick_params(labelleft=True)
        ax.set_yticks(range(len(models)), models, fontsize=8)
    axes[0, 0].invert_yaxis()
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    R.save(fig, "transportability", f"Local model vs model transported from {site_short(cfg.reference_site)}: "
           f"ROC AUC — every external hospital",
           f"Transportability: for every external hospital, ROC AUC of each model trained inside that hospital "
           f"(local cross-validation, filled marker) and of the same model trained on "
           f"{tex(site_name(cfg.reference_site))} (open marker); {tex(FS_LABEL.get(fs, fs))}. The horizontal "
           f"distance is the price of not having local training data.", "sec:res-external", fs=fs, main=True)


def fig_site_gap(ref_sum, local_sum, ext_df, site, fs, R, cfg):
    d = ext_df[(ext_df.feature_set == fs) & (ext_df.site == site)]
    if d.empty:
        return
    models = list(d.model)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(models) + 1.6))
    for i, m in enumerate(models):
        a = ref_sum[(ref_sum.feature_set == fs) & (ref_sum.model == m)]["AUC_mean"]
        a = a.iloc[0] if len(a) else np.nan
        b = d[d.model == m]["AUC"].iloc[0]
        l = local_sum[(local_sum.feature_set == fs) & (local_sum.site == site) & (local_sum.model == m)]["AUC_mean"] \
            if not local_sum.empty else pd.Series(dtype=float)
        l = l.iloc[0] if len(l) else np.nan
        ax.plot([b, a], [i, i], color="#BBBBBB", lw=2, zorder=1)
        ax.scatter([a], [i], color=MODEL_COLOR.get(m, "#999"), s=60, zorder=2,
                   label=f"{site_short(cfg.reference_site)} internal CV" if i == 0 else "")
        ax.scatter([b], [i], color="white", edgecolor=MODEL_COLOR.get(m, "#999"), s=60, lw=2, zorder=2,
                   label=f"External at {site_short(site)}" if i == 0 else "")
        if not np.isnan(l):
            ax.scatter([l], [i], marker="D", color="#1B1F3B", s=28, zorder=3,
                       label=f"Local CV at {site_short(site)}" if i == 0 else "")
        ax.text(1.01, i, "Δ=n/a" if np.isnan(a) else f"Δ={b - a:+.3f}", va="center", fontsize=8,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlabel("ROC AUC")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.grid(axis="x", alpha=0.3)
    R.save(fig, "generalisation-gap", f"Generalisation gap (ROC AUC): {site_short(cfg.reference_site)} internal "
           f"CV → {site_name(site)}",
           f"Generalisation gap at {tex(site_name(site))}: ROC AUC at the reference hospital (internal CV, filled "
           f"circle), when the reference model is applied to {tex(site_short(site))} (open circle; "
           f"$\\Delta$ = external $-$ internal) and when trained locally (diamond); {tex(FS_LABEL.get(fs, fs))}.",
           "sec:res-external", site=site, fs=fs, main=(site == POOLED and fs == "transportable"))


def fig_sens_spec_mcc(ext_df, fs, R):
    d = ext_df[ext_df.feature_set == fs]
    sites = list(dict.fromkeys(d.site))
    models = list(dict.fromkeys(d.model))
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.45 * len(models) + 2.2))
    for ax, met, cmap, vmin in zip(axes, ["Sensitivity", "Specificity", "MCC"], ["Blues", "Oranges", "PuRd"],
                                   [0, 0, -0.2]):
        M = np.array([[d[(d.model == m) & (d.site == s)][met].iloc[0] for s in sites] for m in models], float)
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=1, aspect="auto")
        ax.set_xticks(range(len(sites)), [site_short(s) for s in sites], rotation=25, fontsize=8)
        ax.set_yticks(range(len(models)), models if ax is axes[0] else [""] * len(models), fontsize=8)
        for i in range(len(models)):
            for j in range(len(sites)):
                ax.text(j, i, "–" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(met)
        fig.colorbar(im, ax=ax, fraction=0.046)
    R.save(fig, "sens-spec-mcc", f"Sensitivity, specificity and MCC — every external hospital — {FS_LABEL.get(fs, fs)}",
           f"Sensitivity, specificity and Matthews correlation coefficient at every external hospital "
           f"(models trained on the reference hospital; {tex(FS_LABEL.get(fs, fs))}).", "sec:res-external", fs=fs)


def fig_confusions(ext_df, site, fs, R):
    d = ext_df[(ext_df.feature_set == fs) & (ext_df.site == site)]
    models = list(d.model)
    ncol = 4
    nrow = int(math.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, m in zip(np.ravel(axes), models):
        r = d[d.model == m].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            cmn = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
        ax.axis("on")
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"], fontsize=7)
        ax.set_yticks([0, 1], ["True 0", "True 1"], fontsize=7)
        ax.set_title(m, fontsize=8)
    n, prev = int(d.n.iloc[0]), d.prevalence.iloc[0]
    R.save(fig, "confusion", f"Confusion matrices — {site_name(site)} (n={n}, prevalence {prev:.0%})",
           f"Confusion matrices of all models at {tex(site_name(site))} (n = {n}, prevalence {prev:.0%}); "
           f"counts and row percentages; {tex(FS_LABEL.get(fs, fs))}.", "sec:res-external", site=site, fs=fs)


def fig_forest(tests_df, fs, R, cfg, site=None):
    d = tests_df[tests_df.feature_set == fs] if not tests_df.empty else tests_df
    if site is not None and not d.empty:
        d = d[d.site == site]
    if d.empty:
        return
    labels = [r.quantum_model if site else f"{r.quantum_model} | {site_short(r.site)}" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.errorbar(d.delta_AUC, y, xerr=[d.delta_AUC - d.delta_lo, d.delta_hi - d.delta_AUC], fmt="o",
                color="#1B1F3B", ecolor="#5A6480", capsize=3)
    for yi, r in zip(y, d.itertuples()):
        ax.text(max(d.delta_hi.max(), 0) + 0.01, yi, f"p={r.DeLong_p:.3f}", va="center", fontsize=7)
    ax.axvline(0, color="#FF6B6B", lw=1)
    ax.set_yticks(y, labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(f"ΔAUC (quantum − {cfg.comparator}), 95% bootstrap CI; DeLong p")
    where = site_name(site) if site else "every external hospital"
    R.save(fig, "forest-delta-auc", f"ΔAUC quantum − {cfg.comparator} — {where}",
           f"Difference in ROC AUC between each quantum model and the classical comparator "
           f"({tex(cfg.comparator)}) at {tex(where)}, with 95\\% paired-bootstrap CI and DeLong p-value; "
           f"{tex(FS_LABEL.get(fs, fs))}. Intervals crossing zero indicate no detectable difference.",
           "sec:res-tests", site=site, fs=fs, main=(site is None and fs == "transportable"))


def fig_noise(noise_df, site, fs, R):
    d = noise_df[(noise_df.feature_set == fs) & (noise_df.site == site)] if not noise_df.empty else noise_df
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    styles = ["-", "--", ":", "-."]
    shot_values = list(dict.fromkeys(d.shots))
    for fmap, col in (("Z", "#2EC4B6"), ("ZZ", "#F4A259")):
        for k, sh in enumerate(shot_values):
            q = d[(d.feature_map == fmap) & (d.shots == sh)]
            g = q.groupby("depol_p")["AUC"].mean()
            axes[0].plot(g.index, g.values, "o" + styles[k % 4], color=col, ms=4, label=f"QSVC-{fmap}, shots={sh}")
        q = d[(d.feature_map == fmap) & (d.depol_p == 0.0)]
        q = q.assign(sh=q.shots.map(lambda s: 1e6 if s == "exact" else float(s)))
        g = q.groupby("sh")["AUC"].agg(["mean", "std"]).sort_index()
        axes[1].errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), fmt="o-", color=col, capsize=3,
                         label=f"QSVC-{fmap}")
    axes[0].set_xlabel("Depolarising probability per layer")
    axes[0].set_ylabel(f"ROC AUC at {site_short(site)}")
    axes[0].set_title("Depolarising noise × shot budget (C re-tuned)", fontsize=10)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Shots per kernel entry (10⁶ = exact)")
    axes[1].set_title("Finite-shot noise only (mean ± SD)", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.3)
    R.save(fig, "noise", f"Noise robustness of quantum kernels (ROC AUC) — {site_name(site)}",
           f"Robustness of the quantum-kernel classifiers to hardware noise, evaluated at {tex(site_name(site))}: "
           f"left, global depolarising noise for several shot budgets (C re-tuned on every noisy kernel); right, "
           f"finite-shot noise alone (mean $\\pm$ SD over repeats); {tex(FS_LABEL.get(fs, fs))}.",
           "sec:res-noise", site=site, fs=fs, main=(site == POOLED and fs == "transportable"))


def fig_bandwidth(bw_df, site, fs, R, cfg):
    d = bw_df[(bw_df.feature_set == fs) & (bw_df.site == site)] if not bw_df.empty else bw_df
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for fmap, col in (("Z", "#2EC4B6"), ("ZZ", "#F4A259")):
        q = d[d.feature_map == fmap].sort_values("angle_scale")
        axes[0].errorbar(q.angle_scale, q.kernel_offdiag_mean, yerr=q.kernel_offdiag_sd, fmt="o-", color=col,
                         capsize=3, label=f"{fmap} map")
        axes[1].plot(q.angle_scale, q.reference_cv_AUC, "o-", color=col,
                     label=f"{fmap}: {site_short(cfg.reference_site)} CV")
        axes[1].plot(q.angle_scale, q.external_AUC, "s--", color=col, label=f"{fmap}: {site_short(site)}")
    axes[0].axhline(d.random_level.iloc[0], color="#FF6B6B", lw=1, label="random-state level 1/2ⁿ")
    axes[0].set_xlabel("Angle scale (bandwidth)")
    axes[0].set_ylabel("Mean off-diagonal kernel value (± SD)")
    axes[0].set_title("Kernel concentration (training data)", fontsize=10)
    axes[1].set_xlabel("Angle scale (bandwidth)")
    axes[1].set_ylabel("ROC AUC")
    axes[1].set_title("Performance vs bandwidth", fontsize=10)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
    R.save(fig, "bandwidth", f"Kernel bandwidth and concentration (ROC AUC) — {site_name(site)}",
           f"Quantum-kernel bandwidth: left, concentration of the training kernel (mean off-diagonal value; red line "
           f"$1/2^n$); right, ROC AUC versus angle scale at the reference hospital (cross-validation) and at "
           f"{tex(site_name(site))}; {tex(FS_LABEL.get(fs, fs))}.",
           "sec:res-bandwidth", site=site, fs=fs, main=(site == POOLED and fs == "transportable"))


def fig_times(ext_df, R, cfg):
    d = ext_df.groupby("model")["fit_s"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(d) + 1.5))
    ax.barh(d.index, d.values, color=[MODEL_COLOR.get(m, "#999") for m in d.index])
    ax.set_xscale("log")
    ax.set_xlabel(f"Training time on {site_short(cfg.reference_site)} (s, log scale)")
    R.save(fig, "training-time", f"Training time of every model — {site_name(cfg.reference_site)}",
           f"Training time on the reference data ({tex(site_name(cfg.reference_site))}); quantum models are "
           f"simulated on a classical computer.", "sec:res-cost", width=0.7)


# ----------------------------------------------------------------------------------------
# LaTeX output: figure snippets, tables, result macros, paper skeleton
# ----------------------------------------------------------------------------------------
AUTOGEN = "% Auto-generated by multicenter_qml_heart_v2.py. Do not edit: re-run the script to update.\n"


def _cap(text):
    return re.sub(r"(?<!\\)%", r"\\%", text)          # stray % (e.g. from percentages) must not comment out


def _figure_env(e):
    w = "" if e["width"] >= 0.999 else f"{e['width']:.2f}"
    return (f"% section: {e['section']} ({SECTION_TITLE.get(e['section'], '')}) | site: {e['site'] or 'all'} | "
            f"feature set: {e['feature_set'] or '-'} | {e['placement']}\n"
            "\\begin{figure}[htbp]\n  \\centering\n"
            f"  \\includegraphics[width={w}\\linewidth]{{{e['name']}}}\n"
            f"  \\caption{{{_cap(e['caption'])}}}\n"
            f"  \\label{{{e['label']}}}\n"
            "\\end{figure}\n")


def write_latex_figures(R, latex_dir):
    fdir = os.path.join(latex_dir, "figs")
    os.makedirs(fdir, exist_ok=True)
    main, supp, idx = [AUTOGEN], [AUTOGEN], []
    n_supp = 0
    for e in R.ordered():
        env = _figure_env(e)
        with open(os.path.join(fdir, e["name"] + ".tex"), "w", encoding="utf-8") as f:
            f.write(AUTOGEN + env)
        if e["placement"] == "main":
            main.append(env)
        else:
            supp.append(env)
            n_supp += 1
            if n_supp % 6 == 0:
                supp.append("\\clearpage\n")
        idx.append({"section": e["section"], "placement": e["placement"], "label": e["label"],
                    "file": e["name"], "snippet": f"latex/figs/{e['name']}.tex", "site": e["site"],
                    "feature_set": e["feature_set"], "title": e["title"]})
    with open(os.path.join(latex_dir, "figures_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(main))
    with open(os.path.join(latex_dir, "figures_supplementary.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(supp))
    ix = pd.DataFrame(idx)
    ix.to_csv(os.path.join(latex_dir, "figure_index.csv"), index=False)
    lines = ["# Figure index", "", "Every figure: `figures/<file>.pdf` (LaTeX) and `.png` (preview); snippet "
             "`latex/figs/<file>.tex`; reference it in the text with `\\ref{<label>}`.", ""]
    for sec, title in SECTIONS:
        q = ix[ix.section == sec] if len(ix) else ix
        if q.empty:
            continue
        lines += [f"## {title}  (`{sec}`)", "", "| placement | label | file | site | feature set |", "|---|---|---|---|---|"]
        lines += [f"| {r.placement} | `{r.label}` | `{r.file}` | {r.site or 'all'} | {r.feature_set or '-'} |"
                  for r in q.itertuples()]
        lines.append("")
    with open(os.path.join(latex_dir, "figure_index.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _isnum(v):
    try:
        return v is not None and not pd.isna(v) and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _num(v, d=3):
    return f"{float(v):.{d}f}" if _isnum(v) else "--"


def _p(v):
    if not _isnum(v):
        return "--"
    v = float(v)
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


class _Soft:
    """`with _Soft(what, errors, log):` -- an error inside the block is logged with its traceback and skipped."""

    def __init__(self, what, errors, log):
        self.what, self.errors, self.log = what, errors, log

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None or not issubclass(et, Exception):
            return False
        text = "".join(traceback.format_exception(et, ev, tb))
        self.errors.append((self.what, text))
        self.log(f"  ERROR in {self.what} (skipped; the rest is still written):\n{text}")
        return True


def write_macros(latex_dir, cfg, t1, feats, cv_sum, ext_df, tests_df, noise_df=None, bw_df=None, cands=None,
                 specs=None, env=None, errors=None, log=print):
    M = {}
    errors = [] if errors is None else errors

    def soft(what):
        return _Soft(f"macros ({what})", errors, log)

    with soft("environment"):
        for k, v in (env or {}).items():
            M[f"env/{slug(k)}"] = tex(v)
    with soft("settings"):   # so that the Methods section always matches the run
        M["cfg/cv-splits"], M["cfg/cv-repeats"] = str(cfg.cv_splits), str(cfg.cv_repeats)
        M["cfg/cv-folds"] = str(cfg.cv_splits * cfg.cv_repeats)
        M["cfg/local-cv-repeats"] = str(cfg.local_cv_repeats)
        M["cfg/bootstrap"], M["cfg/seed"] = str(cfg.n_bootstrap), str(cfg.seed)
        M["cfg/missing-threshold"] = f"{100 * cfg.missing_threshold:.0f}"
        M["cfg/k"], M["cfg/reps"] = str(cfg.transportable_k), str(cfg.feature_map_reps)
        M["cfg/qsvc-c"] = f"{cfg.qsvc_C:g}"
        M["cfg/tune-quantum-c"] = "yes" if cfg.tune_quantum_C else "no"
        M["cfg/c-grid"] = ", ".join(f"{c:g}" for c in cfg.qsvc_C_grid)
        M["cfg/bagging-n"], M["cfg/angle-scale"] = str(cfg.bagging_estimators), f"{cfg.angle_scale:g}"
        M["cfg/bagging-rows"] = f"{100 * cfg.bagging_max_samples:.0f}"
        M["cfg/bagging-features"] = f"{100 * cfg.bagging_max_features:.0f}"
        M["cfg/vqc-maxiter"], M["cfg/qnn-maxiter"] = str(cfg.vqc_maxiter), str(cfg.qnn_maxiter)
        M["cfg/shots"] = ", ".join(str(s) for s in cfg.shots_list if s)
        M["cfg/shots-repeats"] = str(cfg.shots_repeats)
        M["cfg/depol"] = ", ".join(f"{p:g}" for p in cfg.depol_list)
        M["cfg/scales"] = ", ".join(f"{s:g}" for s in cfg.bandwidth_scales)
        M["cfg/comparator"] = tex(cfg.comparator)
        M["cfg/quick"] = "yes" if cfg.quick else "no"
    with soft("models and features"):
        if specs is not None:
            M["models/count"] = str(len(specs))
            M["models/quantum-count"] = str(sum(s.family == "quantum" for s in specs))
            M["models/classical-count"] = str(sum(s.family == "classical" for s in specs))
        if cands is not None:
            M["feat/candidates"] = tex(", ".join(cands))
            M["feat/candidates-k"] = str(len(cands))
        for fs, f in feats.items():
            M[f"feat/{fs}/list"], M[f"feat/{fs}/k"] = tex(", ".join(f)), str(len(f))
    with soft("hospitals"):
        M["ref/key"], M["ref/name"] = cfg.reference_site, tex(site_name(cfg.reference_site))
        M["ref/short"] = tex(site_short(cfg.reference_site))
        M["sites/count"] = str(len(t1))
        M["sites/external-count"] = str(len(t1) - 1)
        M["sites/total-n"] = str(int(t1.n.sum()))
        for r in t1.to_dict("records"):
            b = f"site/{r['site']}"
            M[f"{b}/name"], M[f"{b}/short"], M[f"{b}/country"] = (tex(r["hospital"]), tex(site_short(r["site"])),
                                                                   tex(r["country"]))
            M[f"{b}/n"], M[f"{b}/disease"] = str(int(r["n"])), str(int(r["disease"]))
            M[f"{b}/prev"], M[f"{b}/age"] = f"{float(r['prevalence_pct']):.1f}", f"{float(r['age_mean']):.1f}"
            M[f"{b}/male"], M[f"{b}/not-recorded"] = f"{float(r['male_pct']):.1f}", tex(r.get("not_recorded", "-"))
    mets = ["AUC", "PR_AUC", "Accuracy", "Balanced_Acc", "Sensitivity", "Specificity", "F1", "MCC"]
    with soft("cross-validation"):
        for r in cv_sum.to_dict("records"):
            b = f"cv/{r['feature_set']}/{r['site']}/{slug(r['model'])}"
            for m in mets:
                M[f"{b}/{slug(m)}"] = _num(r.get(f"{m}_mean"))
                M[f"{b}/{slug(m)}-ci"] = fmt_ci(r.get(f"{m}_mean"), r.get(f"{m}_lo"), r.get(f"{m}_hi"))
    with soft("external validation"):
        for r in ext_df.to_dict("records"):
            b = f"ext/{r['feature_set']}/{r['site']}/{slug(r['model'])}"
            for m in mets:
                M[f"{b}/{slug(m)}"] = _num(r.get(m))
                M[f"{b}/{slug(m)}-ci"] = fmt_ci(r.get(m), r.get(f"{m}_lo"), r.get(f"{m}_hi"))
    with soft("best models"):
        if not cv_sum.empty:
            for (fs, s), h in cv_sum.groupby(["feature_set", "site"]):
                best = h.sort_values("AUC_mean", ascending=False).iloc[0]
                M[f"bestcv/{fs}/{s}/model"], M[f"bestcv/{fs}/{s}/auc"] = tex(best.model), _num(best.AUC_mean)
                for fam_name, hh in h.groupby("family"):
                    b2 = hh.sort_values("AUC_mean", ascending=False).iloc[0]
                    M[f"bestcv/{fs}/{s}/{fam_name}-model"] = tex(b2.model)
                    M[f"bestcv/{fs}/{s}/{fam_name}-auc"] = _num(b2.AUC_mean)
                    M[f"bestcv/{fs}/{s}/{fam_name}-auc-ci"] = fmt_ci(b2.AUC_mean, b2.get("AUC_lo"), b2.get("AUC_hi"))
        if not ext_df.empty:
            for (fs, s), h in ext_df.groupby(["feature_set", "site"]):
                best = h.sort_values("AUC", ascending=False).iloc[0]
                M[f"best/{fs}/{s}/model"], M[f"best/{fs}/{s}/auc"] = tex(best.model), _num(best.AUC)
                for fam_name, hh in h.groupby("family"):
                    b2 = hh.sort_values("AUC", ascending=False).iloc[0]
                    M[f"best/{fs}/{s}/{fam_name}-auc"] = _num(b2.AUC)
                    M[f"best/{fs}/{s}/{fam_name}-model"] = tex(b2.model)
                    M[f"best/{fs}/{s}/{fam_name}-auc-ci"] = fmt_ci(b2.AUC, b2.get("AUC_lo"), b2.get("AUC_hi"))
    with soft("paired tests"):
        if not tests_df.empty:
            for r in tests_df.to_dict("records"):
                b = f"test/{r['feature_set']}/{r['site']}/{slug(r['quantum_model'])}"
                M[f"{b}/dauc"] = _signed(r.get("delta_AUC"))
                M[f"{b}/dauc-ci"] = (f"{_signed(r.get('delta_AUC'))} [{_signed(r.get('delta_lo'))}, "
                                     f"{_signed(r.get('delta_hi'))}]")
                M[f"{b}/p"] = _p(r.get("DeLong_p"))
            for fs, g in tests_df.groupby("feature_set"):
                pv, dv = pd.to_numeric(g.DeLong_p, errors="coerce"), pd.to_numeric(g.delta_AUC, errors="coerce")
                M[f"test/{fs}/n-comparisons"] = str(len(g))
                M[f"test/{fs}/n-significant"] = str(int((pv < 0.05).sum()))
                M[f"test/{fs}/n-quantum-better"] = str(int(((pv < 0.05) & (dv > 0)).sum()))
                M[f"test/{fs}/n-quantum-worse"] = str(int(((pv < 0.05) & (dv < 0)).sum()))
                M[f"test/{fs}/max-dauc"] = _signed(dv.max())
                M[f"test/{fs}/min-dauc"] = _signed(dv.min())
    with soft("generalisation gaps"):   # external - reference CV, and external - local CV
        for r in ext_df.to_dict("records"):
            fs, s, m = r["feature_set"], r["site"], r["model"]
            ref = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.site == cfg.reference_site) & (cv_sum.model == m)]
            if len(ref):
                M[f"drop/{fs}/{s}/{slug(m)}"] = _signed(r["AUC"] - ref["AUC_mean"].iloc[0])
            loc = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.site == s) & (cv_sum.model == m)]
            if len(loc):
                M[f"gap/{fs}/{s}/{slug(m)}"] = _signed(r["AUC"] - loc["AUC_mean"].iloc[0])
        if not ext_df.empty:
            for fs, g in ext_df.groupby("feature_set"):
                for fam, h in g[g.site != POOLED].groupby("family"):
                    M[f"ext/{fs}/{fam}-auc-range"] = f"{h.AUC.min():.3f}--{h.AUC.max():.3f}"
    with soft("noise"):
        if noise_df is not None and not noise_df.empty:
            nd = noise_df.copy()
            nd["shots"] = nd["shots"].astype(str).str.replace(r"\.0$", "", regex=True)
            for (fs, s, fmap), g in nd.groupby(["feature_set", "site", "feature_map"]):
                b = f"noise/{fs}/{s}/{slug(fmap)}"
                agg = g.groupby(["depol_p", "shots"], sort=False)["AUC"].agg(["mean", "std"])
                for (p, sh), v in agg.iterrows():
                    M[f"{b}/p-{slug(f'{float(p):g}')}/shots-{slug(sh)}"] = _num(v["mean"])
                    M[f"{b}/p-{slug(f'{float(p):g}')}/shots-{slug(sh)}-sd"] = _num(v["std"])
                exact = g[(g.depol_p == 0) & (g.shots == "exact")]["AUC"].mean()
                M[f"{b}/exact"], M[f"{b}/worst"] = _num(exact), _num(agg["mean"].min())
                M[f"{b}/max-loss"] = _num(exact - agg["mean"].min())
    with soft("bandwidth"):    # bandwidth / kernel concentration
        if bw_df is not None and not bw_df.empty:
            for (fs, fmap, sc), g in bw_df.groupby(["feature_set", "feature_map", "angle_scale"]):
                b = f"bw/{fs}/{slug(fmap)}/s-{slug(f'{float(sc):g}')}"
                M[f"{b}/offdiag"] = _num(g.kernel_offdiag_mean.iloc[0])
                M[f"{b}/offdiag-sd"] = _num(g.kernel_offdiag_sd.iloc[0])
                M[f"{b}/ref-cv-auc"] = _num(g.reference_cv_AUC.iloc[0])
                for r in g.to_dict("records"):
                    M[f"bw/{fs}/{r['site']}/{slug(fmap)}/s-{slug(f'{float(sc):g}')}/auc"] = _num(r["external_AUC"])
            for (fs, fmap), g in bw_df.groupby(["feature_set", "feature_map"]):
                best = g.sort_values("reference_cv_AUC", ascending=False).iloc[0]
                M[f"bw/{fs}/{slug(fmap)}/best-scale"] = f"{float(best.angle_scale):g}"
                M[f"bw/{fs}/{slug(fmap)}/random-level"] = _num(g.random_level.iloc[0], 4)
    # typographic minus for negative numbers (-0.043 -> $-$0.043); ranges such as 0.7--0.9 are untouched
    M = {k: (v if k.startswith(("env/", "site/", "feat/", "cfg/", "ref/")) else
             re.sub(r"(?<![\w$\-])-(?=\d)", "$-$", v)) for k, v in M.items()}
    lines = [AUTOGEN, "% Use in the text as \\res{<key>}; keys are listed in results_index.csv.",
             "% Example: AUC at Hungary = \\res{ext/transportable/hungarian/lr/auc-ci}",
             "\\providecommand{\\res}[1]{\\ifcsname res:#1\\endcsname\\csname res:#1\\endcsname"
             "\\else\\textbf{??}\\fi}"]
    for k, v in M.items():
        lines.append(f"\\expandafter\\def\\csname res:{k}\\endcsname{{{v}}}")
    with open(os.path.join(latex_dir, "results_macros.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame({"key": list(M), "value": list(M.values()),
                  "latex": [f"\\res{{{k}}}" for k in M]}).to_csv(os.path.join(latex_dir, "results_index.csv"),
                                                                  index=False)
    return M


def _table(label, caption, colspec, header, rows, resize=True, size="\\small"):
    body = "\n".join("    " + " & ".join(r) + " \\\\" for r in rows)
    tab = (f"  \\begin{{tabular}}{{{colspec}}}\n    \\toprule\n    {' & '.join(header)} \\\\\n    \\midrule\n"
           f"{body}\n    \\bottomrule\n  \\end{{tabular}}")
    if resize:
        tab = f"  \\resizebox{{\\linewidth}}{{!}}{{%\n{tab}}}"
    return (AUTOGEN + "\\begin{table}[htbp]\n  \\centering\n  " + size + "\n"
            f"  \\caption{{{_cap(caption)}}}\n  \\label{{{label}}}\n{tab}\n\\end{{table}}\n")


def _signed(v, d=3):
    return "--" if v is None or pd.isna(v) else f"{float(v):+.{d}f}"


def _first(df, col):
    """First value of a column of a (possibly empty) selection; NaN when nothing matches."""
    return df[col].iloc[0] if (len(df) and col in df.columns) else np.nan


def write_latex_tables(latex_dir, cfg, t1, harmon, feats, cv_sum, ext_df, tests_df, errors=None, log=print):
    """Writes every table to latex/tables/<name>.tex.  Each table is built and written on its own, so an
    unexpected value in one table cannot stop the others; failures are logged with the full traceback."""
    tdir = os.path.join(latex_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    written = []
    errors = [] if errors is None else errors

    def emit(name, build):
        try:
            txt = build()
            if txt is None:            # nothing to show (e.g. a step that was skipped)
                return
            with open(os.path.join(tdir, name + ".tex"), "w", encoding="utf-8") as f:
                f.write(txt)
            written.append(name)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            errors.append((f"table {name}", tb))
            log(f"  ERROR: table '{name}' could not be written:\n{tb}")

    ref = cfg.reference_site

    def t_sites():
        rows = []
        for r in t1.to_dict("records"):
            star = "$^{\\ast}$" if r["site"] == ref else ""
            rows.append([tex(r["hospital"]) + star, tex(r["country"]), str(int(r["n"])),
                         f"{int(r['disease'])} ({float(r['prevalence_pct']):.1f})",
                         f"{float(r['age_mean']):.1f} $\\pm$ {float(r['age_sd']):.1f}",
                         f"{float(r['male_pct']):.1f}", tex(r.get("not_recorded", "-"))])
        return _table("tab:sites", "Hospitals included in the study. $^{\\ast}$Reference (training) hospital. "
                      "Disease: number (\\%) of patients with heart disease.",
                      "llrrrrl", ["Hospital", "Country", "$n$", "Disease (\\%)", "Age (mean $\\pm$ SD)",
                                  "Male (\\%)", "Not recorded"], rows)

    sites = [s for s in harmon.columns if s in SITES]

    def t_harmon():
        rows = [[tex(f)] + [tex("" if pd.isna(harmon.loc[f, s]) else harmon.loc[f, s]) for s in sites]
                for f in harmon.index]
        return _table("tab:harmonisation", "Harmonisation of every hospital to the Cleveland feature coding.",
                      "l" + "p{3.0cm}" * len(sites), ["Feature"] + [tex(site_short(s)) for s in sites], rows,
                      size="\\scriptsize")

    def t_sources():
        src = [[tex(site_name(k)), tex(SITES[k].citation or ""), "\\url{" + (SITES[k].page or "") + "}"]
               for k in sites]
        return _table("tab:data-sources", "Data sources and licences (all openly available).",
                      "p{4.2cm}p{6.5cm}p{4.5cm}", ["Hospital", "Data citation", "Download page"], src,
                      size="\\scriptsize")

    emit("sites", t_sites)
    emit("harmonisation", t_harmon)
    emit("data-sources", t_sources)

    for fs in feats:
        fsl = tex(FS_LABEL.get(fs, fs))
        e = ext_df[ext_df.feature_set == fs] if not ext_df.empty else ext_df
        esites = list(dict.fromkeys(e.site)) if len(e) else []
        models = list(dict.fromkeys(e.model)) if len(e) else []

        def t_internal(fs=fs, fsl=fsl):
            c = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.site == ref)] if not cv_sum.empty else cv_sum
            mets = ["AUC", "Accuracy", "Sensitivity", "Specificity", "F1", "MCC"]
            rows = [[tex(r["model"])] + [fmt_ci(r.get(f"{m}_mean"), r.get(f"{m}_lo"), r.get(f"{m}_hi"))
                                         for m in mets] for r in c.to_dict("records")]
            if not rows:
                return None
            return _table(f"tab:internal:{fs}", f"Internal validation at {tex(site_name(ref))} "
                          f"(repeated stratified cross-validation; mean [95\\% CI]); {fsl}.",
                          "lcccccc", ["Model", "AUC", "Accuracy", "Sensitivity", "Specificity", "F1", "MCC"], rows)

        def t_external(fs=fs, fsl=fsl, e=e, esites=esites, models=models):
            if not models:
                return None
            rows = []
            for m in models:
                row = [tex(m)]
                for s in esites:
                    q = e[(e.model == m) & (e.site == s)]
                    row.append(fmt_ci(_first(q, "AUC"), _first(q, "AUC_lo"), _first(q, "AUC_hi")))
                rows.append(row)
            return _table(f"tab:external-auc:{fs}", f"External validation: ROC AUC [95\\% bootstrap CI] of models "
                          f"trained on {tex(site_name(ref))} and tested at every other hospital; {fsl}.",
                          "l" + "c" * len(esites), ["Model"] + [tex(site_short(s)) for s in esites], rows)

        def t_local(fs=fs, fsl=fsl, e=e, esites=esites, models=models):
            loc = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.scope == "local")] if not cv_sum.empty else cv_sum
            if loc.empty or not models:
                return None
            lsites = [s for s in esites if s != POOLED and s in set(loc.site)]
            rows = []
            for m in models:
                row = [tex(m)]
                for s in lsites:
                    a = _first(loc[(loc.site == s) & (loc.model == m)], "AUC_mean")
                    b = _first(e[(e.site == s) & (e.model == m)], "AUC")
                    row.append(f"{_num(a, 2)} / {_num(b, 2)}")
                rows.append(row)
            return _table(f"tab:local-vs-external:{fs}", f"ROC AUC when the model is trained inside each hospital "
                          f"(local cross-validation) / when it is trained on {tex(site_name(ref))}; {fsl}.",
                          "l" + "c" * len(lsites), ["Model"] + [tex(site_short(s)) for s in lsites], rows)

        def t_tests(fs=fs, fsl=fsl):
            if tests_df.empty:
                return None
            t = tests_df[tests_df.feature_set == fs]
            rows = [[tex(site_short(r["site"])), tex(r["quantum_model"]), _num(r.get("AUC_quantum")),
                     _num(r.get("AUC_comparator")),
                     f"{_signed(r.get('delta_AUC'))} [{_signed(r.get('delta_lo'))}, {_signed(r.get('delta_hi'))}]",
                     _p(r.get("DeLong_p"))] for r in t.to_dict("records")]
            if not rows:
                return None
            return _table(f"tab:tests:{fs}", f"Quantum models versus {tex(cfg.comparator)} at every external "
                          f"hospital: $\\Delta$AUC with 95\\% paired-bootstrap CI and DeLong p-value; {fsl}.",
                          "llcccc", ["Hospital", "Quantum model", "AUC (quantum)", "AUC (comparator)",
                                     "$\\Delta$AUC [95\\% CI]", "DeLong $p$"], rows)

        emit(f"internal-{fs}", t_internal)
        emit(f"external-auc-{fs}", t_external)
        emit(f"local-vs-external-{fs}", t_local)
        emit(f"tests-{fs}", t_tests)
    return written


def write_skeleton(latex_dir, R, table_names, cfg):
    """A compilable paper skeleton that puts every main figure and table where it belongs (text comes later)."""
    by_sec = {}
    for e in R.ordered():
        if e["placement"] == "main":
            by_sec.setdefault(e["section"], []).append(e["name"])
    tab_sec = {"sites": "sec:data", "data-sources": "sec:data", "harmonisation": "sec:data"}
    for t in table_names:
        if t.startswith("internal-"):
            tab_sec[t] = "sec:res-internal"
        elif t.startswith("external-auc-") or t.startswith("local-vs-external-"):
            tab_sec[t] = "sec:res-external"
        elif t.startswith("tests-"):
            tab_sec[t] = "sec:res-tests"
    L = [AUTOGEN.replace("Do not edit", "Copy this file before editing"),
         "\\documentclass[11pt]{article}",
         "\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n\\usepackage{lmodern}",
         "\\usepackage[margin=2.2cm]{geometry}\n\\usepackage{graphicx}\n\\usepackage{booktabs}\n"
         "\\usepackage{amsmath}\n\\usepackage{placeins}\n\\usepackage{url}\n\\usepackage[hidelinks]{hyperref}",
         "% Folder that contains figures/ and latex/.  '..' when compiling inside latex/;",
         "% 'results_multicenter' when main.tex sits next to the results folder.",
         "\\newcommand{\\resultsdir}{..}",
         "\\graphicspath{{\\resultsdir/figures/}}",
         "\\input{\\resultsdir/latex/results_macros}",
         "\\title{[Title: to be finalised]}\n\\author{[Authors]}\n\\date{}",
         "\\begin{document}\n\\maketitle",
         "\\begin{abstract}\n% TODO (part 3)\n\\end{abstract}",
         "\\section{Introduction}\\label{sec:intro}\n% TODO (part 3)\n",
         "\\section{Data}\\label{sec:data}",
         f"% Example of a live number: \\res{{sites/count}} hospitals, \\res{{sites/total-n}} patients.",
         "% TODO (part 3)"]

    def put(sec):
        for t in [t for t in table_names if tab_sec.get(t) == sec]:
            L.append(f"\\input{{\\resultsdir/latex/tables/{t}}}")
        for n in by_sec.get(sec, []):
            L.append(f"\\input{{\\resultsdir/latex/figs/{n}}}")
        L.append("\\FloatBarrier\n")

    put("sec:data")
    L += ["\\section{Methods}\\label{sec:methods}\n% TODO (part 3)\n", "\\section{Results}\\label{sec:results}"]
    for sec, title in SECTIONS[1:]:
        if sec == "sec:res-local" or (sec not in by_sec and sec not in tab_sec.values()):
            continue
        L.append(f"\\subsection{{{tex(title.replace('Results: ', '').capitalize())}}}\\label{{{sec}}}\n% TODO (part 3)")
        put(sec)
    L += ["\\section{Discussion}\\label{sec:discussion}\n% TODO (part 3)\n",
          "\\section{Conclusion}\\label{sec:conclusion}\n% TODO (part 3)\n",
          "\\clearpage\n\\appendix\n\\section{Supplementary figures}\\label{sec:supp}",
          "\\input{\\resultsdir/latex/figures_supplementary}",
          "\\end{document}"]
    with open(os.path.join(latex_dir, "paper_skeleton.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    readme = f"""# LaTeX files generated by multicenter_qml_heart_v2.py

Put the results folder next to your main.tex and add to the preamble:

    \\usepackage{{graphicx,booktabs,placeins,url}}
    \\graphicspath{{{{{cfg.out_dir}/figures/}}}}
    \\input{{{cfg.out_dir}/latex/results_macros}}

Then, where a figure or table belongs:

    \\input{{{cfg.out_dir}/latex/figs/<figure name>}}     (see figure_index.md)
    \\input{{{cfg.out_dir}/latex/tables/<table name>}}
    ... as shown in Figure~\\ref{{fig:...}} and Table~\\ref{{tab:...}}
    ... an AUC of \\res{{ext/transportable/hungarian/lr/auc-ci}} (keys: results_index.csv)

* figures_main.tex / figures_supplementary.tex contain every figure, grouped by paper section.
* paper_skeleton.tex compiles as is (pdflatex paper_skeleton.tex inside this folder) and shows where
  every main figure and table goes; copy it to start the manuscript.
* Re-running the script with new data or settings rewrites every figure, number and table: the paper
  updates itself on the next compilation.
* Figure titles inside the images are on by default; run with --no-fig-titles for the journal version
  (the LaTeX captions carry the same information).
* If latex/tables or results_macros.tex is missing or out of date, rebuild them from the CSV files in
  tables/ in a few seconds, without repeating the experiments:
      python multicenter_qml_heart_v2.py --latex-only
  Any problem is listed in latex/latex_errors.txt.
"""
    with open(os.path.join(latex_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)


# ----------------------------------------------------------------------------------------
# Markdown / HTML report (quick look; the paper uses the LaTeX files)
# ----------------------------------------------------------------------------------------
def df_to_md(df, floatfmt=3):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.astype(str).to_numpy())
    return "\n".join([head, sep, body])


def write_report(out, cfg, env, t1, feats, R, cv_sum, ext_df, tests_df, overlap):
    L = ["# Multi-centre external validation of quantum and classical heart-disease classifiers\n",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} · script v{VERSION} · backend **{env['backend']}** · "
         f"reference hospital **{site_name(cfg.reference_site)}**"
         + (" · **QUICK MODE (smoke test, not for reporting)**" if cfg.quick else "") + "\n",
         "## Hospitals\n", df_to_md(t1.drop(columns=["hospital"]), 1), "\n", df_to_md(overlap), "\n",
         "Feature sets (fitted on the reference hospital):\n"]
    L += [f"- **{fs}**: {', '.join(f)}" for fs, f in feats.items()]
    for fs in feats:
        L.append(f"\n## Summary tables — `{fs}`\n")
        c = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.site == cfg.reference_site)]
        if not c.empty:
            L.append(f"Internal CV at {site_short(cfg.reference_site)} (mean [95% CI]):\n")
            L.append(df_to_md(pd.DataFrame({"Model": c.model, **{m: [fmt_ci(r[f"{m}_mean"], r[f"{m}_lo"], r[f"{m}_hi"])
                                                                     for _, r in c.iterrows()]
                                                                 for m in ["AUC", "Balanced_Acc", "Sensitivity",
                                                                           "Specificity", "MCC"]}})))
        e = ext_df[ext_df.feature_set == fs]
        piv = e.pivot_table(index="model", columns="site", values="AUC", sort=False)
        piv.columns = [site_short(s) for s in piv.columns]
        L.append("\nExternal ROC AUC (trained on the reference hospital):\n")
        L.append(df_to_md(piv.reset_index()))
        loc = cv_sum[(cv_sum.feature_set == fs) & (cv_sum.scope == "local")]
        if not loc.empty:
            pl = loc.pivot_table(index="model", columns="site", values="AUC_mean", sort=False)
            pl.columns = [site_short(s) for s in pl.columns]
            L.append("\nLocal CV ROC AUC (trained inside each hospital):\n")
            L.append(df_to_md(pl.reset_index()))
        t = tests_df[tests_df.feature_set == fs] if not tests_df.empty else tests_df
        if not t.empty:
            L.append(f"\nQuantum vs {cfg.comparator}: {int((t.DeLong_p < 0.05).sum())} of {len(t)} comparisons "
                     f"with DeLong p < 0.05 ({int(((t.DeLong_p < 0.05) & (t.delta_AUC > 0)).sum())} in favour of "
                     f"the quantum model).\n")
    for sec, title in SECTIONS:
        ents = [e for e in R.ordered() if e["section"] == sec]
        if not ents:
            continue
        L.append(f"\n## {title}\n")
        for e in ents:
            L.append(f"**{e['title']}**  ·  `{e['label']}`  ·  {e['placement']}\n")
            L.append(f"![]({os.path.basename(out['fig'])}/{R.png(e['name'])})\n")
    md = "\n".join(L)
    with open(os.path.join(out["root"], "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    html = ["<html><head><meta charset='utf-8'><title>Multi-centre QML report</title>",
            "<style>body{font-family:Arial,sans-serif;max-width:1150px;margin:auto;padding:20px;color:#1B1F3B}"
            "table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border:1px solid #ccd;padding:3px 6px}"
            "th{background:#EEF2F8}img{max-width:1000px;width:100%;margin:6px 0 22px;display:block}"
            "code{background:#EEF2F8}</style></head><body>"]
    in_table = False
    for line in md.split("\n"):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            if not in_table:
                html.append("<table>")
                in_table = True
                html.append("<tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr>")
            else:
                html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            html.append("</table>")
            in_table = False
        if line.startswith("!["):
            html.append(f"<img src='{line[line.find('(') + 1: line.rfind(')')]}'>")
        elif line.startswith("## "):
            html.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("# "):
            html.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("- "):
            html.append(f"<li>{line[2:].replace('**', '')}</li>")
        elif line.strip():
            txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
            txt = re.sub(r"`(.+?)`", r"<code>\1</code>", txt)
            html.append(f"<p>{txt}</p>")
    if in_table:
        html.append("</table>")
    html.append("</body></html>")
    with open(os.path.join(out["root"], "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html))


def build_latex(out, cfg, R, t1, harmon, feats, cv_sum, ext_df, tests_df, noise_df, bw_df, cands, specs, env,
                log, figures=True, skeleton=True):
    """Step [4]: every LaTeX file is written independently, so one bad value cannot leave latex/tables empty.
    Problems are logged with the full traceback and collected in latex/latex_errors.txt."""
    latex = out["latex"]
    os.makedirs(latex, exist_ok=True)
    errors, tnames = [], []
    if figures:
        with _Soft("figure snippets", errors, log):
            write_latex_figures(R, latex)
    with _Soft("result macros", errors, log):
        write_macros(latex, cfg, t1, feats, cv_sum, ext_df, tests_df, noise_df, bw_df, cands, specs, env,
                     errors=errors, log=log)
    with _Soft("tables", errors, log):
        tnames = write_latex_tables(latex, cfg, t1, harmon, feats, cv_sum, ext_df, tests_df, errors=errors, log=log)
    if skeleton:
        with _Soft("paper skeleton", errors, log):
            write_skeleton(latex, R, tnames, cfg)
    err_path = os.path.join(latex, "latex_errors.txt")
    if errors:
        vers = {m: getattr(sys.modules.get(m), "__version__", "?") for m in ("numpy", "pandas", "sklearn")}
        with open(err_path, "w", encoding="utf-8") as f:
            f.write(f"multicenter_qml_heart_v2.py v{VERSION} | python {platform.python_version()} | {vers}\n\n")
            for what, tb in errors:
                f.write(f"=== {what} ===\n{tb}\n")
        log(f"  WARNING: {len(errors)} LaTeX part(s) could not be written; details in {err_path}")
    elif os.path.exists(err_path):
        os.remove(err_path)
    n_snip = len([f for f in os.listdir(os.path.join(latex, "figs")) if f.endswith(".tex")]) \
        if os.path.isdir(os.path.join(latex, "figs")) else 0
    log(f"  latex/tables: {len(tnames)} tables ({', '.join(tnames) or 'none'})")
    log(f"  latex/figs: {n_snip} figure snippets | latex/results_macros.tex: "
        f"{'written' if os.path.exists(os.path.join(latex, 'results_macros.tex')) else 'MISSING'}")
    return tnames, errors


def _meta_from_log(path):
    """Run information from log.txt (for result folders written before v2.3, which have no run_meta.json)."""
    meta = {"environment": {}, "features": {}, "candidates": None, "quick": False, "reference": None}
    if not os.path.isfile(path):
        return meta
    fs = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = re.search(r"Multi-centre QML evaluation v([\d.]+) \| backend: (\w+)", line)
            if m:      # a log may hold several runs: keep the last one
                meta.update({"environment": {}, "features": {}, "candidates": None,
                             "quick": "QUICK MODE" in line, "version": m.group(1)})
                continue
            if line.startswith("Environment: "):
                try:
                    meta["environment"] = json.loads(line[len("Environment: "):])
                except ValueError:
                    pass
            m = re.search(r"Kernel self-check .*max \|diff\| = ([0-9.eE+-]+)", line)
            if m:
                try:
                    meta["environment"]["kernel_selfcheck"] = f"{float(m.group(1)):.1e}"
                except ValueError:
                    pass
            m = re.search(r"\| reference: (\S+)", line)
            if m and line.startswith("Sites requested"):
                meta["reference"] = m.group(1)
            m = re.search(r"transportable candidates \(.*?\): (\[.*\])", line)
            if m:
                meta["candidates"] = ast.literal_eval(m.group(1))
            m = re.match(r"\[3\] Feature set: (\S+)", line.strip())
            if m:
                fs = m.group(1)
            m = re.search(r"features \(\d+ = qubits for the kernel models\): (\[.*\])", line)
            if m and fs:
                meta["features"][fs] = ast.literal_eval(m.group(1))
    return meta


def rebuild_latex(cfg, out, a):
    """--latex-only: rebuild latex/ from the CSV files of a finished run; nothing is recomputed or deleted."""
    tab, latex = out["tab"], out["latex"]
    if not os.path.isfile(os.path.join(tab, "T6_external_metrics.csv")):
        raise SystemExit(f"--latex-only: no finished run found in '{tab}' (T6_external_metrics.csv is missing). "
                         f"Run the experiments first, or point --out to the results folder.")
    os.makedirs(latex, exist_ok=True)
    log = Logger(os.path.join(latex, "latex_rebuild_log.txt"))
    log(f"Rebuilding the LaTeX files from {tab} (script v{VERSION}); the experiments are not repeated.")

    meta, meta_path = None, os.path.join(latex, "run_meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        log(f"  run information: {meta_path}")
        for k, v in (meta.get("config") or {}).items():
            if hasattr(cfg, k) and k not in ("data_dir", "out_dir", "fig_titles", "fig_formats"):
                cur = getattr(cfg, k)
                setattr(cfg, k, tuple(v) if isinstance(cur, tuple) and isinstance(v, list) else v)
    else:
        meta = _meta_from_log(os.path.join(out["root"], "log.txt"))
        log("  run information: log.txt (results written before v2.3). Settings not recorded there are taken "
            "from the command line, so pass the same options as the original run (e.g. --published-settings).")
        if meta.get("quick") and not cfg.quick:
            cfg.apply_quick()

    def rd(name, **kw):
        path = os.path.join(tab, name + ".csv")
        if not os.path.isfile(path):
            return pd.DataFrame()
        try:
            return pd.read_csv(path, **kw)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    t1 = rd("T1_site_summary")
    harmon = rd("T0a_harmonisation", index_col=0, keep_default_na=False)
    cv_sum, ext_df = rd("T5_cv_summary"), rd("T6_external_metrics")
    tests_df, noise_df, bw_df = rd("T7_quantum_vs_comparator_external"), rd("T9_noise"), rd("T10_bandwidth")
    if "role" in t1.columns and (t1.role == "reference").any():
        cfg.reference_site = str(t1.loc[t1.role == "reference", "site"].iloc[0])
    elif meta.get("reference"):
        cfg.reference_site = meta["reference"]
    feats = meta.get("features") or {}
    for fs in dict.fromkeys(ext_df.feature_set):
        if fs not in feats:
            feats[fs] = PUBLISHED5 if fs == "published" else []
            if fs != "published":
                log(f"  WARNING: the features of the '{fs}' set were not found; \\res{{feat/{fs}/...}} will show ??")
    feats = {fs: feats[fs] for fs in dict.fromkeys(ext_df.feature_set)}
    cands = meta.get("candidates")
    fam = ext_df.drop_duplicates("model")[["model", "family"]]
    specs = [ModelSpec(r.model, r.family, None) for r in fam.itertuples()]
    env = dict(meta.get("environment") or {})
    log(f"  reference: {cfg.reference_site} | feature sets: {list(feats)} | models: {[s.name for s in specs]}")

    R = FigureRegistry(out["fig"], cfg)
    R.entries = list(meta.get("figures") or [])
    has_skeleton = os.path.isfile(os.path.join(latex, "paper_skeleton.tex"))
    if not R.entries:
        log("  figure snippets (latex/figs) are kept as they are: their captions are stored from v2.3 on.")
    build_latex(out, cfg, R, t1, harmon, feats, cv_sum, ext_df, tests_df, noise_df, bw_df, cands, specs, env, log,
                figures=bool(R.entries), skeleton=bool(R.entries) or not has_skeleton)
    log("Done. Compile the paper again (latexmk -pdf main).")


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out", default=Config.out_dir)
    p.add_argument("--sites", default=",".join(DEFAULT_SITES),
                   help="comma-separated site keys; '+tehran' adds to the default list")
    p.add_argument("--reference", default=Config.reference_site, help="training / reference hospital")
    p.add_argument("--quick", action="store_true", help="fast smoke test (not for reporting)")
    p.add_argument("--backend", choices=["auto", "qiskit", "numpy"], default="auto")
    p.add_argument("--cv-splits", type=int)
    p.add_argument("--cv-repeats", type=int)
    p.add_argument("--local-cv-repeats", type=int)
    p.add_argument("--bootstrap", type=int)
    p.add_argument("--bagging-estimators", type=int)
    p.add_argument("--bagging-max-samples", type=float,
                   help="fraction of training patients per bagging member (default 1.0 = original study)")
    p.add_argument("--bagging-max-features", type=float,
                   help="fraction of features per bagging member (default 1.0 = original study)")
    p.add_argument("--angle-scale", type=float)
    p.add_argument("--missing-threshold", type=float)
    p.add_argument("--feature-sets", default="published,transportable")
    p.add_argument("--published-settings", action="store_true",
                   help="fix C = 1000 for the quantum kernels as in Abdulsalam et al. (sensitivity check)")
    p.add_argument("--skip-variational", action="store_true")
    p.add_argument("--local-cv-variational", action="store_true", help="also run VQC/QNN inside every hospital")
    p.add_argument("--skip-local-cv", action="store_true")
    p.add_argument("--skip-noise", action="store_true")
    p.add_argument("--skip-bandwidth", action="store_true")
    p.add_argument("--fig-formats", default="pdf,png")
    p.add_argument("--no-fig-titles", action="store_true", help="no title inside the images (captions only)")
    p.add_argument("--seed", type=int)
    p.add_argument("--latex-only", action="store_true",
                   help="only rebuild latex/ (tables, numbers, figure snippets) from the CSV files of a finished run")
    return p.parse_args()


def main():
    a = parse_args()
    sites = [s.strip() for s in a.sites.split(",") if s.strip()]
    if all(s.startswith("+") for s in sites):
        sites = list(DEFAULT_SITES) + [s[1:] for s in sites]
    sites = [s.lstrip("+") for s in sites]
    if a.reference not in sites:
        sites = [a.reference] + sites
    sites = [a.reference] + [s for s in dict.fromkeys(sites) if s != a.reference]
    cfg = Config(data_dir=a.data_dir, out_dir=a.out, backend=a.backend, sites=tuple(sites), reference_site=a.reference)
    if a.quick:
        cfg.apply_quick()
    for k_arg, k_cfg in [("cv_splits", "cv_splits"), ("cv_repeats", "cv_repeats"),
                         ("local_cv_repeats", "local_cv_repeats"), ("bootstrap", "n_bootstrap"),
                         ("bagging_estimators", "bagging_estimators"), ("angle_scale", "angle_scale"),
                         ("bagging_max_samples", "bagging_max_samples"),
                         ("bagging_max_features", "bagging_max_features"),
                         ("missing_threshold", "missing_threshold"), ("seed", "seed")]:
        if getattr(a, k_arg) is not None:
            setattr(cfg, k_cfg, getattr(a, k_arg))
    cfg.feature_sets = tuple(x.strip() for x in a.feature_sets.split(",") if x.strip())
    cfg.run_variational = not a.skip_variational
    cfg.tune_quantum_C = not a.published_settings
    cfg.local_cv_variational = a.local_cv_variational
    cfg.run_local_cv = not a.skip_local_cv
    cfg.run_noise = not a.skip_noise
    cfg.run_bandwidth = not a.skip_bandwidth
    cfg.fig_formats = tuple(x.strip() for x in a.fig_formats.split(",") if x.strip())
    cfg.fig_titles = not a.no_fig_titles
    np.random.seed(cfg.seed)

    out = {"root": cfg.out_dir, "fig": os.path.join(cfg.out_dir, "figures"), "tab": os.path.join(cfg.out_dir, "tables"),
           "latex": os.path.join(cfg.out_dir, "latex")}
    if a.latex_only:
        return rebuild_latex(cfg, out, a)
    for d in out.values():
        os.makedirs(d, exist_ok=True)
    for d in (out["fig"], os.path.join(out["latex"], "figs"), os.path.join(out["latex"], "tables")):
        if os.path.isdir(d):                  # stale files from an earlier run would be picked up by LaTeX
            for f in os.listdir(d):
                if f.rsplit(".", 1)[-1] in ("pdf", "png", "svg", "tex"):
                    os.remove(os.path.join(d, f))
    log = Logger(os.path.join(cfg.out_dir, "log.txt"))
    R = FigureRegistry(out["fig"], cfg)
    t_start = time.time()

    has_qiskit = qiskit_available()
    backend = cfg.backend if cfg.backend != "auto" else ("qiskit" if has_qiskit else "numpy")
    if backend == "qiskit" and not has_qiskit:
        raise SystemExit("--backend qiskit requested but qiskit / qiskit-machine-learning are not installed.")
    env = {"python": platform.python_version(), "backend": backend, "script_version": VERSION}
    for mod in ("qiskit", "qiskit_machine_learning", "qiskit_algorithms", "sklearn", "numpy", "pandas"):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    log("=" * 78)
    log(f"Multi-centre QML evaluation v{VERSION} | backend: {backend}" + (" | QUICK MODE" if cfg.quick else ""))
    log("Environment:", json.dumps(env))
    log("Sites requested:", ", ".join(cfg.sites), "| reference:", cfg.reference_site)
    if backend == "numpy" and cfg.run_variational:
        log("NOTE: VQC and QNN need Qiskit; they are skipped with the NumPy backend.")
    if backend == "qiskit":
        env["kernel_selfcheck"] = kernel_selfcheck(log)

    log("\n[1] Loading and harmonising data")
    frames, harmon, sources, overlap = load_all(cfg, log, out)
    log("\n[2] Data analysis")
    t1, miss, uauc = analyse_data(frames, cfg, out, R, log)
    cands = transportable_candidates(miss, cfg)
    log(f"  transportable candidates (missing <= {cfg.missing_threshold:.0%} at every site): {cands}")
    if len(cands) < 2 and "transportable" in cfg.feature_sets:
        log("  WARNING: fewer than 2 transportable features; raise --missing-threshold or drop a site.")

    specs = build_specs(cfg, backend)
    local_specs = [s for s in specs if cfg.local_cv_variational or s.quantum_kind != "variational"]
    family = {s.name: s.family for s in specs}
    log(f"  models: {[s.name for s in specs]}")

    all_cv, all_ext, all_tests, all_int, all_noise, all_bw, all_preds = [], [], [], [], [], [], []
    feats_used = {}
    ref = cfg.reference_site
    train = frames[ref]
    for fs in cfg.feature_sets:
        log(f"\n[3] Feature set: {fs}")
        prep_full = make_preprocessor(fs, cands, cfg).fit(train)
        feats_used[fs] = prep_full.features
        log(f"  features ({len(prep_full.features)} = qubits for the kernel models): {prep_full.features}")

        log("  cross-validation at the reference hospital ...")
        cv_ref, oof_ref = cross_validate(train, ref, "reference", fs, cands, specs, cfg, log, cfg.cv_repeats)
        cv_parts, oofs = [cv_ref], {ref: oof_ref}
        if cfg.run_local_cv:
            log("  cross-validation inside every other hospital (local models) ...")
            for s in frames:
                if s != ref:
                    cv_s, oof_s = cross_validate(frames[s], s, "local", fs, cands, local_specs, cfg, log,
                                                 cfg.local_cv_repeats)
                    cv_parts.append(cv_s)
                    oofs[s] = oof_s
        cv_df = pd.concat([c for c in cv_parts if not c.empty], ignore_index=True)
        all_cv.append(cv_df)
        all_int.append(internal_tests(cv_df, cfg, fs))
        cv_sum_fs = summarise_cv(cv_df)
        ref_sum = cv_sum_fs[cv_sum_fs.site == ref]
        local_sum = cv_sum_fs[cv_sum_fs.scope == "local"] if not cv_sum_fs.empty else cv_sum_fs

        log("  external validation ...")
        ext_df, ext_scores, preds_df, prep, tests, _ = external_validation(frames, fs, cands, specs, cfg, log)
        all_ext.append(ext_df)
        all_preds.append(preds_df)
        tests_fs = pairwise_tests(ext_scores, specs, fs, cfg)
        all_tests.append(tests_fs)
        noise_fs = noise_experiment(tests, prep, frames, fs, cfg, backend, log) if cfg.run_noise else pd.DataFrame()
        bw_fs = bandwidth_experiment(frames, tests, prep, fs, cfg, backend, log) if cfg.run_bandwidth else pd.DataFrame()
        all_noise.append(noise_fs)
        all_bw.append(bw_fs)

        log("  figures ...")
        feats = prep_full.features
        for s in cv_df.site.unique():
            fig_cv_bars(cv_sum_fs, s, fs, feats, R, cfg)
            yv = frames[s]["target"].to_numpy()
            scope = "internal" if s == ref else "local"
            fig_roc({m: (yv, sc) for m, sc in oofs[s].items()}, family, "roc-cv",
                    f"ROC curves, {scope} cross-validation (out-of-fold) — {site_name(s)}",
                    f"ROC curves of all models trained and tested inside {tex(site_name(s))} (out-of-fold scores of "
                    f"the first CV repeat; n = {len(yv)}, prevalence {yv.mean():.0%}); solid lines: quantum models, "
                    f"dashed: classical; legend values are ROC AUCs; {tex(FS_LABEL.get(fs, fs))}.",
                    "sec:res-internal" if s == ref else "sec:res-local", s, fs, R, main=False)
        fig_auc_heatmap(ref_sum, ext_df, fs, R, cfg)
        fig_transport(local_sum, ext_df, fs, R, cfg)
        fig_sens_spec_mcc(ext_df, fs, R)
        fig_forest(tests_fs, fs, R, cfg)
        for s in tests:
            y = tests[s][1]
            fig_roc({sp.name: (ext_scores[(sp.name, s)][0], ext_scores[(sp.name, s)][1]) for sp in specs}, family,
                    "roc-external", f"ROC curves, external test — {site_name(s)} (n={len(y)}, prevalence "
                    f"{np.mean(y):.0%}) | trained on {site_short(ref)}",
                    f"ROC curves of all models trained on {tex(site_name(ref))} and tested on {tex(site_name(s))} "
                    f"(n = {len(y)}, prevalence {np.mean(y):.0%}); solid lines: quantum models, dashed: classical; "
                    f"legend values are ROC AUCs; {tex(_fs_text(fs, feats))}.", "sec:res-external", s, fs, R,
                    main=(s == POOLED and fs == "transportable"))
            fig_site_gap(ref_sum, local_sum, ext_df, s, fs, R, cfg)
            fig_confusions(ext_df, s, fs, R)
            fig_forest(tests_fs, fs, R, cfg, site=s)
            fig_noise(noise_fs, s, fs, R)
            fig_bandwidth(bw_fs, s, fs, R, cfg)

    cv_all = pd.concat(all_cv, ignore_index=True)
    cv_sum = summarise_cv(cv_all)
    ext_all = pd.concat(all_ext, ignore_index=True)
    nonempty = lambda L: pd.concat([d for d in L if not d.empty], ignore_index=True) if any(  # noqa: E731
        not d.empty for d in L) else pd.DataFrame()
    tests_all, int_all = nonempty(all_tests), nonempty(all_int)
    noise_all, bw_all, preds_all = nonempty(all_noise), nonempty(all_bw), nonempty(all_preds)
    fig_times(ext_all[ext_all.site == POOLED] if (ext_all.site == POOLED).any() else ext_all, R, cfg)

    tables = {"T4_cv_per_fold": cv_all, "T5_cv_summary": cv_sum, "T6_external_metrics": ext_all,
              "T7_quantum_vs_comparator_external": tests_all, "T8_quantum_vs_comparator_cv": int_all,
              "T9_noise": noise_all, "T10_bandwidth": bw_all, "T11_external_predictions": preds_all}
    for name, df in tables.items():
        df.to_csv(os.path.join(out["tab"], f"{name}.csv"), index=False)
    try:
        with pd.ExcelWriter(os.path.join(out["root"], "results.xlsx")) as xw:
            for name, df in {"T0a_harmonisation": harmon.reset_index(), "T0c_overlap": overlap, "T1_sites": t1,
                             **tables}.items():
                if name != "T11_external_predictions":
                    df.to_excel(xw, sheet_name=name[:31], index=False)
    except Exception as exc:  # noqa: BLE001
        log(f"Excel export skipped ({exc}); CSV tables are in {out['tab']}")

    log("\n[4] LaTeX files")
    meta = {"version": VERSION, "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
            "environment": env, "reference": cfg.reference_site, "features": feats_used, "candidates": cands,
            "models": [{"name": sp.name, "family": sp.family, "kind": sp.quantum_kind} for sp in specs],
            "figures": R.entries}
    try:        # lets --latex-only rebuild everything later without repeating the experiments
        with open(os.path.join(out["latex"], "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, default=str)
    except Exception as exc:  # noqa: BLE001
        log(f"  run_meta.json not written ({exc})")
    tnames, lerr = build_latex(out, cfg, R, t1, harmon, feats_used, cv_sum, ext_all, tests_all, noise_all, bw_all,
                               cands, specs, env, log)
    log(f"  {len(R.entries)} figures ({sum(e['placement'] == 'main' for e in R.entries)} main); "
        f"see {os.path.join(out['latex'], 'figure_index.md')}")

    with _Soft("report", lerr, log):
        write_report(out, cfg, env, t1, feats_used, R, cv_sum, ext_all, tests_all, overlap)
    with open(os.path.join(out["root"], "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
                   "environment": env, "features": feats_used, "data_files": sources,
                   "runtime_minutes": round((time.time() - t_start) / 60, 2)}, f, indent=2, default=str)
    log(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Open {os.path.join(out['root'], 'report.html')}")
    if lerr:
        log(f"NOTE: {len(lerr)} part(s) of the LaTeX output failed (see latex/latex_errors.txt). Fix, then run "
            f"'python multicenter_qml_heart_v2.py --latex-only' to rebuild them in seconds.")


if __name__ == "__main__":
    main()
