#!/usr/bin/env python3
"""
qubit_sweep.py  --  effect of the number of qubits (companion to multicenter_qml_heart_v2.py)

The kernel models and the classical comparators are refitted with n = 2, 3, ..., 8 features of the
transportable feature set (n features = n qubits for the kernel models). For every n the features are
chosen by the same recursive feature elimination as in the main analysis, inside every training fold;
with n equal to the number of candidate features all of them are used. Every model is evaluated by
repeated cross-validation at the reference hospital and by external validation at every other hospital,
and the concentration of the quantum kernels is measured on the reference data.

The variational models (VQC, QNN) keep their two qubits (two principal components, as in the original
study) and are not part of this analysis, so it runs much faster than the main script.

Usage (in the folder of multicenter_qml_heart_v2.py, after the main run):
    python qubit_sweep.py                    # n = 2 .. number of transportable candidates (8)
    python qubit_sweep.py --qubits 2-6       # another range
    python qubit_sweep.py --plot-only        # only redraw the figure and rewrite the LaTeX files

Everything is written to results_multicenter/qubits/:
    tables/Q1_cv_folds.csv, Q2_cv_summary.csv, Q3_external.csv, Q4_kernel.csv, Q5_features.csv
    figures/qubits_transportable.pdf/.png
"""
import argparse
import importlib
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import multicenter_qml_heart_v2 as mc
except ImportError as exc:  # noqa: F841
    raise SystemExit("qubit_sweep.py must be in the same folder as multicenter_qml_heart_v2.py")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

VERSION = "1.0"
FS = "transportable"
ZZ_LOW_COLOR = "#A84A0F"
CLASSICAL_ORDER = ["LR", "SVM-RBF", "RF", "GBM", "MLP"]
COLOR = dict(mc.MODEL_COLOR)
KERNEL_ROWS = [("Z", 1.0, "Pauli-$Z$, $s=1$"), ("ZZ", 1.0, "$ZZ$, $s=1$")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=mc.Config.data_dir)
    p.add_argument("--out", default=mc.Config.out_dir, help="results folder of the main run")
    p.add_argument("--sites", default=",".join(mc.DEFAULT_SITES))
    p.add_argument("--reference", default=mc.Config.reference_site)
    p.add_argument("--qubits", default="2-max", help="e.g. 2-8, 2-max or 2,3,5,8")
    p.add_argument("--zz-low-scale", type=float, default=0.25,
                   help="second bandwidth for the ZZ kernel (0 = leave out)")
    p.add_argument("--backend", choices=["auto", "qiskit", "numpy"], default="auto")
    p.add_argument("--cv-splits", type=int)
    p.add_argument("--cv-repeats", type=int)
    p.add_argument("--bootstrap", type=int)
    p.add_argument("--bagging-estimators", type=int)
    p.add_argument("--missing-threshold", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--quick", action="store_true", help="fast smoke test (not for reporting)")
    p.add_argument("--fig-formats", default="pdf,png")
    p.add_argument("--fig-titles", action="store_true", help="put a title inside the image (off by default)")
    p.add_argument("--plot-only", action="store_true", help="redraw the figure and LaTeX files from the CSVs")
    return p.parse_args()


def parse_qubits(text, n_max):
    out = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a = int(a)
            b = n_max if b == "max" else int(b)
            out.update(range(a, b + 1))
        else:
            out.add(n_max if part == "max" else int(part))
    return sorted(n for n in out if 1 <= n <= n_max)


def low_name(scale):
    return f"QSVC-ZZ (s={scale:g})"


def slug(name):
    return (name.lower().replace(" ", "").replace("(", "-").replace(")", "").replace("=", "")
            .replace(".", ""))


# ----------------------------------------------------------------------------------------
# Computation
# ----------------------------------------------------------------------------------------
def build_specs(cfg, backend, zz_low):
    cfg.run_variational = False
    specs = mc.build_specs(cfg, backend)
    if zz_low:
        grid = cfg.qsvc_C_grid if cfg.tune_quantum_C else None
        s = cfg.seed
        specs.insert([sp.name for sp in specs].index("QSVC-ZZ") + 1, mc.ModelSpec(
            low_name(zz_low), "quantum", lambda: mc.QuantumKernelSVC(
                mc.KernelEngine(backend, "ZZ", cfg.feature_map_reps, cfg.zz_entanglement), zz_low,
                C=cfg.qsvc_C, C_grid=grid, seed=s), "kernel"))
    return specs


def run(a, cfg, out, log):
    has_qiskit = mc.qiskit_available()
    backend = a.backend if a.backend != "auto" else ("qiskit" if has_qiskit else "numpy")
    if backend == "qiskit" and not has_qiskit:
        raise SystemExit("--backend qiskit requested but qiskit / qiskit-machine-learning are not installed.")
    env = {"python": platform.python_version(), "backend": backend, "script_version": VERSION,
           "main_script_version": mc.VERSION}
    for mod in ("qiskit", "qiskit_machine_learning", "sklearn", "numpy", "pandas"):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    log("=" * 78)
    log(f"Qubit sweep v{VERSION} | backend: {backend}" + (" | QUICK MODE" if cfg.quick else ""))
    log("Environment:", json.dumps(env))
    if backend == "qiskit":
        env["kernel_selfcheck"] = mc.kernel_selfcheck(log)

    log("\n[1] Loading and harmonising data")
    frames, _, _, _ = mc.load_all(cfg, log, out)
    miss = pd.DataFrame({s: frames[s][mc.FEATURES].isna().mean() for s in frames})
    cands = mc.transportable_candidates(miss, cfg)
    log(f"  transportable candidates (missing <= {cfg.missing_threshold:.0%} at every site): {cands}")
    qubits = parse_qubits(a.qubits, len(cands))
    if not qubits:
        raise SystemExit(f"No valid number of qubits in '{a.qubits}' (1 .. {len(cands)}).")
    zz_low = a.zz_low_scale if a.zz_low_scale and a.zz_low_scale != 1.0 else None
    specs = build_specs(cfg, backend, zz_low)
    log(f"  numbers of qubits: {qubits}")
    log(f"  models: {[s.name for s in specs]}")

    ref = cfg.reference_site
    train = frames[ref]
    y_ref = train["target"].to_numpy()
    cv_rows, ext_rows, ker_rows, feat_rows = [], [], [], []
    t_all = time.time()
    for n in qubits:
        t0 = time.time()
        log(f"\n[2] n = {n} qubits")
        cfg.transportable_k = n                      # make_preprocessor(...) of the main script uses this
        prep = mc.make_preprocessor(FS, cands, cfg).fit(train)
        log(f"  features selected on all {mc.site_short(ref)} patients: {prep.features}")
        feat_rows.append({"n_qubits": n, "features": ", ".join(prep.features)})
        # kernel concentration on the reference data
        Xref = prep.transform(train)
        kernels = list(KERNEL_ROWS) + ([("ZZ", zz_low, f"$ZZ$, $s={zz_low:g}$")] if zz_low else [])
        for fmap, sc, _ in kernels:
            eng = mc.KernelEngine(backend, fmap, cfg.feature_map_reps, cfg.zz_entanglement)
            K = eng.gram(Xref * sc)
            off = K[~np.eye(len(K), dtype=bool)]
            ker_rows.append({"n_qubits": n, "feature_map": fmap, "angle_scale": sc,
                             "offdiag_mean": float(off.mean()), "offdiag_sd": float(off.std()),
                             "random_level": 1 / 2 ** n, "z_limit": (5 / 8) ** n})
        # internal cross-validation at the reference hospital (same splits as the main analysis)
        cv_df, _ = mc.cross_validate(train, ref, "reference", FS, cands, specs, cfg, log, cfg.cv_repeats)
        cv_df["n_qubits"] = n
        cv_rows.append(cv_df)
        # external validation (trained on all reference patients)
        ext_df, _, _, _, _, _ = mc.external_validation(frames, FS, cands, specs, cfg, log)
        ext_df["n_qubits"] = n
        ext_rows.append(ext_df)
        log(f"  n = {n} done in {(time.time() - t0) / 60:.1f} min")
    log(f"\nAll numbers of qubits done in {(time.time() - t_all) / 60:.1f} min")

    cv = pd.concat(cv_rows, ignore_index=True)
    summ = []
    for n, g in cv.groupby("n_qubits"):
        s = mc.summarise_cv(g)
        s["n_qubits"] = n
        summ.append(s)
    summ = pd.concat(summ, ignore_index=True)
    ext = pd.concat(ext_rows, ignore_index=True)
    ker = pd.DataFrame(ker_rows)
    feats = pd.DataFrame(feat_rows)
    cv.to_csv(os.path.join(out["tab"], "Q1_cv_folds.csv"), index=False)
    summ.to_csv(os.path.join(out["tab"], "Q2_cv_summary.csv"), index=False)
    ext.to_csv(os.path.join(out["tab"], "Q3_external.csv"), index=False)
    ker.to_csv(os.path.join(out["tab"], "Q4_kernel.csv"), index=False)
    feats.to_csv(os.path.join(out["tab"], "Q5_features.csv"), index=False)
    meta = {"env": env, "qubits": qubits, "candidates": cands, "main_k": mc.Config.transportable_k,
            "zz_low_scale": zz_low, "cv_folds": int(cv.groupby(["n_qubits", "model"]).size().max()),
            "reference": ref, "quick": cfg.quick}
    with open(os.path.join(out["root"], "qubit_run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    consistency_check(a, summ, log)
    return summ, ext, ker, feats, meta


def consistency_check(a, summ, log):
    """With n equal to the main analysis, the CV AUCs must equal those of the main run."""
    path = os.path.join(a.out, "tables", "T5_cv_summary.csv")
    k = mc.Config.transportable_k
    if not os.path.exists(path) or k not in set(summ.n_qubits):
        return
    main = pd.read_csv(path)
    main = main[(main.feature_set == FS) & (main.site == mc.Config.reference_site)]
    mine = summ[summ.n_qubits == k]
    both = mine.merge(main, on="model", suffixes=("", "_main"))
    if both.empty:
        return
    diff = float((both["AUC_mean"] - both["AUC_mean_main"]).abs().max())
    log(f"Check: with n = {k} the CV AUCs {'equal' if diff < 1e-6 else 'DIFFER FROM'} those of the main run "
        f"(max |difference| = {diff:.1e}{'' if diff < 1e-6 else '; were different settings used?'})")


# ----------------------------------------------------------------------------------------
# Figure and LaTeX
# ----------------------------------------------------------------------------------------
def make_figure(summ, ext, ker, meta, cfg, out):
    qubits = meta["qubits"]
    main_k = meta["main_k"]
    zz_low = meta.get("zz_low_scale")
    name_low = low_name(zz_low) if zz_low else None
    if name_low:
        COLOR[name_low] = ZZ_LOW_COLOR
    pooled = ext[ext.site == mc.POOLED]
    models = [m for m in CLASSICAL_ORDER + ["QSVC-Z", "QSVC-ZZ", name_low, "Bagging-QSVC"]
              if m and m in set(summ.model)]
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2))
    for m in models:
        quantum = m not in CLASSICAL_ORDER
        style = dict(color=COLOR.get(m, "#999"), lw=1.8 if quantum else 1.3,
                     ls="-" if quantum else "--", marker="o" if quantum else "s", ms=4, label=m)
        c = summ[summ.model == m].sort_values("n_qubits")
        axes[0].plot(c.n_qubits, c.AUC_mean, **style)
        e = pooled[pooled.model == m].sort_values("n_qubits")
        axes[1].plot(e.n_qubits, e.AUC, **style)
    kcol = {("Z", 1.0): COLOR["QSVC-Z"], ("ZZ", 1.0): COLOR["QSVC-ZZ"]}
    if zz_low:
        kcol[("ZZ", zz_low)] = COLOR[name_low]
    for (fmap, sc), col in kcol.items():
        k = ker[(ker.feature_map == fmap) & np.isclose(ker.angle_scale, sc)].sort_values("n_qubits")
        lab = ("Pauli-$Z$" if fmap == "Z" else "$ZZ$") + f", $s={sc:g}$"
        axes[2].plot(k.n_qubits, k.offdiag_mean, color=col, marker="o", ms=4, lw=1.8, label=lab)
    nn = np.array(qubits, float)
    axes[2].plot(nn, 0.5 ** nn, color="#FF6B6B", lw=1.2, label=r"random states, $1/2^n$")
    axes[2].plot(nn, (5 / 8) ** nn, color="#777", lw=1.2, ls=":", label=r"Pauli-$Z$ limit, $(5/8)^n$")
    axes[2].set_yscale("log")
    titles = [f"(a) {mc.site_short(meta['reference'])}: cross-validated AUC",
              "(b) Pooled external hospitals: AUC", "(c) Kernel concentration (training data)"]
    ylabels = ["ROC AUC", "ROC AUC", "Mean off-diagonal kernel value"]
    for ax, t, yl in zip(axes, titles, ylabels):
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("Number of qubits (features)")
        ax.set_ylabel(yl)
        ax.set_xticks(qubits)
        ax.grid(alpha=0.3)
        if main_k in qubits:
            ax.axvline(main_k, color="#555", lw=0.8, ls=":")
    axes[2].legend(frameon=False, fontsize=9, loc="lower left")
    h, lab = axes[0].get_legend_handles_labels()
    cl = [(hh, ll) for hh, ll in zip(h, lab) if ll in CLASSICAL_ORDER]      # row 1: classical models
    qu = [(hh, ll) for hh, ll in zip(h, lab) if ll not in CLASSICAL_ORDER]  # row 2: quantum models
    ncol = max(len(cl), len(qu))
    blank = plt.Line2D([], [], alpha=0)
    cl += [(blank, "")] * (ncol - len(cl))
    qu += [(blank, "")] * (ncol - len(qu))
    order = [x for pair in zip(cl, qu) for x in pair]                      # legend fills column by column
    fig.legend([o[0] for o in order], [o[1] for o in order], loc="lower center", ncol=ncol, frameon=False,
               fontsize=10)
    if cfg.fig_titles:
        fig.suptitle("Effect of the number of qubits (transportable feature set)", fontweight="bold")
        fig.tight_layout(rect=(0, 0.13, 1, 0.93))
    else:
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext_ in cfg.fig_formats:
        fig.savefig(os.path.join(out["fig"], f"qubits_transportable.{ext_}"), dpi=cfg.fig_dpi, bbox_inches="tight")
    plt.close(fig)


def write_latex(summ, ext, ker, feats, meta, out):
    qubits = meta["qubits"]
    zz_low = meta.get("zz_low_scale")
    name_low = low_name(zz_low) if zz_low else None
    pooled = ext[ext.site == mc.POOLED]
    M = {}

    def put(key, val):
        M[f"qb/{key}"] = val

    nrange = f"{qubits[0]}--{qubits[-1]}" if qubits == list(range(qubits[0], qubits[-1] + 1)) \
        else ", ".join(map(str, qubits))
    put("n-range", nrange)
    put("n-min", str(qubits[0]))
    put("n-max", str(qubits[-1]))
    put("n-count", str(len(qubits)))
    put("cv-folds", str(meta["cv_folds"]))
    put("candidates-count", str(len(meta["candidates"])))
    if zz_low:
        put("zz-low-scale", f"{zz_low:g}")
    for r in feats.itertuples():
        put(f"n-{r.n_qubits}/features", mc.tex(r.features))
    models = [m for m in CLASSICAL_ORDER + ["QSVC-Z", "QSVC-ZZ", name_low, "Bagging-QSVC"]
              if m and m in set(summ.model)]
    cv_auc, ex_auc = {}, {}
    for m in models:
        sm = slug(m)
        c = summ[summ.model == m].set_index("n_qubits")
        e = pooled[pooled.model == m].set_index("n_qubits")
        for n in qubits:
            if n in c.index:
                r = c.loc[n]
                put(f"n-{n}/{sm}/cv-auc", f"{r.AUC_mean:.3f}")
                put(f"n-{n}/{sm}/cv-auc-ci", mc.fmt_ci(r.AUC_mean, r.AUC_lo, r.AUC_hi))
                cv_auc[(m, n)] = float(r.AUC_mean)
            if n in e.index:
                r = e.loc[n]
                put(f"n-{n}/{sm}/ext-auc", f"{r.AUC:.3f}")
                put(f"n-{n}/{sm}/ext-auc-ci", mc.fmt_ci(r.AUC, r.get("AUC_lo", np.nan), r.get("AUC_hi", np.nan)))
                ex_auc[(m, n)] = float(r.AUC)
        for tag, d in (("cv", cv_auc), ("ext", ex_auc)):
            vals = {n: d[(m, n)] for n in qubits if (m, n) in d}
            if vals:
                best = max(vals, key=vals.get)
                put(f"best-n-{tag}/{sm}", str(best))
                put(f"best-{tag}/{sm}", f"{vals[best]:.3f}")
                put(f"{tag}-range/{sm}", f"{min(vals.values()):.3f}--{max(vals.values()):.3f}")
    # best quantum kernel model versus the classical comparator at every n
    comp = mc.Config.comparator
    qm = [m for m in ["QSVC-Z", "QSVC-ZZ", name_low, "Bagging-QSVC"] if m in models]
    for tag, d in (("cv", cv_auc), ("ext", ex_auc)):
        diffs = []
        for n in qubits:
            q = [d[(m, n)] for m in qm if (m, n) in d]
            if q and (comp, n) in d:
                diffs.append(max(q) - d[(comp, n)])
        if diffs:
            put(f"count-q-better-{tag}", str(sum(x > 0 for x in diffs)))
            put(f"max-dq-{tag}", f"{max(diffs):+.3f}".replace("-", "$-$"))
            put(f"min-dq-{tag}", f"{min(diffs):+.3f}".replace("-", "$-$"))
    # all models: overall range of AUC over every n
    allc = [v for v in cv_auc.values()]
    alle = [v for v in ex_auc.values()]
    if allc:
        put("cv-range/all", f"{min(allc):.3f}--{max(allc):.3f}")
    if alle:
        put("ext-range/all", f"{min(alle):.3f}--{max(alle):.3f}")
    # kernel concentration
    for (fmap, sc), tag in ((("Z", 1.0), "z"), (("ZZ", 1.0), "zz")) + (((("ZZ", zz_low), "zz-low"),) if zz_low else ()):
        k = ker[(ker.feature_map == fmap) & np.isclose(ker.angle_scale, sc)].set_index("n_qubits")
        for n in qubits:
            if n in k.index:
                put(f"n-{n}/offdiag/{tag}", f"{k.loc[n].offdiag_mean:.3f}")
        for alias, n in (("first", qubits[0]), ("last", qubits[-1])):
            if n in k.index:
                put(f"{alias}/offdiag/{tag}", f"{k.loc[n].offdiag_mean:.3f}")
    for n in qubits:
        put(f"n-{n}/random-level", f"{1 / 2 ** n:.3f}")
    put("first/random-level", f"{1 / 2 ** qubits[0]:.3f}")
    put("last/random-level", f"{1 / 2 ** qubits[-1]:.3f}")
    lines = ["% Auto-generated by qubit_sweep.py. Do not edit: re-run the script to update.",
             "% Use in the text as \\res{qb/<key>}.",
             "\\providecommand{\\res}[1]{\\ifcsname res:#1\\endcsname\\csname res:#1\\endcsname\\else\\textbf{??}\\fi}"]
    lines += [f"\\expandafter\\def\\csname res:{k}\\endcsname{{{v}}}" for k, v in M.items()]
    with open(os.path.join(out["latex"], "qubit_macros.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame({"key": list(M), "value": list(M.values())}).to_csv(
        os.path.join(out["latex"], "qubit_index.csv"), index=False)
    # figure environment
    nmath = (f"{qubits[0]},\\dots,{qubits[-1]}" if qubits == list(range(qubits[0], qubits[-1] + 1))
             else ",".join(map(str, qubits)))
    low = (f", $ZZ$ kernel also with angle scale $s={zz_low:g}$" if zz_low else "")
    cap = (f"Effect of the number of qubits, transportable feature set: the kernel models and the classical "
           f"comparators were refitted with $n={nmath}$ features (= qubits for the kernel models), selected by "
           f"recursive feature elimination inside every training fold (with $n={len(meta['candidates'])}$, all "
           f"candidate features){low}. (a) ROC AUC at {mc.tex(mc.site_name(meta['reference']))} (repeated stratified "
           f"cross-validation, mean of {meta['cv_folds']} splits). (b) ROC AUC on all external hospitals pooled "
           f"(models trained on all {mc.tex(mc.site_short(meta['reference']))} patients). (c) Mean off-diagonal "
           f"value of the training kernel at {mc.tex(mc.site_short(meta['reference']))} (log scale), with the random-state level $1/2^n$ and the large-bandwidth "
           f"limit $(5/8)^n$ of the Pauli-$Z$ kernel. Solid lines: quantum kernel models; dashed: classical models; "
           f"dotted vertical line: the {meta['main_k']} qubits of the main analysis. The variational models keep "
           f"two qubits and are not shown.")
    snippet = ["% Auto-generated by qubit_sweep.py. Do not edit: re-run the script to update.",
               "\\begin{figure}[htbp]", "  \\centering",
               "  \\includegraphics[width=\\linewidth]{\\resultsdir/qubits/figures/qubits_transportable}",
               f"  \\caption{{{cap}}}", "  \\label{fig:qubits:transportable}", "\\end{figure}"]
    with open(os.path.join(out["latex"], "figs", "qubits_transportable.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(snippet) + "\n")


def main():
    a = parse_args()
    sites = [s.strip().lstrip("+") for s in a.sites.split(",") if s.strip()]
    sites = [a.reference] + [s for s in dict.fromkeys(sites) if s != a.reference]
    cfg = mc.Config(data_dir=a.data_dir, out_dir=a.out, backend=a.backend, sites=tuple(sites),
                    reference_site=a.reference)
    if a.quick:
        cfg.apply_quick()
    for k_arg, k_cfg in [("cv_splits", "cv_splits"), ("cv_repeats", "cv_repeats"), ("bootstrap", "n_bootstrap"),
                         ("bagging_estimators", "bagging_estimators"), ("missing_threshold", "missing_threshold"),
                         ("seed", "seed")]:
        if getattr(a, k_arg) is not None:
            setattr(cfg, k_cfg, getattr(a, k_arg))
    cfg.fig_formats = tuple(x.strip() for x in a.fig_formats.split(",") if x.strip())
    cfg.fig_titles = a.fig_titles
    np.random.seed(cfg.seed)
    root = os.path.join(a.out, "qubits")
    out = {"root": root, "fig": os.path.join(root, "figures"), "tab": os.path.join(root, "tables"),
           "latex": os.path.join(root, "latex")}
    for d in list(out.values()) + [os.path.join(out["latex"], "figs")]:
        os.makedirs(d, exist_ok=True)
    if a.plot_only:
        rd = lambda name: pd.read_csv(os.path.join(out["tab"], name))  # noqa: E731
        try:
            summ, ext, ker, feats = rd("Q2_cv_summary.csv"), rd("Q3_external.csv"), rd("Q4_kernel.csv"), rd("Q5_features.csv")
            with open(os.path.join(root, "qubit_run.json"), encoding="utf-8") as f:
                meta = json.load(f)
        except FileNotFoundError as exc:
            raise SystemExit(f"{exc.filename} not found: run qubit_sweep.py without --plot-only first.")
    else:
        log = mc.Logger(os.path.join(root, "log_qubits.txt"))
        summ, ext, ker, feats, meta = run(a, cfg, out, log)
    make_figure(summ, ext, ker, meta, cfg, out)
    write_latex(summ, ext, ker, feats, meta, out)
    print(f"\nFigure, tables and LaTeX files written to {root}")


if __name__ == "__main__":
    main()
