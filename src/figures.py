"""Publication figures for the report (single-column A4, 2 cm margins: full width ~17 cm,
half width ~8.3 cm). Matplotlib only; vector PDF with embedded TrueType fonts.

Inputs (per model that exists): <results>/<model>/metrics.json and test_scores.npz, as written
by src/analysis.py. Every metric is stored as [point, lo, hi] (percentile bootstrap, 95 %).

Usage:
    python src/figures.py results [figures_out_dir] [model ...] [--png PREVIEW_DIR]
Default out dir: report/figures/.  Default models: qwen0.5b qwen1.5b qwen3b (missing ones skipped).

Figures:
    fig_main_auroc.pdf  (full)  AUROC + 95% CI, (a) all test questions, (b) confident subset
    fig_scale.pdf       (half)  confident-subset AUROC vs model size, 5 key detectors
    fig_layers.pdf      (half)  descriptive TEST AUROC per layer at the answer token (never used
                                for any choice): probe (left), GMM-prop. with K=6 (right); stars
                                mark the layers chosen on DEV
    fig_bic.pdf         (small) BIC / AIC vs K (chosen covariance type), minimum marked
    fig_conformal.pdf   (half)  conformal abstention: realised joint risk and coverage vs alpha
    fig_tsne.pdf        (full)  appendix: t-SNE of Zt, largest model, 2 seeds
"""

import argparse
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_MODELS = ["qwen0.5b", "qwen1.5b", "qwen3b"]
CM = 1 / 2.54
FULL, HALF = 17.0 * CM, 8.3 * CM

# style
OI = {  # Okabe-Ito
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}
FAMILIES = [  # (family label, colour, [(key, display name), ...]) in plotting order
    (
        "Trivial",
        "#8C8C8C",
        [
            ("copies_question", "Copies the question"),
            ("answer_len_tokens", "Answer length"),
            ("question_len_chars", "Question length"),
        ],
    ),
    (
        "Output-based",
        OI["vermillion"],
        [
            ("neg_seq_logprob", "Neg. sequence log-prob"),
            ("neg_mean_logprob", "Neg. mean log-prob"),
            # mean_entropy dropped for space (tracks neg. mean log-prob)
            ("semantic_entropy", "Semantic entropy"),
            ("disagreement", "Disagreement"),
        ],
    ),
    (
        "Label-free hidden state",
        OI["blue"],
        [
            ("gmm_density", "GMM density"),
            ("gmm_prop_disagreement", "GMM-prop. disagreement"),
            ("gmm_prop_disagreement_fixed", "GMM-prop., fixed layer"),
            ("labelfree_logreg_disagreement", "Linear map to disagr."),
        ],
    ),
    (
        "Supervised, output features",
        OI["purple"],
        [("probe_output_features", "Probe on output features")],
    ),
    ("Supervised, hidden states", OI["green"], [("probe_logreg", "Probe on hidden states")]),
    # probe_lda / probe_linsvm dropped for space (within ~0.02 AUROC of log. reg.)
]
DET_STYLE = {  # key detectors (scale, conformal, confounds); colours follow the families
    "neg_seq_logprob": ("Neg. seq. log-prob", OI["vermillion"], "o", "-"),
    "semantic_entropy": ("Semantic entropy", OI["orange"], "D", "--"),
    "probe_output_features": ("Probe, output feat.", OI["purple"], "v", (0, (1, 1.2))),
    "gmm_prop_disagreement": ("GMM-prop. disagr.", OI["blue"], "s", "-"),
    "labelfree_logreg_disagreement": ("Linear map to disagr.", OI["sky"], "P", (0, (3, 1.5))),
    "probe_logreg": ("Probe, hidden states", OI["green"], "^", "-."),
}
SCALE_KEYS = [
    "neg_seq_logprob",
    "gmm_prop_disagreement",
    "labelfree_logreg_disagreement",
    "probe_output_features",
    "probe_logreg",
]
CONFORMAL_KEYS = ["neg_seq_logprob", "semantic_entropy", "gmm_prop_disagreement", "probe_logreg"]
CONFOUND_KEYS = ["neg_seq_logprob", "gmm_prop_disagreement", "probe_logreg"]
LEN_BINS = {0: "1 tok.", 1: "2 tok.", 2: "3–4", 3: "5–8", 4: "9+"}
MODEL_MARKERS = ["o", "s", "^", "D", "v"]
MODEL_COLORS = ["#BDBDBD", "#7A7A7A", "#000000", OI["purple"], OI["orange"]]
TSNE_GROUPS = [
    ("Not confident", "#BBBBBB", "o", 6),
    ("Confident, correct", OI["green"], "s", 9),
    ("Confident, wrong", OI["vermillion"], "^", 11),
]


def set_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderaxespad": 0.3,
            "legend.columnspacing": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.labelpad": 2.5,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "grid.color": "#E3E3E3",
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "lines.linewidth": 1.2,
            "lines.markersize": 4,
            "errorbar.capsize": 0,
            "pdf.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def vgrid(ax, axis="y"):
    """Light grid on the value axis only."""
    ax.grid(True, axis=axis)
    ax.grid(False, axis="x" if axis == "y" else "y")


def panel_label(ax, s, x=-0.02, y=1.02, ha="right"):
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va="bottom", fontsize=8.5, fontweight="bold")


# data
def model_size(name):
    m = re.search(r"(\d+(?:\.\d+)?)\s*b", name.lower())
    return float(m.group(1)) if m else float("nan")


def model_label(name):
    s = model_size(name)
    return f"{s:g}B" if np.isfinite(s) else name


def load_models(results_dir, models):
    out = []
    for name in models:
        d = os.path.join(results_dir, name)
        mpath, spath = os.path.join(d, "metrics.json"), os.path.join(d, "test_scores.npz")
        if not os.path.isfile(mpath):
            print(f"[figures] skip {name}: no {mpath}", file=sys.stderr)
            continue
        with open(mpath) as f:
            metrics = json.load(f)
        scores = None
        if os.path.isfile(spath):
            with np.load(spath) as z:
                scores = {k: z[k] for k in z.files}
        out.append(
            {
                "name": name,
                "label": model_label(name),
                "size": model_size(name),
                "metrics": metrics,
                "scores": scores,
            }
        )
    # order by size (unknown sizes last, keep input order among them)
    out.sort(key=lambda m: (not np.isfinite(m["size"]), m["size"] if np.isfinite(m["size"]) else 0))
    for i, m in enumerate(out):
        m["marker"] = MODEL_MARKERS[i % len(MODEL_MARKERS)]
        m["color"] = MODEL_COLORS[i % len(MODEL_COLORS)]
    return out


def metric(m, det, key):
    """[point, lo, hi] for detector `det` (baselines or detectors), NaN-filled if missing."""
    M = m["metrics"]
    for group in ("baselines", "detectors"):
        d = (M.get(group) or {}).get(det)
        if d and key in d:
            v = np.asarray(d[key], float).ravel()
            if v.size == 3:
                return v
            if v.size == 1:
                return np.array([v[0], np.nan, np.nan])
    return np.full(3, np.nan)


def num(x):
    """float, with None / missing / non-numeric -> NaN (JSON may hold null or NaN)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def ci_err(v):
    """xerr/yerr (2x1) from [point, lo, hi]; zero-length if CI is NaN."""
    p, lo, hi = v
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.zeros((2, 1))
    return np.array([[max(p - lo, 0)], [max(hi - p, 0)]])


def save(fig, out_dir, name, png_dir=None):
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    if png_dir:
        fig.savefig(os.path.join(png_dir, name.replace(".pdf", ".png")), dpi=200)
    plt.close(fig)
    print(f"[figures] wrote {path}")


def empty_note(ax, msg="no data"):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color="#777777")


def fig_main_auroc(models, out_dir, png_dir):
    rows = []  # (key, name, colour, family_index); rows with no value for any model are skipped
    for fi, (_, col, dets) in enumerate(FAMILIES):
        rows += [
            (k, n, col, fi)
            for k, n in dets
            if any(
                np.isfinite(metric(m, k, "all_auroc")[0])
                or np.isfinite(metric(m, k, "conf_auroc")[0])
                for m in models
            )
        ]
    fams = sorted({r[3] for r in rows})
    # y positions, with a small gap between families; top-to-bottom in family order
    ys, y, prev = [], 0.0, None
    for _, _, _, fi in rows:
        if prev is not None and fi != prev:
            y += 0.45
        ys.append(y)
        y += 1.0
        prev = fi
    ys = -np.array(ys)
    nm = len(models)
    offs = (np.arange(nm) - (nm - 1) / 2) * (0.36 if nm == 2 else 0.7 / max(nm, 1))
    # common x range from the data (AUROC near 0 is rare; do not waste half the axis on it)
    los = [
        metric(m, k, key)[i]
        for m in models
        for k, *_ in rows
        for key in ("all_auroc", "conf_auroc")
        for i in (0, 1)
    ]
    los = [v for v in los if np.isfinite(v)]
    xmin = min(0.3, np.floor(min(los) * 10) / 10) if los else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 6.4 * CM), sharey=True)
    for ax, key, lab in zip(
        axes,
        ("all_auroc", "conf_auroc"),
        ("(a) all TEST questions", "(b) confident TEST questions"),
    ):
        ax.axvline(0.5, color="#555555", lw=0.7, ls=(0, (4, 3)), zorder=1)
        for (det, _, col, _), y0 in zip(rows, ys):
            for j, m in enumerate(models):
                v = metric(m, det, key)
                if not np.isfinite(v[0]):
                    continue
                ax.errorbar(
                    v[0],
                    y0 - offs[j],
                    xerr=ci_err(v),
                    fmt=m["marker"],
                    color=col,
                    ms=3.0 if nm > 1 else 3.6,
                    mfc=col,
                    mec="white",
                    mew=0.35,
                    elinewidth=0.75,
                    zorder=3,
                )
        ax.set_xlim(xmin - 0.01, 1.01)
        ax.set_xticks(np.arange(np.ceil(xmin * 10) / 10, 1.001, 0.1))
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(
                lambda v, _: (
                    f"{v:.1f}"
                    if abs(v * 10 - round(v * 10)) < 1e-6 and round(v * 10) % 2 == 0
                    else ""
                )
            )
        )
        ax.set_xlabel("AUROC (error detection)", labelpad=1.5)
        vgrid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=7.2)
        ax.text(0.0, 1.0, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([n for _, n, _, _ in rows])
    axes[0].set_ylim(ys.min() - 0.6, ys.max() + 0.6)
    # legends: family colours (+ model markers if several models)
    handles = [
        Line2D([], [], ls="none", marker="s", color=FAMILIES[fi][1], ms=4.5, label=FAMILIES[fi][0])
        for fi in fams
    ]
    if nm > 1:
        handles += [
            Line2D(
                [],
                [],
                ls="none",
                marker=m["marker"],
                color="#444444",
                mec="white",
                mew=0.35,
                ms=3.6,
                label=m["label"],
            )
            for m in models
        ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, -0.01),
        handletextpad=0.15,
        columnspacing=0.9,
        fontsize=7.2,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    save(fig, out_dir, "fig_main_auroc.pdf", png_dir)


def fig_scale(models, out_dir, png_dir):
    ms = [m for m in models if np.isfinite(m["size"])]
    fig, ax = plt.subplots(figsize=(HALF, 5.6 * CM))
    ax.axhline(0.5, color="#555555", lw=0.8, ls=(0, (4, 3)), zorder=1)
    sizes = np.array([m["size"] for m in ms])
    nk = len(SCALE_KEYS)
    for i, det in enumerate(SCALE_KEYS):
        name, col, mk, ls = DET_STYLE[det]
        if not ms:
            break
        V = np.array([metric(m, det, "conf_auroc") for m in ms])
        x = sizes * 10 ** ((i - (nk - 1) / 2) * 0.014)  # small multiplicative dodge on the log axis
        ok = np.isfinite(V[:, 0])
        if not ok.any():
            continue
        lo = np.where(np.isfinite(V[:, 1]), V[:, 0] - V[:, 1], 0)
        hi = np.where(np.isfinite(V[:, 2]), V[:, 2] - V[:, 0], 0)
        ax.errorbar(
            x[ok],
            V[ok, 0],
            yerr=[np.maximum(lo[ok], 0), np.maximum(hi[ok], 0)],
            color=col,
            marker=mk,
            ls=ls,
            lw=1.2,
            ms=4,
            mec="white",
            mew=0.4,
            elinewidth=0.8,
            alpha=0.95,
            label=name,
            zorder=3,
        )
    ax.set_xscale("log")
    ticks = [0.5, 1.5, 3]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.4, 3.8)
    ax.set_ylim(0.28, 1.0)
    ax.set_xlabel("Model size (B parameters, log scale)")
    ax.set_ylabel("AUROC, confident subset")
    vgrid(ax, "y")
    if not ms:
        empty_note(ax, "no model with a known size")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.45, 1.0),
            handletextpad=0.3,
            columnspacing=0.7,
            fontsize=6.6,
        )
    fig.tight_layout()
    save(fig, out_dir, "fig_scale.pdf", png_dir)


def fig_layers(models, out_dir, png_dir):
    """DESCRIPTIVE: confident-subset AUROC per layer at the answer token, computed on TEST and never
    used for any choice. The sweep GMM is K=6, diagonal (not the BIC choice). Stars mark the layers
    selected on DEV (label-free criterion for the GMM, supervised CV for the probe)."""
    fig, axes = plt.subplots(1, 2, figsize=(HALF, 5.4 * CM), sharey=True)
    for ax, key, skey, lab in zip(
        axes,
        ("test_probe_conf", "test_gmm_conf"),
        ("supervised", "labelfree"),
        ("Probe, hidden states", "GMM-propagated disagr."),
    ):
        ax.axhline(0.5, color="#555555", lw=0.8, ls=(0, (4, 3)), zorder=1)
        any_data = False
        for m in models:
            M = m["metrics"]
            sweep = (M.get("layer_sweep") or {}).get("answer") or []
            if not sweep:
                continue
            layers = np.array([r["layer"] for r in sweep], float)
            vals = np.array([num(r.get(key)) for r in sweep], float)
            n_layers = M["summary"]["n_layers_plus_emb"] - 1
            ax.plot(layers / n_layers, vals, color=m["color"], lw=1.1, label=m["label"], zorder=3)
            any_data = True
            sel = (M.get("selected") or {}).get(skey) or {}
            l_star = sel.get("layer")
            if sel.get("position") == "answer" and l_star in layers:
                v = vals[layers == l_star][0]
                ax.plot(
                    l_star / n_layers,
                    v,
                    marker="*",
                    ms=8,
                    color=m["color"],
                    mec="white",
                    mew=0.5,
                    ls="none",
                    zorder=4,
                )
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_ylim(0.28, 1.0)
        ax.set_xlabel("Relative depth")
        vgrid(ax, "y")
        ax.text(0.0, 1.02, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)
        if not any_data:
            empty_note(ax)
    axes[0].set_ylabel("AUROC, confident subset")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="*", ms=7, color="#555555", ls="none"))
    labels.append("chosen on DEV")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.55, 1.0),
        handletextpad=0.3,
        columnspacing=0.8,
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.6)
    save(fig, out_dir, "fig_layers.pdf", png_dir)


def fig_bic(models, out_dir, png_dir):
    """Delta-criterion relative to its own minimum, per model, so that models with different
    absolute scales share one axis. Each model uses its own chosen covariance type."""
    fig, axes = plt.subplots(1, 2, figsize=(HALF, 4.6 * CM), sharex=True)
    any_data = False
    for ax, crit, ylabel in zip(
        axes, ("bic", "aic"), (r"$\Delta$BIC ($\times 10^3$)", r"$\Delta$AIC ($\times 10^3$)")
    ):
        for m in models:
            g = m["metrics"].get("gmm") or {}
            cov = g.get("cov")
            tab = [r for r in g.get("bic_table") or [] if r.get("cov") == cov]
            if not tab:
                continue
            K = np.array([r["K"] for r in tab], float)
            v = np.array([r.get(crit, np.nan) for r in tab], float)
            o = np.argsort(K)
            K, v = K[o], v[o]
            if not np.isfinite(v).any():
                continue
            i = np.nanargmin(v)
            d = (v - v[i]) / 1e3
            ax.plot(
                K,
                d,
                color=m["color"],
                lw=1.1,
                marker=m["marker"],
                ms=2.8,
                mec="white",
                mew=0.3,
                label=f"{m['label']} ({cov})",
                zorder=3,
            )
            ax.plot(
                K[i],
                0,
                marker="o",
                ms=6.5,
                mfc="none",
                mec=m["color"],
                mew=1.1,
                ls="none",
                zorder=4,
            )
            any_data = True
        ax.set_xlabel("Components $K$")
        ax.set_ylabel(ylabel)
        vgrid(ax, "y")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
        if not any_data:
            empty_note(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        handles.append(Line2D([], [], marker="o", ms=6, mfc="none", mec="#555555", ls="none"))
        labels.append("minimum")
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(handles),
            bbox_to_anchor=(0.55, 1.0),
            handletextpad=0.3,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=0.8)
    save(fig, out_dir, "fig_bic.pdf", png_dir)


def fig_conformal(models, out_dir, png_dir):
    """Largest available model. Mean +- std over random calibration/evaluation splits of TEST."""
    m = next((mm for mm in reversed(models) if mm["metrics"].get("conformal")), None)
    fig, axes = plt.subplots(1, 2, figsize=(HALF, 5.8 * CM), sharex=True)
    amax = 0.35
    if m is not None:
        C = m["metrics"]["conformal"]
        alist = sorted({float(a) for d in C.values() for a in d})
        amax = max(alist) * 1.15 if alist else amax
        for i, det in enumerate(CONFORMAL_KEYS):
            name, col, mk, ls = DET_STYLE[det]
            if det not in C:
                continue
            ak = sorted(C[det], key=float)
            a = np.array([float(x) for x in ak])
            dx = (i - 1.5) * 0.006
            for ax, key in zip(axes, ("risk", "coverage")):
                mu = np.array([C[det][k].get(key, [np.nan, np.nan])[0] for k in ak], float)
                sd = np.array([C[det][k].get(key, [np.nan, np.nan])[1] for k in ak], float)
                ok = np.isfinite(mu)
                ax.errorbar(
                    a[ok] + dx,
                    mu[ok],
                    yerr=np.nan_to_num(sd[ok]),
                    color=col,
                    marker=mk,
                    ls=ls,
                    lw=1.1,
                    ms=3.6,
                    mec="white",
                    mew=0.4,
                    elinewidth=0.8,
                    label=name,
                    zorder=3,
                )
    lim = [0, amax]
    axes[0].plot(lim, lim, color="#555555", lw=0.8, ls=(0, (4, 3)), zorder=1)
    axes[0].text(
        0.72 * amax,
        0.95 * amax,
        r"risk $=\alpha$",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    axes[0].set_xlim(lim)
    axes[0].set_ylim(0, max(axes[0].get_ylim()[1], 1.08 * amax))
    axes[0].set_ylabel("Realised joint risk")
    axes[1].set_ylabel("Coverage (frac. answered)")
    axes[1].set_ylim(0, None)
    for ax in axes:
        ax.set_xlabel(r"Target risk $\alpha$")
        vgrid(ax, "y")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
        if m is None:
            empty_note(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.55, 1.0),
            handletextpad=0.4,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.83), w_pad=0.8)
    save(fig, out_dir, "fig_conformal.pdf", png_dir)


def fig_tsne(models, out_dir, png_dir, seeds=(0, 1), perplexity=30):
    """Appendix. t-SNE positions (and cluster sizes / distances) are not meaningful and change with
    the seed; two seeds side by side make that visible."""
    from sklearn.manifold import TSNE

    m = next(
        (mm for mm in reversed(models) if mm["scores"] is not None and "Zt" in mm["scores"]), None
    )
    fig, axes = plt.subplots(1, len(seeds), figsize=(FULL, 6.4 * CM))
    if m is not None:
        S = m["scores"]
        Z = np.asarray(S["Zt"], float)
        err = np.asarray(S["err"]).astype(bool)
        conf = np.asarray(S["confident"]).astype(bool)
        ok = np.isfinite(Z).all(1)
        Z, err, conf = Z[ok], err[ok], conf[ok]
        groups = [~conf, conf & ~err, conf & err]
        perp = min(perplexity, max(2.0, (len(Z) - 1) / 3.0))
        for ax, seed in zip(axes, seeds):
            Y = TSNE(
                n_components=2,
                perplexity=perp,
                init="random",
                learning_rate="auto",
                random_state=seed,
            ).fit_transform(Z)
            for (name, col, mk, s), g in zip(TSNE_GROUPS, groups):
                ax.scatter(
                    Y[g, 0],
                    Y[g, 1],
                    s=s,
                    c=col,
                    marker=mk,
                    lw=0.25,
                    edgecolors="white",
                    label=f"{name} (n={g.sum()})",
                    zorder=3 if name != "Not confident" else 2,
                    rasterized=len(Z) > 3000,
                )
            ax.text(
                0.01, 0.99, f"seed {seed}", transform=ax.transAxes, ha="left", va="top", fontsize=8
            )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if m is None:
            empty_note(ax)
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    axes[1].set_xlabel("t-SNE 1")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        if m is not None:
            labels = [f"{x}" for x in labels]
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.5, 0.0),
            markerscale=1.6,
            handletextpad=0.2,
        )
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2)
    save(fig, out_dir, "fig_tsne.pdf", png_dir)


# main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", help="results directory containing <model>/metrics.json")
    p.add_argument("out_dir", nargs="?", default=os.path.join(ROOT, "report", "figures"))
    p.add_argument("models", nargs="*", default=None)
    p.add_argument("--png", default=None, help="also save PNG previews to this directory")
    a = p.parse_args(argv)
    models = load_models(a.results, a.models or DEFAULT_MODELS)
    if not models:
        sys.exit(
            f"[figures] no model found in {a.results} (looked for {a.models or DEFAULT_MODELS})"
        )
    os.makedirs(a.out_dir, exist_ok=True)
    if a.png:
        os.makedirs(a.png, exist_ok=True)
    print("[figures] models:", ", ".join(m["name"] for m in models))
    set_style()
    for fn in (fig_main_auroc, fig_scale, fig_layers, fig_bic, fig_conformal, fig_tsne):
        try:
            fn(models, a.out_dir, a.png)
        except Exception as e:  # one broken figure should not block the others
            print(f"[figures] {fn.__name__} FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            plt.close("all")


if __name__ == "__main__":
    main()
