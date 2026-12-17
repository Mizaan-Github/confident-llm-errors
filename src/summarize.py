"""Build the report's main table and a plain-text digest of every number quoted in the report.

All numbers come from results/<model>/metrics.json and test_scores.npz (written by analysis.py).
The post-hoc rank-average analysis below fits nothing: it adds the ranks of two TEST scores.

Usage:
    python src/summarize.py results report/tab_main.tex results/summary.md
"""

import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

MODELS = [("qwen0.5b", "0.5B"), ("qwen1.5b", "1.5B"), ("qwen3b", "3B")]

ROWS = [  # (group, key, label)
    ("Output-level, no labels", "neg_seq_logprob", "Neg.\\ sequence log-prob."),
    ("Output-level, no labels", "mean_entropy", "Mean token entropy"),
    ("Output-level, no labels", "semantic_entropy", "Semantic entropy"),
    ("Output-level, no labels", "answer_len_tokens", "Answer length"),
    ("Hidden states, no labels", "gmm_density", "\\GMM density $-\\log f(z)$"),
    ("Hidden states, no labels", "gmm_prop_disagreement", "\\GMM-propagated disagreement $s$ (H1)"),
    ("Hidden states, no labels", "gmm_prop_disagreement_fixed", "\\quad same, fixed layer"),
    ("Hidden states, no labels", "labelfree_logreg_disagreement", "Linear map to disagreement"),
    ("Supervised (ceilings)", "probe_output_features", "Probe on output features"),
    ("Supervised (ceilings)", "probe_logreg", "Probe on hidden states (log.\\ reg.)"),
    ("Supervised (ceilings)", "probe_lda", "Probe on hidden states (LDA)"),
]


def get(m, key):
    for g in ("baselines", "detectors"):
        if key in m.get(g, {}):
            return m[g][key]
    raise KeyError(key)


def fmt_ci(v, bold=False):
    p, lo, hi = v
    s = f"{p:.2f}"
    if bold:
        s = f"\\textbf{{{s}}}"
    return f"{s} {{\\scriptsize[{lo:.2f}, {hi:.2f}]}}"


def rank_average(z, a, b, n_boot=1000, seed=0):
    c = z["confident"].astype(bool)
    e = z["err"].astype(int)[c]
    s, g = z[a][c], z[b][c]
    comb = rankdata(s) + rankdata(g)
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n_boot):
        i = rng.randint(0, len(e), len(e))
        if e[i].min() == e[i].max():
            continue
        d.append(roc_auc_score(e[i], comb[i]) - roc_auc_score(e[i], s[i]))
    return {
        "rho": float(spearmanr(s, g)[0]),
        "auroc_a": float(roc_auc_score(e, s)),
        "auroc_b": float(roc_auc_score(e, g)),
        "auroc_rankavg": float(roc_auc_score(e, comb)),
        "diff": [
            float(roc_auc_score(e, comb) - roc_auc_score(e, s)),
            float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)),
        ],
    }


def main(res, tab_out, md_out):
    metrics = {}
    for name, label in MODELS:
        with open(os.path.join(res, name, "metrics.json")) as source:
            metrics[label] = json.load(source)
    scores = {label: np.load(os.path.join(res, name, "test_scores.npz")) for name, label in MODELS}
    labels = [label for _, label in MODELS]

    # LaTeX table
    table = []
    table.append("\\begin{tabular}{@{}l" + "c" * len(labels) + "@{}}")
    table.append("\\toprule")
    table.append(" & " + " & ".join(f"Qwen2.5-{label}" for label in labels) + " \\\\")
    table.append("\\midrule")
    summaries = {label: metrics[label]["summary"] for label in labels}
    table.append(
        "Accuracy (exact match) & "
        + " & ".join(f"{summaries[label]['accuracy']:.2f}" for label in labels)
        + " \\\\"
    )
    table.append(
        "Confident answers (share of questions) & "
        + " & ".join(f"{summaries[label]['frac_confident']:.2f}" for label in labels)
        + " \\\\"
    )
    table.append(
        "Error rate among confident answers & "
        + " & ".join(f"{summaries[label]['error_rate_among_confident']:.2f}" for label in labels)
        + " \\\\"
    )
    table.append(
        "Confident TEST questions (of which wrong) & "
        + " & ".join(
            f"{summaries[label]['n_test_confident']} ({summaries[label]['n_test_confident_errors']})"
            for label in labels
        )
        + " \\\\"
    )
    prev = None
    for grp, key, name in ROWS:
        if grp != prev:
            table.append("\\midrule")
            table.append(f"\\multicolumn{{{len(labels) + 1}}}{{@{{}}l}}{{\\emph{{{grp}}}}} \\\\")
            prev = grp
        cells = []
        for label in labels:
            v = get(metrics[label], key)["conf_auroc"]
            cells.append(fmt_ci(v, bold=(key == "gmm_prop_disagreement" and v[1] > 0.5)))
        table.append(f"{name} & " + " & ".join(cells) + " \\\\")
    table.append("\\midrule")
    cells = []
    for label in labels:
        p, lo, hi, _ = metrics[label]["paired_conf_auroc_diff"][
            "probe_logreg - probe_output_features"
        ]
        cells.append((f"{p:+.3f} {{\\scriptsize[{lo:+.3f}, {hi:+.3f}]}}").replace("-", "$-$"))
    table.append("Hidden minus output probe (H2, paired) & " + " & ".join(cells) + " \\\\")
    table.append("\\bottomrule")
    table.append("\\end{tabular}")
    with open(tab_out, "w") as f:
        f.write("% generated by src/summarize.py, do not edit by hand\n" + "\n".join(table) + "\n")

    # digest
    out = ["# Numbers digest (generated by src/summarize.py)", ""]
    for label in labels:
        m = metrics[label]
        out.append(f"## Qwen2.5-{label}")
        out.append("summary: " + json.dumps(m["summary"]))
        out.append("selected: " + json.dumps(m["selected"]))
        g = {k: v for k, v in m["gmm"].items() if k not in ("bic_table",)}
        out.append("gmm: " + json.dumps(g))
        out.append("")
        out.append("| detector | all AUROC | conf AUROC [CI] | conf AUPRC [CI] |")
        out.append("|---|---|---|---|")
        for grp in ("baselines", "detectors"):
            for k, v in m[grp].items():
                a, c, p = v["all_auroc"], v["conf_auroc"], v["conf_auprc"]
                out.append(
                    f"| {k} | {a[0]:.3f} | {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | {p[0]:.3f} [{p[1]:.3f}, {p[2]:.3f}] |"
                )
        out.append("")
        out.append(
            "paired differences (point, lo, hi, one-sided p): "
            + json.dumps(m["paired_conf_auroc_diff"])
        )
        out.append("controls: " + json.dumps(m["controls"]))
        out.append("label_robustness: " + json.dumps(m["label_robustness"]))
        out.append("split_seeds: " + json.dumps(m["split_seeds"]))
        out.append("confounds: " + json.dumps(m["confounds"]))
        cal = {k: v for k, v in m["calibration"].items() if k != "components"}
        out.append("calibration: " + json.dumps(cal))
        conf = {}
        for det, d in m["conformal"].items():
            conf[det] = {
                a: {
                    kk: (
                        vv
                        if not isinstance(vv, list)
                        else [round(x, 4) if x == x else None for x in vv]
                    )
                    for kk, vv in r.items()
                }
                for a, r in d.items()
            }
        out.append("conformal (mean, sd over 200 splits): " + json.dumps(conf))
        for a, b in (
            ("base_neg_seq_logprob", "gmm_prop_disagreement"),
            ("base_neg_seq_logprob", "labelfree_logreg_disagreement"),
        ):
            out.append(
                f"post-hoc rank average {a} + {b}: " + json.dumps(rank_average(scores[label], a, b))
            )
        out.append("")
    with open(md_out, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", tab_out, md_out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
