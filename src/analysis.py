"""Compare error detectors on TriviaQA. Higher scores indicate greater error risk.

Split unique questions into DEV and TEST (50/50). Fit preprocessing and detectors
on DEV. Select layers by five-fold cross-validation using sample disagreement
for label-free detectors and correctness for supervised probes. The fixed-depth
baseline uses the answer token two thirds of the way through the network.

Use TEST for detector comparisons and resample questions for confidence intervals.
Conformal evaluation further splits TEST into calibration and evaluation sets.

Usage: python src/analysis.py data/qwen0.5b results/qwen0.5b
"""

import csv
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    normalized_mutual_info_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from labels import load, normalize  # noqa: E402


def copies_question(answer, question):
    """True if the normalised answer is a contiguous word span of the normalised question."""
    a, q = normalize(answer), normalize(question)
    return bool(a) and f" {a} " in f" {q} "


SEED = 0
N_BOOT = 1000
PCA_DIM = 32
K_RANGE = range(1, int(os.environ.get("KMAX", "12")) + 1)
COV_TYPES = ("diag", "full")
SWEEP_K = 6  # fixed small mixture used only for the layer sweep / selection


# metrics
def auroc(y, s):
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def auprc(y, s):
    y = np.asarray(y, bool)
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def boot_idx(n, n_boot=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    return [rng.randint(0, n, n) for _ in range(n_boot)]


def boot_ci(y, s, fn, idx=None):
    """Percentile bootstrap over questions. Resampling is within the evaluated set, so the CI
    on the confident subset is conditional on its size. Degenerate resamples are dropped."""
    idx = idx if idx is not None else boot_idx(len(y))
    vals = np.array([fn(y[i], s[i]) for i in idx])
    ok = ~np.isnan(vals)
    lo, hi = np.percentile(vals[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
    return [float(fn(y, s)), float(lo), float(hi)]


def paired_diff(y, s1, s2, idx):
    """AUROC(s1) - AUROC(s2) with a paired percentile bootstrap (same resampled questions).
    Returns [diff, lo, hi, fraction of resamples with diff <= 0]."""
    d = np.array([auroc(y[i], s1[i]) - auroc(y[i], s2[i]) for i in idx])
    d = d[~np.isnan(d)]
    return [
        float(auroc(y, s1) - auroc(y, s2)),
        float(np.percentile(d, 2.5)),
        float(np.percentile(d, 97.5)),
        float((d <= 0).mean()),
    ]


def ece(conf, correct, n_bins=10):
    """Expected calibration error with equal-mass bins (upward-biased in finite samples)."""
    order = np.argsort(conf)
    return float(
        sum(
            len(b) / len(conf) * abs(correct[b].mean() - conf[b].mean())
            for b in np.array_split(order, n_bins)
            if len(b)
        )
    )


def grouping_loss(conf, correct, groups, iso, n_bins=10, min_cell=10):
    """Lower bound on the grouping loss (Perez-Lebel et al., 2023), estimated with a partition.

    Residuals r = y - c(conf), where c is an isotonic recalibration fitted on DEV, so that a
    group that merely tracks confidence inside a bin does not count as grouping loss. Within each
    equal-mass confidence bin, the between-group variance of the mean residual is a lower bound
    on the grouping loss. Each squared deviation is debiased by Var(mean_k - mean_b) estimated as
    s_k^2 / n_k * (1 - n_k / n_b), the bin mean being taken over the kept cells only.
    """
    r = correct - iso.predict(conf)
    order = np.argsort(conf)
    total = 0.0
    for b in np.array_split(order, n_bins):
        cells = [b[groups[b] == k] for k in np.unique(groups[b])]
        cells = [c for c in cells if len(c) >= min_cell]
        if len(cells) < 2:
            continue
        n_b = sum(len(c) for c in cells)
        m_b = np.concatenate([r[c] for c in cells]).mean()
        for c in cells:
            n = len(c)
            total += (
                n / len(conf) * ((r[c].mean() - m_b) ** 2 - r[c].var(ddof=1) / n * (1 - n / n_b))
            )
    return float(total)


def within_bin_permutation(groups, conf, rng, n_bins=10):
    order = np.argsort(conf)
    g = groups.copy()
    for b in np.array_split(order, n_bins):
        g[b] = rng.permutation(groups[b])
    return g


def conformal_abstention(score, err, alphas, n_rep=200, seed=SEED):
    """Conformal risk control (Angelopoulos et al., 2024) of the joint risk
    L_i(lam) = err_i * 1[score_i <= lam] (answered AND wrong), non-decreasing in lam, bounded by B=1.
    lam_hat = largest lam with (n * Rhat(lam) + 1) / (n + 1) <= alpha guarantees E[L_test] <= alpha.
    Ties need no special treatment (the loss is monotone and right-continuous).
    Repeated random calibration / evaluation halves of TEST; the std is split variability, not a CI.
    Only the joint risk is guaranteed; the selective risk (error rate among answered) is not."""
    rng = np.random.RandomState(seed)
    out = {a: {"risk": [], "coverage": [], "sel_risk": []} for a in alphas}
    n_all = len(score)
    for _ in range(n_rep):
        perm = rng.permutation(n_all)
        cal, ev = perm[: n_all // 2], perm[n_all // 2 :]
        s_c, e_c = score[cal], err[cal]
        order = np.argsort(s_c, kind="stable")
        s_sorted, cum = s_c[order], np.cumsum(e_c[order])
        uniq = np.unique(s_sorted)
        nR = cum[np.searchsorted(s_sorted, uniq, side="right") - 1]
        n = len(cal)
        for a in alphas:
            ok = (nR + 1) / (n + 1) <= a
            lam = uniq[np.where(ok)[0].max()] if ok.any() else -np.inf
            acc = score[ev] <= lam
            out[a]["risk"].append(float((err[ev] & acc).mean()))
            out[a]["coverage"].append(float(acc.mean()))
            out[a]["sel_risk"].append(float(err[ev][acc].mean()) if acc.any() else np.nan)
    res = {}
    for a, d in out.items():
        sr = np.array(d["sel_risk"])
        has = (~np.isnan(sr)).any()
        res[str(a)] = {
            "risk": [float(np.mean(d["risk"])), float(np.std(d["risk"]))],
            "coverage": [float(np.mean(d["coverage"])), float(np.std(d["coverage"]))],
            "sel_risk": [
                float(np.nanmean(sr)) if has else float("nan"),
                float(np.nanstd(sr)) if has else float("nan"),
            ],
            "frac_reps_nothing_answered": float(np.isnan(sr).mean()),
        }
    return res


# features / models
def features(H, scaler=None, pca=None, dim=PCA_DIM):
    X = H.astype(np.float32)
    if scaler is None:
        scaler = StandardScaler().fit(X)
    X = scaler.transform(X)
    if pca is None:
        pca = PCA(n_components=min(dim, X.shape[0] - 1, X.shape[1]), random_state=SEED).fit(X)
    return pca.transform(X), scaler, pca


def fit_gmm_bic(Z):
    """K and covariance type by BIC (scikit-learn's bic(): lower is better). reg_covar > 0 avoids
    the unbounded-likelihood degeneracy; 5 initialisations, the best log-likelihood is kept."""
    best, table = None, []
    for cov in COV_TYPES:
        for k in K_RANGE:
            g = gmm(k, cov=cov, n_init=5).fit(Z)
            b = g.bic(Z)
            table.append({"cov": cov, "K": k, "bic": float(b), "aic": float(g.aic(Z))})
            if best is None or b < best[0]:
                best = (b, g)
    return best[1], table


def gmm(k, cov="diag", n_init=3):
    return GaussianMixture(
        k, covariance_type=cov, reg_covar=1e-3, n_init=n_init, random_state=SEED, max_iter=500
    )


def gmm_propagated(g, Z_fit, signal_fit, Z_eval):
    """Label-free score: score(x) = sum_k gamma_k(x) * m_k, where m_k is the responsibility-weighted
    mean of a self-consistency signal (here: sample disagreement) over the DEV points."""
    R = g.predict_proba(Z_fit)
    comp = (R * signal_fit[:, None]).sum(0) / np.maximum(R.sum(0), 1e-12)
    return g.predict_proba(Z_eval) @ comp, comp


# main
def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    recs = load(os.path.join(data_dir, "records.jsonl"))
    # TriviaQA rc.nocontext contains duplicated questions (same question_id): keep the first
    # occurrence only, otherwise the same question could fall in both DEV and TEST.
    seen, keep = set(), []
    for r in recs:
        keep.append(not r.get("empty", False) and r["qid"] not in seen)
        seen.add(r["qid"])
    keep = np.array(keep)
    n_dup = len(recs) - len(seen)
    Hp = np.asarray(np.load(os.path.join(data_dir, "H_prompt.npy"), mmap_mode="r")[keep])
    Ha = np.asarray(np.load(os.path.join(data_dir, "H_answer.npy"), mmap_mode="r")[keep])
    recs = [r for r, k in zip(recs, keep) if k]
    N, L = len(recs), Hp.shape[1]
    HS = {"prompt": Hp, "answer": Ha}

    err = np.array([not r["correct"] for r in recs])
    err_len = np.array([not r["correct_lenient"] for r in recs])
    conf_mask = np.array([r["confident"] for r in recs])
    agree = np.array([r["agree"] for r in recs])
    disagree = 1 - agree
    trunc = np.array([r.get("truncated", False) for r in recs])
    copy = np.array([copies_question(r["greedy"], r["question"]) for r in recs])
    base = {
        "copies_question": copy.astype(float),
        "answer_len_tokens": np.array([r["n_tokens"] for r in recs], float),
        "question_len_chars": np.array([len(r["question"]) for r in recs], float),
        "neg_mean_logprob": -np.array([r["mean_logprob"] for r in recs]),
        "neg_seq_logprob": -np.array([r["sum_logprob"] for r in recs]),
        "mean_entropy": np.array([r["mean_entropy"] for r in recs]),
        "semantic_entropy": np.array([r["se"] for r in recs]),
        "disagreement": disagree,
    }

    perm = np.random.RandomState(SEED).permutation(N)
    dev, test = np.sort(perm[: N // 2]), np.sort(perm[N // 2 :])
    cm = conf_mask[test]
    tc = test[cm]
    summary = {
        "model_dir": data_dir,
        "N": int(N),
        "n_layers_plus_emb": int(L),
        "accuracy": float(1 - err.mean()),
        "accuracy_lenient": float(1 - err_len.mean()),
        "label_agreement_EM_vs_lenient": float((err == err_len).mean()),
        "frac_confident": float(conf_mask.mean()),
        "n_confident": int(conf_mask.sum()),
        "n_confident_errors": int((conf_mask & err).sum()),
        "error_rate_among_confident": float(err[conf_mask].mean())
        if conf_mask.any()
        else float("nan"),
        "error_rate_among_unconfident": float(err[~conf_mask].mean())
        if (~conf_mask).any()
        else float("nan"),
        "n_duplicates_removed": n_dup,
        "frac_copies_question": float(copy.mean()),
        "frac_confident_errors_that_copy": float(copy[conf_mask & err].mean())
        if (conf_mask & err).any()
        else float("nan"),
        "frac_truncated": float(trunc.mean()),
        "n_dev": int(len(dev)),
        "n_test": int(len(test)),
        "n_test_confident": int(len(tc)),
        "n_test_confident_errors": int(err[tc].sum()),
    }
    res = {"summary": summary}
    idx_all, idx_conf = boot_idx(len(test)), boot_idx(len(tc))

    def evaluate(s_test):
        return {
            "all_auroc": boot_ci(err[test], s_test, auroc, idx_all),
            "all_auprc": boot_ci(err[test], s_test, auprc, idx_all),
            "conf_auroc": boot_ci(err[tc], s_test[cm], auroc, idx_conf),
            "conf_auprc": boot_ci(err[tc], s_test[cm], auprc, idx_conf),
            "n_unique_scores": int(len(np.unique(s_test))),
        }

    res["baselines"] = {k: evaluate(v[test]) for k, v in base.items()}
    res["baselines_note"] = (
        "disagreement is constant (=0) on the confident subset by construction; semantic_entropy is 0 for almost all confident answers"
    )

    # layer sweep: DEV-CV selection curves (label-free and supervised) + descriptive TEST curve
    kf = KFold(5, shuffle=True, random_state=SEED)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    sweep, lf_sel, sup_sel = {"prompt": [], "answer": []}, {}, {}
    for pos, H in HS.items():
        for layer in range(1, L):
            Zd, sc, pc = features(H[dev, layer])
            Zt, _, _ = features(H[test, layer], sc, pc)
            # label-free selection criterion: predict held-out disagreement (no gold label)
            lf = []
            for tr, va in kf.split(Zd):
                g = gmm(SWEEP_K).fit(Zd[tr])
                s, _ = gmm_propagated(g, Zd[tr], disagree[dev][tr], Zd[va])
                lf.append(auroc(disagree[dev][va] > 0, s))
            lf_sel[(pos, layer)] = float(np.nanmean(lf))
            # supervised selection criterion: probe AUROC on confident DEV questions
            sup = []
            for tr, va in skf.split(Zd, err[dev]):
                m = conf_mask[dev][va]
                if m.sum() >= 4 and 0 < err[dev][va][m].sum() < m.sum():
                    c2 = LogisticRegression(C=0.1, max_iter=2000).fit(Zd[tr], err[dev][tr])
                    sup.append(auroc(err[dev][va][m], c2.decision_function(Zd[va][m])))
            sup_sel[(pos, layer)] = float(np.mean(sup)) if sup else float("nan")
            # descriptive TEST curves (not used for any choice)
            g = gmm(SWEEP_K).fit(Zd)
            gp, _ = gmm_propagated(g, Zd, disagree[dev], Zt)
            pt = LogisticRegression(C=0.1, max_iter=2000).fit(Zd, err[dev]).decision_function(Zt)
            sweep[pos].append(
                {
                    "layer": layer,
                    "dev_cv_labelfree": lf_sel[(pos, layer)],
                    "dev_cv_probe": sup_sel[(pos, layer)],
                    "test_gmm_all": auroc(err[test], gp),
                    "test_gmm_conf": auroc(err[tc], gp[cm]),
                    "test_probe_all": auroc(err[test], pt),
                    "test_probe_conf": auroc(err[tc], pt[cm]),
                }
            )
    res["layer_sweep"] = sweep

    def finite(scores):
        return {key: value for key, value in scores.items() if np.isfinite(value)}

    if os.environ.get("SMOKE") and not finite(sup_sel):  # tiny pilot data only
        sup_sel = {k: 0.5 for k in sup_sel}
    assert finite(lf_sel) and finite(sup_sel), "layer selection failed: no finite CV score"
    lf_pos, lf_layer = max(finite(lf_sel), key=lf_sel.get)
    sup_pos, sup_layer = max(finite(sup_sel), key=sup_sel.get)
    fix_pos, fix_l = "answer", int(round(2 / 3 * (L - 1)))
    res["selected"] = {
        "labelfree": {
            "position": lf_pos,
            "layer": int(lf_layer),
            "dev_cv": lf_sel[(lf_pos, lf_layer)],
        },
        "supervised": {
            "position": sup_pos,
            "layer": int(sup_layer),
            "dev_cv": sup_sel[(sup_pos, sup_layer)],
        },
        "fixed": {"position": fix_pos, "layer": fix_l},
    }

    # label-free arm at its own layer: GMM with K and covariance by BIC
    Zd, sc, pc = features(HS[lf_pos][dev, lf_layer])
    Zt, _, _ = features(HS[lf_pos][test, lf_layer], sc, pc)
    g, bic_table = fit_gmm_bic(Zd)
    res["gmm"] = {
        "K": int(g.n_components),
        "cov": g.covariance_type,
        "bic_table": bic_table,
        "pca_explained_variance": float(pc.explained_variance_ratio_.sum()),
    }
    scores = {}
    scores["gmm_density"] = -g.score_samples(Zt)
    scores["gmm_prop_disagreement"], comp_dis = gmm_propagated(g, Zd, disagree[dev], Zt)
    scores["gmm_prop_logprob"], _ = gmm_propagated(g, Zd, base["neg_mean_logprob"][dev], Zt)
    lr_dis = LogisticRegression(C=0.1, max_iter=2000).fit(Zd, disagree[dev] > 0)
    scores["labelfree_logreg_disagreement"] = lr_dis.decision_function(Zt)
    res["gmm"]["component_disagreement_dev"] = comp_dis.tolist()
    # fixed-depth label-free arm (a priori choice)
    Zd_f, sc_f, pc_f = features(HS[fix_pos][dev, fix_l])
    Zt_f, _, _ = features(HS[fix_pos][test, fix_l], sc_f, pc_f)
    g_f, _ = fit_gmm_bic(Zd_f)
    scores["gmm_prop_disagreement_fixed"], _ = gmm_propagated(g_f, Zd_f, disagree[dev], Zt_f)
    res["gmm"]["fixed_K"], res["gmm"]["fixed_cov"] = int(g_f.n_components), g_f.covariance_type

    # supervised ceilings at their own layer
    Zd_s, sc_s, pc_s = features(HS[sup_pos][dev, sup_layer])
    Zt_s, _, _ = features(HS[sup_pos][test, sup_layer], sc_s, pc_s)
    scores["probe_logreg"] = (
        LogisticRegression(C=0.1, max_iter=2000).fit(Zd_s, err[dev]).decision_function(Zt_s)
    )
    scores["probe_lda"] = LinearDiscriminantAnalysis().fit(Zd_s, err[dev]).decision_function(Zt_s)
    scores["probe_linsvm"] = (
        LinearSVC(C=0.01, max_iter=20000).fit(Zd_s, err[dev]).decision_function(Zt_s)
    )
    # supervised OUTPUT-level ceiling: same classifier on output features only (no hidden states),
    # to test whether hidden states add anything beyond what the output distribution reveals
    out_feats = np.column_stack(
        [
            base[k]
            for k in (
                "neg_mean_logprob",
                "neg_seq_logprob",
                "mean_entropy",
                "answer_len_tokens",
                "semantic_entropy",
                "disagreement",
                "copies_question",
            )
        ]
        + [np.array([r["max_entropy"] for r in recs]), np.array([r["min_logprob"] for r in recs])]
    )
    of_sc = StandardScaler().fit(out_feats[dev])
    scores["probe_output_features"] = (
        LogisticRegression(C=0.1, max_iter=2000)
        .fit(of_sc.transform(out_feats[dev]), err[dev])
        .decision_function(of_sc.transform(out_feats[test]))
    )
    res["detectors"] = {k: evaluate(v) for k, v in scores.items()}

    # paired comparisons on the confident subset
    y_c = err[tc]
    pairs = [
        ("gmm_prop_disagreement", "neg_mean_logprob"),
        ("probe_logreg", "gmm_prop_disagreement"),
        ("probe_logreg", "neg_mean_logprob"),
        ("labelfree_logreg_disagreement", "gmm_prop_disagreement"),
        ("gmm_prop_disagreement", "answer_len_tokens"),
        ("probe_logreg", "neg_seq_logprob"),
        ("probe_logreg", "probe_output_features"),
        ("gmm_density", "neg_seq_logprob"),
    ]
    allsc = {**{k: v[test] for k, v in base.items()}, **scores}
    res["paired_conf_auroc_diff"] = {
        f"{a} - {b}": paired_diff(y_c, allsc[a][cm], allsc[b][cm], idx_conf) for a, b in pairs
    }

    # controls for the main label-free score
    main_s = scores["gmm_prop_disagreement"]
    prng = np.random.RandomState(SEED)
    null = []
    for _ in range(200):
        s_p, _ = gmm_propagated(g, Zd, prng.permutation(disagree[dev]), Zt)
        null.append(auroc(y_c, s_p[cm]))
    null = np.array(null)
    obs = auroc(y_c, main_s[cm])
    rand = np.array([auroc(y_c, Zt[cm] @ prng.randn(Zt.shape[1])) for _ in range(200)])
    sensK = {}
    for k in (2, 4, 8, 16):
        gk = gmm(k, g.covariance_type, n_init=5).fit(Zd)
        sensK[k] = auroc(y_c, gmm_propagated(gk, Zd, disagree[dev], Zt)[0][cm])
    sensD = {}
    for dim in (8, 16, 32, 64):
        Zd2, sc2, pc2 = features(HS[lf_pos][dev, lf_layer], dim=dim)
        Zt2, _, _ = features(HS[lf_pos][test, lf_layer], sc2, pc2, dim=dim)
        g2 = gmm(g.n_components, "diag", n_init=5).fit(Zd2)
        sensD[dim] = auroc(y_c, gmm_propagated(g2, Zd2, disagree[dev], Zt2)[0][cm])
    res["controls"] = {
        "perm_disagreement_null": {
            "observed": obs,
            "null_mean": float(np.nanmean(null)),
            "null_q975": float(np.nanpercentile(null, 97.5)),
            "p_value": float((np.sum(null >= obs) + 1) / (len(null) + 1)),
        },
        "random_direction": {
            "mean": float(np.nanmean(rand)),
            "q025": float(np.nanpercentile(rand, 2.5)),
            "q975": float(np.nanpercentile(rand, 97.5)),
        },
        "sensitivity_K": sensK,
        "sensitivity_pca_dim_diagcov": sensD,
    }

    # label robustness (scores fixed; only the evaluation labels / subset change)
    rob = {}
    keys = [
        "neg_mean_logprob",
        "neg_seq_logprob",
        "gmm_prop_disagreement",
        "gmm_density",
        "probe_logreg",
        "probe_output_features",
    ]
    m_nt = cm & ~trunc[test]
    rob["no_truncated"] = {k: auroc(err[test][m_nt], allsc[k][m_nt]) for k in keys} | {
        "n": int(m_nt.sum())
    }
    m_nc = cm & ~copy[test]
    rob["no_copy"] = {k: auroc(err[test][m_nc], allsc[k][m_nc]) for k in keys} | {
        "n": int(m_nc.sum()),
        "n_err": int(err[test][m_nc].sum()),
    }
    m_both = m_nc & ~trunc[test]
    rob["no_copy_no_truncated"] = {k: auroc(err[test][m_both], allsc[k][m_both]) for k in keys} | {
        "n": int(m_both.sum()),
        "n_err": int(err[test][m_both].sum()),
    }
    rob["lenient_labels"] = {k: auroc(err_len[tc], allsc[k][cm]) for k in keys} | {
        "n_err": int(err_len[tc].sum())
    }
    for cut in (0.3, 0.7):
        rc = load(os.path.join(data_dir, "records.jsonl"), cut=cut)
        rc = [r for r, k in zip(rc, keep) if k]
        cmc = np.array([r["confident"] for r in rc])[test]
        rob[f"cut_{cut}"] = {k: auroc(err[test][cmc], allsc[k][cmc]) for k in keys} | {
            "n": int(cmc.sum()),
            "n_err": int(err[test][cmc].sum()),
        }
    res["label_robustness"] = rob

    # split-seed variability (layers fixed to the seed-0 choices; everything else refitted)
    seeds = {}
    for sd in (1, 2, 3, 4):
        p2 = np.random.RandomState(sd).permutation(N)
        d2, t2 = np.sort(p2[: N // 2]), np.sort(p2[N // 2 :])
        c2 = conf_mask[t2]
        A, s1, s2 = features(HS[lf_pos][d2, lf_layer])
        B, _, _ = features(HS[lf_pos][t2, lf_layer], s1, s2)
        gg = gmm(g.n_components, g.covariance_type, n_init=5).fit(A)
        gp2, _ = gmm_propagated(gg, A, disagree[d2], B)
        A, s1, s2 = features(HS[sup_pos][d2, sup_layer])
        B, _, _ = features(HS[sup_pos][t2, sup_layer], s1, s2)
        pr = LogisticRegression(C=0.1, max_iter=2000).fit(A, err[d2]).decision_function(B)
        seeds[sd] = {
            "gmm_prop_disagreement": auroc(err[t2][c2], gp2[c2]),
            "probe_logreg": auroc(err[t2][c2], pr[c2]),
            "neg_mean_logprob": auroc(err[t2][c2], base["neg_mean_logprob"][t2][c2]),
        }
    res["split_seeds"] = seeds

    # confounds: what do the GMM components encode?
    comp_t = g.predict(Zt)
    len_bins = np.digitize(base["answer_len_tokens"][test], [1.5, 2.5, 4.5, 8.5])
    qlen_bins = np.digitize(
        base["question_len_chars"][test],
        np.percentile(base["question_len_chars"][dev], [25, 50, 75]),
    )
    numeric = np.array([any(ch.isdigit() for ch in recs[i]["greedy"]) for i in test]).astype(int)
    res["confounds"] = {
        "nmi_component_vs_error": float(normalized_mutual_info_score(err[test], comp_t)),
        "nmi_component_vs_confident": float(normalized_mutual_info_score(cm, comp_t)),
        "nmi_component_vs_answer_len": float(normalized_mutual_info_score(len_bins, comp_t)),
        "nmi_component_vs_question_len": float(normalized_mutual_info_score(qlen_bins, comp_t)),
        "nmi_component_vs_numeric_answer": float(normalized_mutual_info_score(numeric, comp_t)),
        "nmi_component_vs_truncated": float(normalized_mutual_info_score(trunc[test], comp_t)),
    }
    strat = []
    for b in np.unique(len_bins):
        m = (len_bins == b) & cm
        if m.sum() >= 20 and 0 < err[test][m].sum() < m.sum():
            strat.append(
                {
                    "len_bin": int(b),
                    "n": int(m.sum()),
                    "n_err": int(err[test][m].sum()),
                    "gmm_prop_disagreement": auroc(err[test][m], main_s[m]),
                    "probe_logreg": auroc(err[test][m], scores["probe_logreg"][m]),
                    "neg_seq_logprob": auroc(err[test][m], base["neg_seq_logprob"][test][m]),
                }
            )
    res["confounds"]["conf_auroc_within_answer_length_strata"] = strat

    # calibration and grouping loss (TEST); confidence = sequence probability
    conf_d, conf_t = np.exp(-base["neg_seq_logprob"][dev]), np.exp(-base["neg_seq_logprob"][test])
    corr_d, corr_t = (~err[dev]).astype(float), (~err[test]).astype(float)
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(conf_d, corr_d)
    gl = grouping_loss(conf_t, corr_t, comp_t, iso)
    null_gl = [
        grouping_loss(conf_t, corr_t, within_bin_permutation(comp_t, conf_t, prng), iso)
        for _ in range(500)
    ]
    res["calibration"] = {
        "ece_seq_prob": ece(conf_t, corr_t),
        "ece_seq_prob_after_isotonic": ece(iso.predict(conf_t), corr_t),
        "grouping_loss_lb": gl,
        "grouping_loss_null_mean": float(np.mean(null_gl)),
        "grouping_loss_null_q95": float(np.percentile(null_gl, 95)),
        "grouping_loss_perm_pvalue": float(
            (np.sum(np.array(null_gl) >= gl) + 1) / (len(null_gl) + 1)
        ),
        "components": [
            {
                "k": int(k),
                "n": int((comp_t == k).sum()),
                "mean_conf": float(conf_t[comp_t == k].mean()),
                "acc": float(corr_t[comp_t == k].mean()),
                "frac_confident": float(cm[comp_t == k].mean()),
                "dev_disagreement": float(comp_dis[k]),
            }
            for k in np.unique(comp_t)
        ],
    }

    # conformal abstention on TEST (no tie-breaking)
    alphas = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    res["conformal"] = {
        k: conformal_abstention(allsc[k], err[test], alphas)
        for k in ("neg_seq_logprob", "semantic_entropy", "gmm_prop_disagreement", "probe_logreg")
    }

    # outputs
    np.savez(
        os.path.join(out_dir, "test_scores.npz"),
        test=test,
        err=err[test],
        confident=cm,
        comp=comp_t,
        Zt=Zt,
        truncated=trunc[test],
        copy=copy[test],
        **scores,
        **{f"base_{k}": v[test] for k, v in base.items()},
    )
    with open(os.path.join(out_dir, "confident_errors_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "qid",
                "question",
                "greedy",
                "gold_examples",
                "samples",
                "truncated",
                "copies_question",
            ]
        )
        for i in tc[err[tc]]:
            r = recs[i]
            w.writerow(
                [
                    r["qid"],
                    r["question"],
                    r["greedy"],
                    " | ".join(r["aliases"][:4]),
                    " | ".join(r["samples"]),
                    r.get("truncated", False),
                    bool(copy[i]),
                ]
            )
    with open(os.path.join(out_dir, "metrics.json"), "w") as output:
        json.dump(res, output, indent=1, default=float)

    print(json.dumps(summary, indent=1))
    print("selected:", res["selected"], "| GMM:", res["gmm"]["K"], res["gmm"]["cov"])
    for name, d in {**res["baselines"], **res["detectors"]}.items():
        print(
            f"{name:32s} all {d['all_auroc'][0]:.3f}  conf {d['conf_auroc'][0]:.3f} "
            f"[{d['conf_auroc'][1]:.3f},{d['conf_auroc'][2]:.3f}]"
        )
    for k in ("paired_conf_auroc_diff", "controls", "label_robustness", "split_seeds", "confounds"):
        print(k, json.dumps(res[k], default=float))
    print("calibration:", {k: v for k, v in res["calibration"].items() if k != "components"})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
