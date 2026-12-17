"""Score short answers using normalised aliases and token overlap.

The main label requires an exact match. The lenient label accepts an alias
anywhere in the answer and is used only for the sensitivity analysis.
"""

import json
import re
import string
from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

_PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize(s):
    """Lowercase and remove ASCII punctuation, English articles and excess whitespace."""
    s = s.lower().translate(_PUNCTUATION)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(a, b):
    tokens_a, tokens_b = normalize(a).split(), normalize(b).split()
    if not tokens_a or not tokens_b:
        return float(tokens_a == tokens_b)
    common = Counter(tokens_a) & Counter(tokens_b)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(tokens_a), overlap / len(tokens_b)
    return 2 * p * r / (p + r)


def _normalized_aliases(aliases):
    return filter(None, map(normalize, aliases))


def exact_match(answer, aliases):
    return normalize(answer) in _normalized_aliases(aliases)


def contains_match(answer, aliases):
    # Padding prevents partial matches such as "York" in "Yorkshire".
    padded = f" {normalize(answer)} "
    return any(f" {alias} " in padded for alias in _normalized_aliases(aliases))


def cluster_answers(answers, cut=0.5):
    """Average-linkage hierarchical clustering on 1 - token F1. Returns labels 0..C-1."""
    n = len(answers)
    if n == 1:
        return np.zeros(1, dtype=int)
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            distances[i, j] = distances[j, i] = 1.0 - f1(answers[i], answers[j])
    tree = linkage(squareform(distances, checks=False), method="average")
    return fcluster(tree, t=cut, criterion="distance") - 1


def semantic_features(greedy, samples, cut=0.5):
    """Return cluster entropy, agreement with the greedy answer and cluster count.

    Cluster samples alone so the greedy answer cannot bridge distinct clusters.
    Agreement compares each sample to the greedy answer directly, so unanimous
    agreement can still coincide with positive entropy.
    """
    labels = cluster_answers(list(samples), cut=cut)
    counts = np.bincount(labels)
    probabilities = counts[counts > 0] / len(labels)
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    agreement = float(np.mean([1.0 - f1(greedy, x) <= cut for x in samples]))
    return entropy, agreement, len(probabilities)


def load(path, k=8, cut=0.5):
    """Label records in file order to preserve alignment with hidden states."""
    rows = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            aliases = list(dict.fromkeys(row["aliases"] + row.get("normalized_aliases", [])))
            greedy = row["greedy"]
            samples = row["samples"][:k]
            entropy, agreement, n_clusters = semantic_features(greedy, samples, cut=cut)
            rows.append(
                {
                    **row,
                    "aliases": aliases,
                    "correct": exact_match(greedy, aliases),
                    "correct_lenient": contains_match(greedy, aliases),
                    "sample_acc": float(np.mean([exact_match(x, aliases) for x in samples])),
                    "se": entropy,
                    "agree": agreement,
                    "n_clusters": n_clusters,
                    "confident": agreement == 1.0,
                }
            )
    return rows


if __name__ == "__main__":
    import sys

    rs = load(sys.argv[1])
    n = len(rs)
    acc = np.mean([r["correct"] for r in rs])
    accl = np.mean([r["correct_lenient"] for r in rs])
    conf = [r for r in rs if r["confident"]]
    ce = [r for r in conf if not r["correct"]]
    print(
        f"n={n} acc(EM)={acc:.3f} acc(lenient)={accl:.3f} confident={len(conf)} "
        f"confident errors={len(ce)} ({len(ce) / max(len(conf), 1):.1%} of confident)"
    )
    for r in ce[:10]:
        print(" -", r["question"][:70], "|", r["greedy"], "| gold:", r["aliases"][-1])
