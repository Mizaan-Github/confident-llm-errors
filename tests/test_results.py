"""Recompute the reported rankings without loading any model weights."""
import json
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.labels import semantic_features

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_agreement_does_not_imply_zero_entropy(self):
        entropy, agreement, clusters = semantic_features("New York", ["New", "York"] * 4)
        self.assertEqual(agreement, 1)
        self.assertEqual(clusters, 2)
        self.assertAlmostEqual(entropy, np.log(2))

    def test_test_set_scores(self):
        for model in ("qwen0.5b", "qwen1.5b", "qwen3b"):
            path = ROOT / "results" / model
            metrics = json.loads((path / "metrics.json").read_text())
            with np.load(path / "test_scores.npz") as scores:
                mask = scores["confident"]
                errors = scores["err"]
                self.assertEqual(mask.sum(), metrics["summary"]["n_test_confident"])
                self.assertEqual(errors[mask].sum(), metrics["summary"]["n_test_confident_errors"])
                for group, prefix in [("detectors", ""), ("baselines", "base_")]:
                    for name, row in metrics[group].items():
                        with self.subTest(model=model, score=name):
                            values = scores[prefix + name]
                            self.assertAlmostEqual(roc_auc_score(errors, values), row["all_auroc"][0])
                            self.assertAlmostEqual(
                                roc_auc_score(errors[mask], values[mask]), row["conf_auroc"][0]
                            )

    def test_embedded_scripts(self):
        notebook = json.loads((ROOT / "colab/aml_all_in_one.ipynb").read_text())
        scripts = {}
        for cell in notebook["cells"]:
            first, _, body = "".join(cell["source"]).partition("\n")
            if first.startswith("%%writefile "):
                scripts[first.split()[1]] = body
        self.assertEqual(set(scripts), {"src/generate.py", "src/labels.py", "src/analysis.py"})
        for name, source in scripts.items():
            self.assertEqual(source, (ROOT / name).read_text(), name)
