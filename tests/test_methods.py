"""
test_methods.py -- Automated checks of the from-scratch Naive Bayes (report equation numbers in
the test names' docstrings). No dataset needed: the tests use the hand-worked examples and the
Iteration 2 simulation.

Run from the repository root:   python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from fractions import Fraction as F

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import config as cfg
from load_data import stratified_split
from methods import (my_confusion_matrix, my_count_matrix, my_linear_rule, my_nb_fit,
                     my_nb_predict, my_pair_ratio_matrix, my_posterior, my_precision_recall,
                     my_scores, my_tokenize, my_wilson,
                     my_auc, my_brier, my_ece, my_log_loss, my_platt, my_roc_curve,
                     my_sigmoid)
from simulate import simulate_nb


def counts(texts, vocab, sparse=False):
    return my_count_matrix([my_tokenize(t) for t in texts], vocab, sparse=sparse)


class HandExamples(unittest.TestCase):
    """The two examples solved by hand with exact fractions."""

    def test_iteration2_example(self):
        """Iteration 2, Appendix A: theta = (3,3,2,1)/9 and (1,1,3,4)/9; P(spam|t1) = 3/7, P(spam|t2) = 2/3."""
        vocab = {"free": 0, "win": 1, "call": 2, "meet": 3}
        X = counts(["free win free", "win call", "call meet", "meet call meet"], vocab)
        m = my_nb_fit(X, np.array([1, 1, 0, 0]), alpha=1.0)
        hand_theta = np.array([[1, 1, 3, 4], [3, 3, 2, 1]]) / 9
        np.testing.assert_allclose(np.exp(m["log_lik"]), hand_theta, atol=1e-15)
        _, S = my_nb_predict(m, counts(["free meet", "free call"], vocab))
        np.testing.assert_allclose(my_posterior(S)[:, 1], [3 / 7, 2 / 3], atol=1e-15)

    def test_iteration3_example(self):
        """Iteration 3, Q1: P(spam | 'free call home') = 3993/6190."""
        vocab = {w: j for j, w in enumerate(["free", "win", "call", "meet", "home"])}
        train = ["free win call", "win free free", "call win", "meet home", "call meet home meet"]
        X = counts(train, vocab)
        m = my_nb_fit(X, np.array([1, 1, 1, 0, 0]), alpha=1.0)
        _, S = my_nb_predict(m, counts(["free call home"], vocab))
        self.assertAlmostEqual(my_posterior(S)[0, 1], float(F(3993, 6190)), places=15)


class Theorems(unittest.TestCase):
    """Properties proved in the Iteration 2 report."""

    def setUp(self):
        self.X, self.y, _ = simulate_nb()

    def test_smoothed_rows_sum_to_one(self):
        """Theorem 4: smoothed probabilities are positive and each row sums to 1."""
        theta = np.exp(my_nb_fit(self.X, self.y, alpha=cfg.ALPHA)["log_lik"])
        self.assertTrue((theta > 0).all())
        np.testing.assert_allclose(theta.sum(axis=1), 1.0, atol=1e-12)

    def test_zero_count_gives_minus_infinity(self):
        """Proposition 3: without smoothing, a word never seen in a class gives log 0 = -inf for it."""
        vocab = {"a": 0, "b": 1}
        m = my_nb_fit(counts(["a a", "b"], vocab), np.array([0, 1]), alpha=0.0)
        S = my_scores(counts(["a"], vocab), m["log_lik"], m["log_prior"])
        self.assertTrue(np.isneginf(S[0, 1]) and np.isfinite(S[0, 0]))

    def test_linear_rule(self):
        """Theorem 6: S_spam - S_ham = w^T x + b for every message."""
        m = my_nb_fit(self.X, self.y)
        _, S = my_nb_predict(m, self.X)
        w, b = my_linear_rule(m["log_lik"], m["log_prior"])
        np.testing.assert_allclose(S[:, 1] - S[:, 0], self.X @ w + b, atol=1e-12)

    def test_log_sum_exp_no_underflow(self):
        """Proposition 9: posteriors from scores near -2300 (0.01^500) are finite and sum to 1."""
        S = np.array([[500 * np.log(0.01), 500 * np.log(0.012)]])
        self.assertEqual(float(np.prod(np.full(500, 0.01))), 0.0)   # the plain product underflows
        P = my_posterior(S)
        self.assertTrue(np.isfinite(P).all())
        self.assertAlmostEqual(P.sum(), 1.0, places=12)
        self.assertGreater(P[0, 1], 0.999)

    def test_confusion_matrix_and_metrics(self):
        """Definition 10 / Proposition 7 on a hand-checkable case."""
        cm = my_confusion_matrix(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 0]))
        np.testing.assert_array_equal(cm, [[1, 1], [1, 2]])
        self.assertEqual(my_precision_recall(cm), (2 / 3, 2 / 3))

    def test_wilson_matches_scipy(self):
        """Theorem 10: our Wilson interval equals scipy.stats (check only)."""
        from scipy import stats
        for k, n in [(135, 140), (135, 149), (0, 10), (10, 10)]:
            ci = stats.binomtest(k, n).proportion_ci(method="wilson")
            np.testing.assert_allclose(my_wilson(k, n), (ci.low, ci.high), atol=1e-12)


class Implementation(unittest.TestCase):
    """The code against a library, against the truth, and dense against sparse storage."""

    def setUp(self):
        self.X, self.y, self.theta = simulate_nb()
        self.tr, self.te = slice(0, cfg.SIM_N_TRAIN), slice(cfg.SIM_N_TRAIN, None)

    def test_matches_sklearn(self):
        """Iteration 3, Q3: identical predictions and joint log-probabilities to 1e-10."""
        from sklearn.naive_bayes import MultinomialNB
        m = my_nb_fit(self.X[self.tr], self.y[self.tr], alpha=cfg.ALPHA)
        pred, S = my_nb_predict(m, self.X[self.te])
        lib = MultinomialNB(alpha=cfg.ALPHA).fit(self.X[self.tr], self.y[self.tr])
        np.testing.assert_array_equal(pred, lib.predict(self.X[self.te]))
        np.testing.assert_allclose(S, lib.predict_joint_log_proba(self.X[self.te]), atol=1e-10)
        np.testing.assert_allclose(m["log_lik"], lib.feature_log_prob_, atol=1e-12)

    def test_dense_and_sparse_agree(self):
        """Sparse CSR storage gives the same model and scores as a dense matrix."""
        from scipy import sparse as sp
        Xs = sp.csr_array(self.X)
        md, ms = my_nb_fit(self.X, self.y), my_nb_fit(Xs, self.y)
        np.testing.assert_array_equal(md["C"], ms["C"])
        S_dense, S_sparse = my_nb_predict(md, self.X)[1], my_nb_predict(ms, Xs)[1]
        np.testing.assert_allclose(S_dense, S_sparse, atol=1e-12)
        vocab = {"a": 0, "b": 1, "c": 2}
        texts = ["a b a", "c", "", "b b z"]
        dense, sparse = counts(texts, vocab), counts(texts, vocab, sparse=True).toarray()
        np.testing.assert_array_equal(dense, sparse)

    def test_simulation_reproduces_iteration2(self):
        """simulate_nb(seed 0) gives the Iteration 2 data: N = (3789, 1011), pi_hat_ham = 0.7894."""
        m = my_nb_fit(self.X[self.tr], self.y[self.tr])
        np.testing.assert_array_equal(m["N"], [3789, 1011])
        self.assertAlmostEqual(np.exp(m["log_prior"][0]), 0.789375, places=6)

    def test_mle_within_three_standard_errors(self):
        """Iteration 3 simulation test: every unsmoothed estimate is within 3 SE of the truth."""
        m = my_nb_fit(self.X[self.tr], self.y[self.tr], alpha=0.0)
        truth = np.vstack([self.theta[0], self.theta[1]])
        se = np.sqrt(truth * (1 - truth) / m["N"][:, None])
        self.assertTrue((np.abs(np.exp(m["log_lik"]) - truth) <= 3 * se).all())

    def test_pair_ratio_is_one_under_independence(self):
        """Proposition 1 (Iteration 3): with A1 true, the median pair ratio is close to 1."""
        X, y, _ = simulate_nb(n_docs=50_000)
        R, _, _ = my_pair_ratio_matrix(X, y, 0)
        self.assertAlmostEqual(np.nanmedian(R), 1.0, delta=0.03)

    def test_stratified_split(self):
        """The split is disjoint, covers every message and keeps the spam share (A4)."""
        y = np.r_[np.zeros(866, int), np.ones(134, int)]
        tr, te = stratified_split(y)
        self.assertEqual(len(np.intersect1d(tr, te)), 0)
        self.assertEqual(len(tr) + len(te), len(y))
        self.assertAlmostEqual(y[tr].mean(), y[te].mean(), delta=0.005)


class FinalReportAdditions(unittest.TestCase):
    """ROC/AUC (Q4) and calibration (Q5) functions against scikit-learn and hand values."""

    def setUp(self):
        rng = np.random.default_rng(cfg.SEED)
        self.y = rng.integers(0, 2, 400)
        # rounded scores create ties on purpose
        self.s = np.round(self.y * 1.5 + rng.normal(size=400), 1)

    def test_auc_hand_example(self):
        """AUC = P(s_spam > s_ham) + P(tie)/2: scores (1, 2, 2, 3), labels (0, 0, 1, 1) -> 7/8."""
        self.assertAlmostEqual(my_auc([1, 2, 2, 3], [0, 0, 1, 1]), 7 / 8, places=15)

    def test_auc_and_roc_match_sklearn(self):
        """AUC and ROC points equal sklearn's on tied scores."""
        from sklearn.metrics import roc_auc_score, roc_curve
        self.assertAlmostEqual(my_auc(self.s, self.y), roc_auc_score(self.y, self.s), places=12)
        fpr, tpr = my_roc_curve(self.s, self.y)
        f2, t2, _ = roc_curve(self.y, self.s, drop_intermediate=False)
        np.testing.assert_allclose(fpr, f2, atol=1e-15)
        np.testing.assert_allclose(tpr, t2, atol=1e-15)
        self.assertAlmostEqual(np.trapezoid(tpr, fpr), my_auc(self.s, self.y), places=12)

    def test_platt_recovers_known_parameters(self):
        """Platt scaling: labels drawn from sigma(0.4 s - 1) give (a, c) close to (0.4, -1)."""
        rng = np.random.default_rng(1)
        s = rng.normal(0, 4, 200_000)
        y = (rng.random(s.size) < my_sigmoid(0.4 * s - 1)).astype(int)
        a, c = my_platt(s, y)
        self.assertAlmostEqual(a, 0.4, delta=0.01)
        self.assertAlmostEqual(c, -1.0, delta=0.02)

    def test_calibration_metrics(self):
        """Brier, log loss and ECE on a small hand example."""
        p, y = np.array([0.9, 0.2, 0.6, 0.1]), np.array([1, 0, 0, 0])
        self.assertAlmostEqual(my_brier(p, y), (0.01 + 0.04 + 0.36 + 0.01) / 4, places=15)
        from sklearn.metrics import log_loss
        self.assertAlmostEqual(my_log_loss(p, y), log_loss(y, p), places=12)
        # bins: 0.9 -> |0.9-1|, 0.2 -> 0.2, 0.6 -> 0.6, 0.1 -> 0.1; each weight 1/4
        self.assertAlmostEqual(my_ece(p, y), (0.1 + 0.2 + 0.6 + 0.1) / 4, places=15)


if __name__ == "__main__":
    unittest.main()
