"""
sensitivity.py -- Sensitivity of the classifier to the smoothing pseudo-count alpha and to the
decision threshold t (Final Report, Section 5.4).

alpha is swept over a log grid on 20 stratified 80/20 splits; every other setting is the one in
config.py. For the threshold, P(spam|x) > t is the same as w^T x + b > log(t / (1 - t)), so we
count how many seed-0 test decisions change for each t.

Run from the repository root:   python src/sensitivity.py
Outputs: figures/sensitivity.png, figures/sensitivity.txt, docs/sensitivity_results.tex
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from load_data import load_sms, stratified_split
from methods import (my_auc, my_build_vocab, my_confusion_matrix, my_count_matrix, my_linear_rule,
                     my_log_loss, my_nb_fit, my_nb_predict, my_posterior, my_precision_recall,
                     my_tokenize)
from verify import TexResults

ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
THRESHOLDS = (0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99)
N_SPLITS = 20
log, res = [], TexResults()


def say(s=""):
    print(s)
    log.append(str(s))


df = load_sms()
texts, y = df["text"].tolist(), df["y"].to_numpy()
toks = [my_tokenize(t) for t in texts]
splits = [stratified_split(y, seed=s) for s in range(N_SPLITS)]
built = []
for tr, te in splits:                       # the count matrices do not depend on alpha
    vocab = my_build_vocab([toks[i] for i in tr])
    built.append((my_count_matrix([toks[i] for i in tr], vocab, sparse=True),
                  my_count_matrix([toks[i] for i in te], vocab, sparse=True), tr, te))

say(f"=== alpha sweep, {N_SPLITS} splits: mean precision, recall, F1, AUC, log loss ===")
rows, curves = [], []
for a in ALPHAS:
    out = []
    for X_tr, X_te, tr, te in built:
        m = my_nb_fit(X_tr, y[tr], alpha=a)
        pred, S = my_nb_predict(m, X_te)
        p, r = my_precision_recall(my_confusion_matrix(y[te], pred))
        w, b = my_linear_rule(m["log_lik"], m["log_prior"])
        out.append((p, r, 2 * p * r / (p + r), my_auc(np.asarray(X_te @ w).ravel() + b, y[te]),
                    my_log_loss(my_posterior(S)[:, 1], y[te])))
    o = np.array(out)
    mu, sd = o.mean(0), o.std(0, ddof=1)
    curves.append((mu, sd))
    say(f"  alpha {a:5.2f}: P {mu[0]:.3f}  R {mu[1]:.3f}  F1 {mu[2]:.3f} (sd {sd[2]:.3f})  "
        f"AUC {mu[3]:.4f}  log loss {mu[4]:.3f}")
    rows.append(f"{a:g} & {mu[0]:.3f} & {mu[1]:.3f} & {mu[2]:.3f} $\\pm$ {sd[2]:.3f} & "
                f"{mu[3]:.4f} & {mu[4]:.3f}")
res["sensAlphaRows"] = " \\\\\n".join(rows)
best = ALPHAS[int(np.argmax([c[0][2] for c in curves]))]
res["sensBestAlpha"] = f"{best:g}"
say(f"  alpha with the highest mean F1: {best}")
for a, (mu, _) in zip(ALPHAS, curves):
    key = {0.01: "A", 0.1: "B", 1.0: "C", 10.0: "D"}.get(a)
    if key:
        res[f"sensF{key}"] = f"{mu[2]:.3f}"
        res[f"sensP{key}"] = f"{mu[0]:.3f}"
        res[f"sensR{key}"] = f"{mu[1]:.3f}"
        res[f"sensLL{key}"] = f"{mu[4]:.3f}"

say("\n=== threshold t on the seed-0 split (alpha = 1) ===")
X_tr, X_te, tr, te = built[0]
m = my_nb_fit(X_tr, y[tr], alpha=cfg.ALPHA)
pred0, S = my_nb_predict(m, X_te)
post = my_posterior(S)[:, 1]
yt = y[te]
trows = []
for t in THRESHOLDS:
    pr = (post > t).astype(int)
    p, r = my_precision_recall(my_confusion_matrix(yt, pr))
    ch = int(np.sum(pr != pred0))
    say(f"  t = {t:4.2f} (log-odds > {np.log(t / (1 - t)):+.2f}): P {p:.3f}  R {r:.3f}  "
        f"decisions changed vs t = 0.5: {ch}")
    trows.append(f"{t:g} & {np.log(t / (1 - t)):+.2f} & {p:.3f} & {r:.3f} & {ch}")
mid = int(np.sum((post > 0.1) & (post < 0.9)))
res["sensThrRows"] = " \\\\\n".join(trows)
res["sensMid"] = str(mid)
res["sensMidPct"] = f"{100 * mid / len(te):.1f}"
say(f"  test posteriors strictly between 0.1 and 0.9: {mid} of {len(te)}")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
mu = np.array([c[0] for c in curves])
sd = np.array([c[1] for c in curves])
for k, lab, col in ((0, "precision", "tab:blue"), (1, "recall", "tab:red"), (2, "$F_1$", "k")):
    axes[0].errorbar(ALPHAS, mu[:, k], yerr=sd[:, k], marker="o", ms=4, capsize=2, color=col, label=lab)
axes[0].axvline(1.0, ls=":", color="gray")
axes[0].set_xscale("log")
axes[0].set_xlabel(r"smoothing pseudo-count $\alpha$ (log scale)")
axes[0].set_ylabel(f"mean over {N_SPLITS} splits ($\\pm$1 sd)")
axes[0].legend(fontsize=8)
axes[1].plot(ALPHAS, mu[:, 4], "o-", color="tab:purple")
axes[1].axvline(1.0, ls=":", color="gray")
axes[1].set_xscale("log")
axes[1].set_xlabel(r"smoothing pseudo-count $\alpha$ (log scale)")
axes[1].set_ylabel("test log loss (nats per message)")
plt.tight_layout()
plt.savefig(os.path.join(cfg.FIG_DIR, "sensitivity.png"), dpi=200)
plt.close()
with open(os.path.join(cfg.FIG_DIR, "sensitivity.txt"), "w") as f:
    f.write("\n".join(log) + "\n")
res.write(os.path.join(cfg.DOCS_DIR, "sensitivity_results.tex"), "src/sensitivity.py")
print("\nSaved figures/sensitivity.png, figures/sensitivity.txt, docs/sensitivity_results.tex")
