"""
report_questions.py -- Experiments for the five assigned Final Report questions (Team 8).

  Q1  preprocessing ablation: change one cleaning step at a time, 20 stratified splits
  Q2  log-probabilities vs multiplying probabilities: count underflows on the real test set
  Q3  words with the largest log-likelihood ratio log P(w|spam)/P(w|ham); dataset artifacts
  Q4  Naive Bayes vs logistic regression on the same count features: ROC, AUC, learning curve
  Q5  calibration of the posterior: Platt scaling and isotonic regression, reliability diagrams

Naive Bayes, ROC/AUC, Platt scaling and every metric are the from-scratch functions in
methods.py. scikit-learn supplies only the comparison model (LogisticRegression), the
isotonic fit (IsotonicRegression, pool-adjacent-violators) and the stop-word list, and is
used to check our AUC.

Run from the repository root:   python src/report_questions.py
Outputs: figures/q*.png, figures/report_questions.txt, docs/questions_results.tex
"""
import os
import re
import time

import matplotlib
import numpy as np
from scipy import sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config as cfg
from load_data import load_sms, stratified_split
from methods import (my_auc, my_brier, my_build_vocab, my_confusion_matrix, my_count_matrix,
                     my_ece, my_linear_rule, my_log_loss, my_nb_fit, my_nb_predict, my_platt,
                     my_posterior, my_precision_recall, my_roc_curve, my_sigmoid, my_tokenize,
                     my_wilson)
from verify import TexResults, reliability

FIG, DOCS = cfg.FIG_DIR, cfg.DOCS_DIR
os.makedirs(FIG, exist_ok=True)
log = []
res = TexResults()


def say(s=""):
    print(s)
    log.append(str(s))


def tex_int(n):
    return f"{int(n):,}".replace(",", "{,}")


def f1_of(cm):
    p, r = my_precision_recall(cm)
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def lr_matrix(X):
    """CSR copy with 32-bit indices: scikit-learn's liblinear solver accepts only those."""
    X = sp.csr_matrix(X, dtype=np.float64)
    X.indices = X.indices.astype(np.int32)
    X.indptr = X.indptr.astype(np.int32)
    return X


def nb_log_odds(model, X):
    """s = w^T x + b, the Naive Bayes log-odds of spam (Section 4 linear rule)."""
    w, b = my_linear_rule(model["log_lik"], model["log_prior"])
    return np.asarray(X @ w).ravel() + b


# ---------------------------------------------------------------------------------------
# Tokenizer variants for Q1. Each one changes ONE step of the baseline pipeline.
# ---------------------------------------------------------------------------------------
_WS = re.compile(r"\S+")
_DIGIT = re.compile(r"\d")
_NUM = re.compile(r"\d+")
STOP = frozenset(ENGLISH_STOP_WORDS)


def light_stem(tok):
    """Light suffix stemmer: Harman's S-stemmer plus -ing / -ed / -ly removal.
    e.g. winners -> winner, calling -> call, called -> call, prizes -> prize."""
    if len(tok) > 4 and tok.endswith("ies") and not tok.endswith(("eies", "aies")):
        tok = tok[:-3] + "y"
    elif len(tok) > 3 and tok.endswith("es") and not tok.endswith(("aes", "ees", "oes")):
        tok = tok[:-1]
    elif len(tok) > 3 and tok.endswith("s") and not tok.endswith(("us", "ss")):
        tok = tok[:-1]
    for suf in ("ing", "ed", "ly"):
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            tok = tok[:-len(suf)]
            if len(tok) > 2 and tok[-1] == tok[-2] and tok[-1] not in "lsz":
                tok = tok[:-1]          # running -> runn -> run
            break
    return tok


def add_bigrams(toks):
    return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]


VARIANTS = [
    # key,        label in the table,                              tokenizer
    ("base",    "Baseline (ours): lower-case, split on non-alphanumerics", my_tokenize),
    ("nolower", "No lower-casing",                       lambda t: re.sub(
                                                             r"[^A-Za-z0-9]+", " ",
                                                             re.sub(r"['’]", "", t)).split()),
    ("ws",      "Whitespace split (punctuation kept)",   lambda t: _WS.findall(t.lower())),
    ("stop",    "Remove stop words (318-word list)",     lambda t: [w for w in my_tokenize(t)
                                                                    if w not in STOP]),
    ("stem",    "Light stemming",                        lambda t: [light_stem(w)
                                                                    for w in my_tokenize(t)]),
    ("bigram",  "Unigrams + bigrams",                    lambda t: add_bigrams(my_tokenize(t))),
    ("num",     "Every number $\\to$ one token \\texttt{\\_num\\_}",
                                                         lambda t: [_NUM.sub("_num_", w) if
                                                                    _DIGIT.search(w) else w
                                                                    for w in my_tokenize(t)]),
    ("nodigit", "Drop every token that contains a digit", lambda t: [w for w in my_tokenize(t)
                                                                     if not _DIGIT.search(w)]),
]


def evaluate(toks, y, train, test, alpha=cfg.ALPHA):
    """Fit NB on train, return (cm, log-odds on test, |V|, model, X_tr, X_te, vocab)."""
    vocab = my_build_vocab([toks[i] for i in train])
    X_tr = my_count_matrix([toks[i] for i in train], vocab, sparse=True)
    X_te = my_count_matrix([toks[i] for i in test], vocab, sparse=True)
    model = my_nb_fit(X_tr, y[train], alpha=alpha)
    pred, S = my_nb_predict(model, X_te)
    return dict(cm=my_confusion_matrix(y[test], pred), s=nb_log_odds(model, X_te),
                V=len(vocab), model=model, X_tr=X_tr, X_te=X_te, vocab=vocab, S=S, pred=pred)


df = load_sms()
texts = df["text"].tolist()
y = df["y"].to_numpy()
train0, test0 = stratified_split(y, seed=cfg.SEED)
yt = y[test0]
say(f"=== Final report questions: {len(df)} messages ({y.sum()} spam); "
    f"seed-{cfg.SEED} split train {len(train0)}, test {len(test0)} ===")

# =======================================================================================
# Q1. Preprocessing ablation
# =======================================================================================
N_SPLITS = 20
say(f"\n=== Q1: preprocessing ablation, one step changed at a time, "
    f"{N_SPLITS} stratified 80/20 splits (seeds 0..{N_SPLITS - 1}) ===")
splits = [stratified_split(y, seed=s) for s in range(N_SPLITS)]
abl = {}
for key, label, tok in VARIANTS:
    toks = [tok(t) for t in texts]
    rows = []
    for tr, te in splits:
        E = evaluate(toks, y, tr, te)
        p, r = my_precision_recall(E["cm"])
        rows.append((p, r, f1_of(E["cm"]), my_auc(E["s"], y[te]), E["V"],
                     int(E["cm"][0, 1] + E["cm"][1, 0])))
    abl[key] = np.array(rows)
    m = abl[key].mean(axis=0)
    say(f"  {key:8s} |V|={m[4]:7.0f}  P={m[0]:.4f}  R={m[1]:.4f}  F1={m[2]:.4f} "
        f"(sd {abl[key][:, 2].std(ddof=1):.4f})  AUC={m[3]:.4f}  errors/split={m[5]:.1f}")

base = abl["base"]
tab = []
for key, label, _ in VARIANTS:
    A = abl[key]
    d = A[:, 2] - base[:, 2]                         # paired difference in F1, per split
    se = d.std(ddof=1) / np.sqrt(N_SPLITS) if key != "base" else 0.0
    better = int(np.sum(d > 1e-12))
    worse = int(np.sum(d < -1e-12))
    m = A.mean(axis=0)
    if key != "base":
        say(f"  {key:8s} dF1 = {d.mean():+.4f} (paired SE {se:.4f}); better on {better}, "
            f"worse on {worse} of {N_SPLITS} splits")
    res[f"abl{key.capitalize()}F"] = f"{m[2]:.3f}"
    res[f"abl{key.capitalize()}D"] = f"{d.mean():+.3f}" if key != "base" else "--"
    sign = "" if key == "base" else f"${d.mean():+.3f} \\pm {se:.3f}$"
    wl = "--" if key == "base" else f"{better}/{worse}"
    tab.append(f"{label} & {tex_int(m[4])} & {m[0]:.3f} & {m[1]:.3f} & "
               f"{m[2]:.3f} & {sign if sign else '--'} & {wl} & {m[3]:.3f}")
res["ablRows"] = " \\\\\n".join(tab)
res["ablSplits"] = str(N_SPLITS)
res["ablBaseF"] = f"{base[:, 2].mean():.3f}"
res["ablBaseSd"] = f"{base[:, 2].std(ddof=1):.3f}"
dmeans = {k: (abl[k][:, 2] - base[:, 2]).mean() for k, _, _ in VARIANTS if k != "base"}
biggest = max(dmeans, key=lambda k: abs(dmeans[k]))
say(f"  largest |dF1|: {biggest} ({dmeans[biggest]:+.4f})")
res["ablBiggest"] = biggest
for k, v in dmeans.items():
    res[f"abl{k.capitalize()}Abs"] = f"{abs(v):.3f}"
    res[f"abl{k.capitalize()}Rec"] = f"{abl[k][:, 1].mean():.3f}"
    res[f"abl{k.capitalize()}Prec"] = f"{abl[k][:, 0].mean():.3f}"
    res[f"abl{k.capitalize()}Auc"] = f"{abl[k][:, 3].mean():.3f}"
res["ablBaseRec"] = f"{base[:, 1].mean():.3f}"
res["ablBasePrec"] = f"{base[:, 0].mean():.3f}"
res["ablBaseAuc"] = f"{base[:, 3].mean():.3f}"

# Figure: paired F1 differences per variant
fig, ax = plt.subplots(figsize=(7, 3.6))
keys = [k for k, _, _ in VARIANTS if k != "base"]
D = [abl[k][:, 2] - base[:, 2] for k in keys]
ax.axhline(0, color="gray", lw=1)
ax.boxplot(D, tick_labels=keys, widths=0.5)
for i, d in enumerate(D, start=1):
    ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)),
               d, s=10, alpha=0.6, color="tab:red")
ax.set_ylabel(r"$F_1$(variant) $-$ $F_1$(baseline)")
ax.set_xlabel("pre-processing variant (one step changed)")
ax.set_title(f"Paired change in $F_1$ over {N_SPLITS} splits")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "q1_ablation.png"), dpi=200)
plt.close()

# =======================================================================================
# Q2. Log-probabilities vs multiplying probabilities
# =======================================================================================
say("\n=== Q2: underflow when the probabilities are multiplied directly ===")
toks0 = [my_tokenize(t) for t in texts]
E0 = evaluate(toks0, y, train0, test0)
m0, vocab0 = E0["model"], E0["vocab"]
theta = np.exp(m0["log_lik"])
prior = np.exp(m0["log_prior"])


def direct_products(dtype):
    """pi_c * prod_w theta_{w|c}^{x_w} by repeated multiplication, in the given float type."""
    out = np.zeros((len(test0), 2), dtype=dtype)
    th = theta.astype(dtype)
    for k, i in enumerate(test0):
        for c in (0, 1):
            p = dtype(prior[c])
            for tok in toks0[i]:
                j = vocab0.get(tok)
                if j is not None:
                    p = dtype(p * th[c, j])
            out[k, c] = p
    return out


S0 = E0["S"]
log10_joint = S0 / np.log(10)                       # exact, from the log-domain scores
L_te = np.array([sum(t in vocab0 for t in toks0[i]) for i in test0])
q2 = {}
for name, dtype in (("64", np.float64), ("32", np.float32)):
    P = direct_products(dtype)
    both0 = (P[:, 0] == 0) & (P[:, 1] == 0)
    any0 = (P[:, 0] == 0) | (P[:, 1] == 0)
    pred_direct = np.argmax(P, axis=1)              # a [0, 0] row ties, argmax returns 0 = ham
    with np.errstate(invalid="ignore", divide="ignore"):
        post_direct = P[:, 1] / P.sum(axis=1)       # 0/0 = nan when both underflow
    cm_d = my_confusion_matrix(yt, pred_direct)
    pd_, rd_ = my_precision_recall(cm_d)
    acc_d = np.mean(pred_direct == yt)
    changed = int(np.sum(pred_direct != E0["pred"]))
    q2[name] = dict(both=int(both0.sum()), any=int(any0.sum()), acc=acc_d, rec=rd_,
                    changed=changed, nan=int(np.isnan(post_direct).sum()),
                    spamlost=int(np.sum(both0 & (yt == 1))))
    say(f"  float{name}: messages with BOTH products = 0: {both0.sum()}, with at least one = 0: "
        f"{any0.sum()}; predictions that differ from the log-domain rule: {changed}; "
        f"undefined posteriors (0/0): {np.isnan(post_direct).sum()}; accuracy {acc_d:.4f}, "
        f"recall {rd_:.4f}")
    for k, v in q2[name].items():
        res[f"qTwo{k.capitalize()}F{'SixFour' if name == '64' else 'ThreeTwo'}"] = (
            f"{v:.3f}" if isinstance(v, float) else str(v))
acc_log = np.mean(E0["pred"] == yt)
res["qTwoAccLog"] = f"{acc_log:.3f}"
res["qTwoRecLog"] = f"{my_precision_recall(E0['cm'])[1]:.3f}"
res["qTwoMinLogTen"] = f"{log10_joint.min():.1f}"
res["qTwoMaxL"] = str(int(L_te.max()))
k_min = np.argmin(log10_joint.max(axis=1))
res["qTwoMinRowLogTen"] = f"{log10_joint.max(axis=1).min():.1f}"
res["qTwoMinRowL"] = str(int(L_te[k_min]))
# average log10 theta of a token in the test set, and the length at which float64 underflows
mean_log10 = (log10_joint.max(axis=1) - m0["log_prior"].max() / np.log(10)).sum() / L_te.sum()
res["qTwoMeanLogTen"] = f"{mean_log10:.2f}"
res["qTwoLSixFour"] = str(int(np.ceil(-323.3 / mean_log10)))
res["qTwoLThreeTwo"] = str(int(np.ceil(-44.85 / mean_log10)))
say(f"  log-domain: smallest log10 P(x, c) = {log10_joint.min():.1f}; longest test message "
    f"{L_te.max()} in-vocabulary tokens; mean log10 theta per token = {mean_log10:.2f}, so "
    f"float64 underflows after ~{-323.3 / mean_log10:.0f} tokens, float32 after "
    f"~{-44.85 / mean_log10:.0f}")
# Longer documents: concatenate k random test messages (an "e-mail" of k SMS)
rng = np.random.default_rng(cfg.SEED)
cat_rows = []
for k in (1, 2, 5, 10, 20):
    n_rep = 300
    agree64 = []
    for _ in range(n_rep):
        c = rng.integers(0, 2)
        pool = test0[yt == c]
        pick = rng.choice(pool, size=k, replace=False)
        toks = [t for i in pick for t in toks0[i]]
        x = my_count_matrix([toks], vocab0)
        S = my_nb_predict(m0, x)[1][0]
        P = np.array([prior[cc] * np.prod(theta[cc] ** x[0].astype(float))
                      for cc in (0, 1)])
        agree64.append((np.argmax(P) == np.argmax(S), P.max() == 0, int(x.sum())))
    a = np.array(agree64)
    cat_rows.append((k, a[:, 2].mean(), a[:, 1].mean(), a[:, 0].mean()))
    say(f"  {k:2d} messages joined: mean {a[:, 2].mean():6.1f} tokens; both products 0 in "
        f"{a[:, 1].mean():.1%}; direct product agrees with log rule in {a[:, 0].mean():.1%}")
res["qTwoCatRows"] = " \\\\\n".join(
    f"{k} & {L:.0f} & {100 * z:.1f}\\% & {100 * ag:.1f}\\%" for k, L, z, ag in cat_rows)

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for c, col, lab in ((0, "tab:blue", "ham"), (1, "tab:red", "spam")):
    msk = yt == c
    ax.scatter(L_te[msk], log10_joint[msk].max(axis=1), s=8, alpha=0.5, color=col, label=lab)
xx = np.linspace(0, max(L_te.max(), 400), 50)
ax.axhline(np.log10(np.finfo(np.float32).tiny * 2.0**-23), ls="--", color="tab:orange",
           label="float32 smallest positive ($10^{-44.9}$)")
ax.axhline(-323.3, ls="--", color="k", label="float64 smallest positive ($10^{-323.3}$)")
ax.plot(xx, mean_log10 * xx, color="gray", lw=1, label="mean slope")
ax.set_xlim(0, max(L_te.max() * 1.05, 10))
ax.set_ylim(min(-340, log10_joint.min() - 10), 5)
ax.set_xlabel("in-vocabulary tokens $L$ in the test message")
ax.set_ylabel(r"$\log_{10}\max_c\, \pi_c\prod_w\theta_{w|c}^{x_w}$")
ax.legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "q2_underflow.png"), dpi=200)
plt.close()

# =======================================================================================
# Q3. Largest log-likelihood ratios
# =======================================================================================
say("\n=== Q3: log-likelihood ratio  LLR(w) = log P(w|spam) - log P(w|ham) ===")
w, b = my_linear_rule(m0["log_lik"], m0["log_prior"])
inv = {j: t for t, j in vocab0.items()}
C = m0["C"]
tot = C.sum(axis=0)
order = np.argsort(-w, kind="stable")   # tied LLRs keep vocabulary (alphabetical) order on every machine


def category(tok):
    if tok in {"cs", "t", "c", "ts", "lt", "gt", "amp"}:
        return "tokenizer fragment"
    if tok.isdigit() and len(tok) >= 5:
        return "short code / phone number"
    if _DIGIT.search(tok):
        return "price / number"
    if tok in {"uk", "nokia", "mobile", "ringtone", "ringtones", "tone", "tones", "txt",
               "sms", "mob", "msg", "mins", "reply", "rply", "stop", "end", "optout", "landline",
               "camera", "video", "vouchers", "voucher", "network", "www", "com", "co", "http"}:
        return "UK SMS-marketing era"
    return "general spam word"


def top_rows(min_count, k=20):
    out = []
    for j in order:
        if tot[j] >= min_count:
            out.append((inv[j], w[j], int(C[1, j]), int(C[0, j]), category(inv[j])))
        if len(out) == k:
            break
    return out


top10 = top_rows(cfg.MIN_COUNT_TOP_WORDS)
top_any = top_rows(1, 10)
for t, v, ns, nh, cat in top10:
    say(f"  {t:12s} LLR {v:5.2f}   n_spam {ns:4d}  n_ham {nh:3d}   [{cat}]")
say("  without the count filter: " + ", ".join(f"{t} {v:.2f} ({ns}/{nh})"
                                               for t, v, ns, nh, _ in top_any))
res["qThreeRows"] = " \\\\\n".join(
    f"{r + 1} & \\texttt{{{t}}} & {v:.2f} & {ns} & {nh} & {cat}"
    for r, (t, v, ns, nh, cat) in enumerate(top10))
res["qThreeAnyRows"] = ", ".join(f"\\texttt{{{t}}} ({v:.2f}; {ns}/{nh})"
                                 for t, v, ns, nh, _ in top_any[:6])
n_digit_top = sum(_DIGIT.search(t) is not None for t, *_ in top10)
n_uk_top = sum(c == "UK SMS-marketing era" for *_, c in top10)
res["qThreeDigitTop"] = str(n_digit_top)
res["qThreeUKTop"] = str(n_uk_top)
res["qThreeMaxAnyLLR"] = f"{top_any[0][1]:.2f}"
res["qThreeMaxLLR"] = f"{top10[0][1]:.2f}"
res["qThreeMaxWord"] = f"\\texttt{{{top10[0][0]}}}"
res["qThreeMinLLR"] = f"{w[np.argsort(w)][0]:.2f}"
# How much of the spam signal sits in digit tokens?
has_digit = np.array([any(_DIGIT.search(t) for t in toks0[i]) for i in range(len(texts))])
res["qThreeDigitSpam"] = f"{100 * has_digit[y == 1].mean():.1f}"
res["qThreeDigitHam"] = f"{100 * has_digit[y == 0].mean():.1f}"
say(f"  messages containing a digit token: spam {has_digit[y == 1].mean():.3f}, "
    f"ham {has_digit[y == 0].mean():.3f}")
# Share of total positive log-odds mass carried by digit tokens in spam test messages
Xs = E0["X_te"][yt == 1]
contrib = Xs.multiply(np.maximum(w, 0)[None, :]) if hasattr(Xs, "multiply") else Xs * np.maximum(w, 0)
contrib = np.asarray(contrib.sum(axis=0)).ravel()
dig_cols = np.array([_DIGIT.search(inv[j]) is not None for j in range(len(inv))])
share_digit = contrib[dig_cols].sum() / contrib.sum()
res["qThreeDigitMass"] = f"{100 * share_digit:.1f}"
say(f"  share of positive spam evidence (sum of x_w max(w,0)) from digit tokens: {share_digit:.3f}")
# Stability of the top list across the 20 splits
top_sets = []
for tr, te in splits[:N_SPLITS]:
    E = evaluate(toks0, y, tr, te)
    ww, _ = my_linear_rule(E["model"]["log_lik"], E["model"]["log_prior"])
    inv_s = {j: t for t, j in E["vocab"].items()}
    ok = E["model"]["C"].sum(axis=0) >= cfg.MIN_COUNT_TOP_WORDS
    top_sets.append([inv_s[j] for j in np.argsort(-ww, kind="stable") if ok[j]][:20])
seed_top = {t for t, *_ in top10}
stab = np.mean([len(seed_top & set(s)) / 20 for s in top_sets[1:]])
res["qThreeStab"] = f"{100 * stab:.0f}"
say(f"  mean overlap of the seed-0 top 20 with the top 20 of the other splits: {stab:.2f}")

fig, ax = plt.subplots(figsize=(6.4, 4.6))
lab_cols = {"general spam word": "tab:red", "UK SMS-marketing era": "tab:purple",
            "tokenizer fragment": "tab:gray",
            "price / number": "tab:orange", "short code / phone number": "tab:brown"}
rows_plot = top10[::-1]
ax.barh([t for t, *_ in rows_plot], [v for _, v, *_ in rows_plot],
        color=[lab_cols[c] for *_, c in rows_plot])
from matplotlib.patches import Patch
used = {c for *_, c in rows_plot}
ax.legend(handles=[Patch(color=col, label=cat) for cat, col in lab_cols.items() if cat in used],
          fontsize=7, loc="lower right", framealpha=0.95)
ax.set_xlim(0, 7.2)
ax.set_xlabel(r"$\log P(w\mid\mathrm{spam}) - \log P(w\mid\mathrm{ham})$ (nats)")
ax.set_title(f"Top 20 spam words (count $\\geq$ {cfg.MIN_COUNT_TOP_WORDS} in training)")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "q3_top_llr.png"), dpi=200)
plt.close()

# =======================================================================================
# Q4. Naive Bayes vs logistic regression: ROC, AUC, learning curve
# =======================================================================================
say("\n=== Q4: Naive Bayes vs logistic regression on the same count features ===")
X_tr0, X_te0 = E0["X_tr"], E0["X_te"]
# choose C for logistic regression by 5-fold CV (AUC) on the full training set only
Cs = (0.01, 0.1, 1.0, 10.0, 100.0)
ytr0 = y[train0]
folds = np.random.default_rng(cfg.SEED).permutation(len(train0)) % 5
cv_auc = []
for Cr in Cs:
    aucs = []
    for f in range(5):
        a_, b_ = folds != f, folds == f
        lr = LogisticRegression(C=Cr, max_iter=5000, solver="liblinear")
        lr.fit(lr_matrix(X_tr0[a_]), ytr0[a_])
        aucs.append(my_auc(lr.decision_function(lr_matrix(X_tr0[b_])), ytr0[b_]))
    cv_auc.append(np.mean(aucs))
    say(f"  LR 5-fold CV AUC, C = {Cr:6.2f}: {np.mean(aucs):.4f}")
C_best = Cs[int(np.argmax(cv_auc))]
res["qFourC"] = f"{C_best:g}"
t0 = time.perf_counter()
lr = LogisticRegression(C=C_best, max_iter=5000, solver="liblinear").fit(lr_matrix(X_tr0), ytr0)
t_lr = time.perf_counter() - t0
t0 = time.perf_counter()
_ = my_nb_fit(X_tr0, ytr0)
t_nb = time.perf_counter() - t0
s_lr = lr.decision_function(lr_matrix(X_te0))
s_nb = E0["s"]
auc_nb, auc_lr = my_auc(s_nb, yt), my_auc(s_lr, yt)
chk = max(abs(auc_nb - roc_auc_score(yt, s_nb)), abs(auc_lr - roc_auc_score(yt, s_lr)))
cm_lr = my_confusion_matrix(yt, (s_lr > 0).astype(int))
p_lr, r_lr = my_precision_recall(cm_lr)
p_nb, r_nb = my_precision_recall(E0["cm"])
say(f"  test AUC: NB {auc_nb:.4f}, LR {auc_lr:.4f} (C = {C_best}); "
    f"|our AUC - sklearn| = {chk:.1e}")
say(f"  at threshold 0.5: NB P {p_nb:.3f} R {r_nb:.3f} F1 {f1_of(E0['cm']):.3f};  "
    f"LR P {p_lr:.3f} R {r_lr:.3f} F1 {f1_of(cm_lr):.3f};  LR CM {cm_lr.tolist()}")
say(f"  fit time on {len(train0)} messages: NB {1000 * t_nb:.1f} ms, LR {1000 * t_lr:.1f} ms")
# bootstrap CI of the AUC difference on the test set
rng = np.random.default_rng(cfg.SEED)
diffs = []
for _ in range(1000):
    bi = rng.integers(0, len(yt), len(yt))
    if 0 < yt[bi].sum() < len(bi):
        diffs.append(my_auc(s_nb[bi], yt[bi]) - my_auc(s_lr[bi], yt[bi]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
say(f"  AUC(NB) - AUC(LR) = {auc_nb - auc_lr:+.4f}, bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}]")
res.items.update({
    "qFourAucNB": f"{auc_nb:.4f}", "qFourAucLR": f"{auc_lr:.4f}",
    "qFourAucDiff": f"{auc_nb - auc_lr:+.4f}", "qFourAucCI": f"[{lo:+.4f}, {hi:+.4f}]",
    "qFourAucChk": f"{chk:.0e}".replace("e-", "\\times10^{-").replace("e+", "\\times10^{") + "}"
    if chk > 0 else "0",
    "qFourPrecLR": f"{p_lr:.3f}", "qFourRecLR": f"{r_lr:.3f}", "qFourFLR": f"{f1_of(cm_lr):.3f}",
    "qFourFNB": f"{f1_of(E0['cm']):.3f}", "qFourTNB": f"{1000 * t_nb:.0f}",
    "qFourTLR": f"{1000 * t_lr:.0f}",
    "qFourFPLR": str(int(cm_lr[0, 1])), "qFourFNLR": str(int(cm_lr[1, 0])),
})
fpr_nb, tpr_nb = my_roc_curve(s_nb, yt)
fpr_lr, tpr_lr = my_roc_curve(s_lr, yt)

# learning curve
SIZES = (20, 50, 100, 200, 500, 1000, 2000, len(train0))
REPS = 30
say(f"  learning curve: {REPS} stratified training subsamples per size, fixed test set")
lc = {"nb": [], "lr": [], "nbf": [], "lrf": []}
rng = np.random.default_rng(cfg.SEED)
tr_spam, tr_ham = train0[ytr0 == 1], train0[ytr0 == 0]
for n in SIZES:
    reps = 1 if n == len(train0) else REPS
    a_nb, a_lr, f_nb, f_lr = [], [], [], []
    for _ in range(reps):
        if n == len(train0):
            sub = train0
        else:
            k1 = max(1, int(round(n * ytr0.mean())))
            sub = np.r_[rng.choice(tr_spam, k1, replace=False),
                        rng.choice(tr_ham, n - k1, replace=False)]
        E = evaluate(toks0, y, sub, test0)
        lr_s = LogisticRegression(C=C_best, max_iter=5000, solver="liblinear")
        lr_s.fit(lr_matrix(E["X_tr"]), y[sub])
        sl = lr_s.decision_function(lr_matrix(E["X_te"]))
        a_nb.append(my_auc(E["s"], yt))
        a_lr.append(my_auc(sl, yt))
        f_nb.append(f1_of(E["cm"]))
        f_lr.append(f1_of(my_confusion_matrix(yt, (sl > 0).astype(int))))
    for key, arr in (("nb", a_nb), ("lr", a_lr), ("nbf", f_nb), ("lrf", f_lr)):
        lc[key].append((np.mean(arr), np.std(arr, ddof=1) if len(arr) > 1 else 0.0))
    wins = np.mean(np.array(a_nb) > np.array(a_lr))
    say(f"    n = {n:5d}: AUC NB {np.mean(a_nb):.4f} +- {lc['nb'][-1][1]:.4f}, "
        f"LR {np.mean(a_lr):.4f} +- {lc['lr'][-1][1]:.4f};  F1 NB {np.mean(f_nb):.3f}, "
        f"LR {np.mean(f_lr):.3f};  NB AUC higher in {wins:.0%} of repeats")
    lc.setdefault("wins", []).append(wins)
res["qFourLCRows"] = " \\\\\n".join(
    f"{tex_int(n)} & {lc['nb'][i][0]:.3f} $\\pm$ {lc['nb'][i][1]:.3f} & "
    f"{lc['lr'][i][0]:.3f} $\\pm$ {lc['lr'][i][1]:.3f} & {lc['nbf'][i][0]:.3f} & "
    f"{lc['lrf'][i][0]:.3f} & {100 * lc['wins'][i]:.0f}\\%"
    for i, n in enumerate(SIZES))
res["qFourReps"] = str(REPS)
nb_auc_arr = np.array([v[0] for v in lc["nb"]])
lr_auc_arr = np.array([v[0] for v in lc["lr"]])
cross = [n for n, a1, a2 in zip(SIZES, nb_auc_arr, lr_auc_arr) if a2 > a1]
res["qFourCross"] = tex_int(cross[0]) if cross else "none"
say(f"  first training size where LR's mean AUC exceeds NB's: {cross[0] if cross else 'none'}")
for i, n in enumerate(SIZES[:3]):
    res[f"qFourAucNB{['A', 'B', 'C'][i]}"] = f"{nb_auc_arr[i]:.3f}"
    res[f"qFourAucLR{['A', 'B', 'C'][i]}"] = f"{lr_auc_arr[i]:.3f}"

fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
axes[0].plot(fpr_nb, tpr_nb, color="tab:red", label=f"Naive Bayes (AUC {auc_nb:.3f})")
axes[0].plot(fpr_lr, tpr_lr, color="tab:blue", label=f"Logistic regr. (AUC {auc_lr:.3f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
axes[0].set_xlabel("false positive rate (ham flagged as spam)")
axes[0].set_ylabel("true positive rate (spam recall)")
axes[0].set_title("ROC, full training set")
axes[0].legend(loc="lower right", fontsize=8)
ins = axes[0].inset_axes([0.42, 0.32, 0.5, 0.38])
ins.plot(fpr_nb, tpr_nb, color="tab:red")
ins.plot(fpr_lr, tpr_lr, color="tab:blue")
ins.set_xlim(0, 0.1)
ins.set_ylim(0.8, 1.0)
ins.tick_params(labelsize=6)
ins.set_title("zoom: FPR $\\leq$ 0.1", fontsize=7)
for key, col, lab in (("nb", "tab:red", "Naive Bayes"), ("lr", "tab:blue", "Logistic regr.")):
    mu = np.array([v[0] for v in lc[key]])
    sd = np.array([v[1] for v in lc[key]])
    axes[1].plot(SIZES, mu, "o-", color=col, label=lab, ms=4)
    axes[1].fill_between(SIZES, mu - sd, mu + sd, color=col, alpha=0.15)
axes[1].set_xscale("log")
axes[1].set_xlabel("training messages $n$ (log scale)")
axes[1].set_ylabel("test AUC (mean $\\pm$ 1 sd)")
axes[1].set_title(f"Learning curve, {REPS} subsamples per $n$")
axes[1].legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "q4_roc_learning_curve.png"), dpi=200)
plt.close()

# =======================================================================================
# Q5. Calibration: Platt scaling and isotonic regression
# =======================================================================================
say("\n=== Q5: calibration of P(spam | x) ===")
# Out-of-fold NB log-odds on the training set (5 folds, vocabulary rebuilt in each fold),
# so the calibrator never sees scores of messages the NB model was trained on.
oof = np.zeros(len(train0))
for f in range(5):
    fit_idx, cal_idx = train0[folds != f], train0[folds == f]
    E = evaluate(toks0, y, fit_idx, cal_idx)
    oof[folds == f] = E["s"]
a_pl, c_pl = my_platt(oof, ytr0)
iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, ytr0)
say(f"  Platt on out-of-fold log-odds: P(spam) = sigma({a_pl:.3f} s + {c_pl:.3f})")
p_raw = my_sigmoid(s_nb)                                   # = my_posterior(S)[:, 1]
assert np.allclose(p_raw, my_posterior(E0["S"])[:, 1], atol=1e-9)
p_pl = my_sigmoid(a_pl * s_nb + c_pl)
p_iso = iso.predict(s_nb)
lr_prob = my_sigmoid(s_lr)
cal = {}
rng = np.random.default_rng(cfg.SEED)
boot_idx = [rng.integers(0, len(yt), len(yt)) for _ in range(1000)]
for name, p in (("raw", p_raw), ("platt", p_pl), ("iso", p_iso), ("lr", lr_prob)):
    ece, bri, ll = my_ece(p, yt), my_brier(p, yt), my_log_loss(p, yt)
    eb = np.array([[my_ece(p[bi], yt[bi]), my_brier(p[bi], yt[bi]), my_log_loss(p[bi], yt[bi])]
                   for bi in boot_idx])
    ci = np.percentile(eb, [2.5, 97.5], axis=0)
    cal[name] = dict(ece=ece, brier=bri, ll=ll, ci=ci, auc=my_auc(p, yt),
                     acc=np.mean((p > 0.5) == yt),
                     extreme=np.mean((p > cfg.EXTREME_POSTERIOR) | (p < 1 - cfg.EXTREME_POSTERIOR)),
                     maxconf_wrong=np.max(np.where((p > 0.5) != yt, np.maximum(p, 1 - p), 0)))
    say(f"  {name:5s}: ECE {ece:.4f} [{ci[0, 0]:.4f}, {ci[1, 0]:.4f}]  Brier {bri:.4f} "
        f"[{ci[0, 1]:.4f}, {ci[1, 1]:.4f}]  log loss {ll:.4f} [{ci[0, 2]:.4f}, {ci[1, 2]:.4f}]  "
        f"AUC {cal[name]['auc']:.4f}  acc {cal[name]['acc']:.4f}  "
        f"extreme {cal[name]['extreme']:.3f}  most confident error {cal[name]['maxconf_wrong']:.4f}")
# paired bootstrap of the improvement in log loss and ECE
for name in ("platt", "iso"):
    d_ll = np.array([my_log_loss(p_raw[bi], yt[bi]) - my_log_loss((p_pl if name == "platt" else p_iso)[bi], yt[bi])
                     for bi in boot_idx])
    d_ece = np.array([my_ece(p_raw[bi], yt[bi]) - my_ece((p_pl if name == "platt" else p_iso)[bi], yt[bi])
                      for bi in boot_idx])
    cal[name]["dll"] = (d_ll.mean(), *np.percentile(d_ll, [2.5, 97.5]))
    cal[name]["dece"] = (d_ece.mean(), *np.percentile(d_ece, [2.5, 97.5]))
    say(f"  raw - {name}: log loss improvement {d_ll.mean():+.4f} "
        f"[{cal[name]['dll'][1]:+.4f}, {cal[name]['dll'][2]:+.4f}], ECE improvement "
        f"{d_ece.mean():+.4f} [{cal[name]['dece'][1]:+.4f}, {cal[name]['dece'][2]:+.4f}]")
names = {"raw": "Naive Bayes, raw", "platt": "NB + Platt scaling",
         "iso": "NB + isotonic regression", "lr": "Logistic regression (reference)"}
res["qFiveRows"] = " \\\\\n".join(
    f"{names[k]} & {v['ece']:.4f} & {v['brier']:.4f} & {v['ll']:.4f} & {v['auc']:.4f} & "
    f"{100 * v['extreme']:.1f}\\%" for k, v in cal.items())
res["qFivePlattA"] = f"{a_pl:.3f}"
res["qFivePlattC"] = f"{c_pl:.3f}"
res["qFivePlattInv"] = f"{1 / a_pl:.1f}"
for k in ("raw", "platt", "iso"):
    K = k.capitalize()
    res[f"qFiveEce{K}"] = f"{cal[k]['ece']:.4f}"
    res[f"qFiveLL{K}"] = f"{cal[k]['ll']:.4f}"
    res[f"qFiveBrier{K}"] = f"{cal[k]['brier']:.4f}"
    res[f"qFiveExt{K}"] = f"{100 * cal[k]['extreme']:.1f}"
    res[f"qFiveMaxWrong{K}"] = f"{cal[k]['maxconf_wrong']:.4f}"
    res[f"qFiveEceCI{K}"] = f"[{cal[k]['ci'][0, 0]:.4f}, {cal[k]['ci'][1, 0]:.4f}]"
    res[f"qFiveLLCI{K}"] = f"[{cal[k]['ci'][0, 2]:.4f}, {cal[k]['ci'][1, 2]:.4f}]"
for k in ("platt", "iso"):
    K = k.capitalize()
    res[f"qFiveDLL{K}"] = (f"{cal[k]['dll'][0]:+.4f} [{cal[k]['dll'][1]:+.4f}, "
                           f"{cal[k]['dll'][2]:+.4f}]")
    res[f"qFiveDEce{K}"] = (f"{cal[k]['dece'][0]:+.4f} [{cal[k]['dece'][1]:+.4f}, "
                            f"{cal[k]['dece'][2]:+.4f}]")
res["qFiveIsoLevels"] = str(len(np.unique(iso.y_thresholds_)))
res["qFiveOOFAuc"] = f"{my_auc(oof, ytr0):.4f}"

fig, axes = plt.subplots(2, 3, figsize=(11, 4.9), sharex=True,
                         gridspec_kw={"height_ratios": [3, 1]})
for col_i, (k, p) in enumerate((("raw", p_raw), ("platt", p_pl), ("iso", p_iso))):
    ax, axh = axes[0, col_i], axes[1, col_i]
    pr, ob, cnt = reliability(p, yt)
    lo_ci, hi_ci = zip(*[my_wilson(int(round(o * n)), n) for o, n in zip(ob, cnt)])
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect calibration")
    ax.errorbar(pr, ob, yerr=[ob - np.array(lo_ci), np.array(hi_ci) - ob], fmt="o",
                color="tab:red", ms=4, capsize=2, label="bin, 95% Wilson interval")
    for pp, oo, nn in zip(pr, ob, cnt):
        ax.annotate(f"n={nn}", (pp, oo), textcoords="offset points", xytext=(5, -3), fontsize=6)
    ax.set_title(f"{names[k]}\nECE {cal[k]['ece']:.4f}, log loss {cal[k]['ll']:.3f}", fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    axh.hist(p, bins=10, range=(0, 1), color="tab:gray", log=True)
    axh.set_xlabel("predicted $P(\\mathrm{spam})$")
axes[0, 0].set_ylabel("observed spam rate")
axes[1, 0].set_ylabel("messages\n(log)")
axes[0, 0].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "q5_reliability.png"), dpi=200)
plt.close()

# Platt map vs isotonic map on the log-odds axis
fig, ax = plt.subplots(figsize=(6, 3.6))
grid = np.linspace(-15, 15, 600)
ax.plot(grid, my_sigmoid(grid), color="gray", label="raw NB: $\\sigma(s)$")
ax.plot(grid, my_sigmoid(a_pl * grid + c_pl), color="tab:green",
        label=f"Platt: $\\sigma({a_pl:.2f}s{c_pl:+.2f})$")
ax.step(grid, iso.predict(grid), where="post", color="tab:purple", label="isotonic")
ax.set_xlabel("Naive Bayes log-odds $s=\\mathbf{w}^\\top\\mathbf{x}+b$")
ax.set_ylabel("calibrated $P(\\mathrm{spam})$")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "q5_calibration_maps.png"), dpi=200)
plt.close()

with open(os.path.join(FIG, "report_questions.txt"), "w") as f:
    f.write("\n".join(log) + "\n")
res.write(os.path.join(DOCS, "questions_results.tex"), "src/report_questions.py")
print("\nSaved figures/q1_ablation.png, q2_underflow.png, q3_top_llr.png, "
      "q4_roc_learning_curve.png, q5_reliability.png, q5_calibration_maps.png, "
      "figures/report_questions.txt, docs/questions_results.tex")
