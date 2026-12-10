"""
methods.py -- From-scratch Multinomial Naive Bayes, one function per algorithm step.

Each function implements one numbered step of the algorithm in the report
(Iteration 2, Section 8; Iteration 3, Table "Code-to-math map") and uses the same
symbols. All arithmetic is NumPy. scipy.sparse is used only as a STORAGE FORMAT for the
count matrix X (only 0.18% of its entries are non-zero); every formula is the same for a
dense or a sparse X. scikit-learn appears only in the check scripts, never in this file.

    X      (n x |V|)  document-term count matrix, X[d, w] = x_dw
    Y      (n x 2)    one-hot labels, Y[d, c] = 1{y_d = c}; column 0 = ham, 1 = spam
    C      (2 x |V|)  class-word counts, C[c, w] = n_{w,c}
    N      (2,)       class word totals N_c
    log_theta (2 x |V|)  log of smoothed theta_{w|c}
    log_prior (2,)       log pi_c
    S      (m x 2)    class log-scores of m messages
"""
import re

import numpy as np
from scipy import sparse as sp

_APOS = re.compile(r"['’]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_ITER2_TOKEN = re.compile(r"[a-z0-9']+")


# Step 0: lower-case, delete apostrophes, split on every character outside [a-z0-9]
def my_tokenize(text, keep_apostrophes=False):
    """Tokens w_1, ..., w_L of a message. keep_apostrophes=True is the Iteration 2 tokenizer."""
    text = text.lower()
    if keep_apostrophes:
        return _ITER2_TOKEN.findall(text)
    return _NON_ALNUM.sub(" ", _APOS.sub("", text)).split()


# Step 0: V = set of all tokens in the training messages
def my_build_vocab(token_lists):
    """Map each word of V to a column index, in sorted order."""
    vocab = sorted({tok for toks in token_lists for tok in toks})
    return {w: j for j, w in enumerate(vocab)}


# Step 0: X[d, w] = x_dw = number of times word w occurs in message d
def my_count_matrix(token_lists, vocab, sparse=False):
    """n x |V| count matrix, dense or CSR. Words not in V are dropped (A6)."""
    rows, cols = [], []
    for d, toks in enumerate(token_lists):
        for tok in toks:
            j = vocab.get(tok)
            if j is not None:
                rows.append(d)
                cols.append(j)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    shape = (len(token_lists), len(vocab))
    if sparse:
        # repeated (d, w) pairs are summed, which gives the counts
        return sp.csr_array((np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=shape)
    X = np.zeros(shape, dtype=np.int64)
    np.add.at(X, (rows, cols), 1)
    return X


def _as_matrix(X):
    """Keep a sparse X sparse; turn anything else into an ndarray."""
    return X if sp.issparse(X) else np.asarray(X)


# Step 1: Y[d, c] = 1{y_d = c}
def my_one_hot(y, k=2):
    """Input: labels y, shape (n,), values in {0, 1}. Output: Y in {0,1}^{n x 2}."""
    y = np.asarray(y, dtype=int)
    Y = np.zeros((len(y), k), dtype=np.int64)
    Y[np.arange(len(y)), y] = 1
    return Y


# Step 1: C = Y^T X,  C[c, w] = n_{w,c} = sum_{d: y_d = c} x_dw
def my_class_counts(X, y):
    """(2 x n)(n x |V|) = 2 x |V| class-word count matrix (dense ndarray for any X)."""
    return np.asarray(my_one_hot(y).T @ _as_matrix(X))


# Step 2: N = C 1,  N_c = sum_w n_{w,c}
def my_class_totals(C):
    """(2 x |V|)(|V| x 1) = 2-vector of word totals per class."""
    return C @ np.ones(C.shape[1])


# Step 3: log theta_{w|c} = log(n_{w,c} + alpha) - log(N_c + alpha |V|)   (Theorem 4)
def my_log_likelihoods(C, N, alpha=1.0):
    """2 x |V| matrix log Theta. With alpha = 0 a zero count gives -inf."""
    V = C.shape[1]
    with np.errstate(divide="ignore"):
        return np.log(C + alpha) - np.log(N + alpha * V)[:, None]


# Step 4: log pi_c = log(n_c / n),  n_c = (Y^T 1)_c   (Theorem 2)
def my_log_priors(y):
    """2-vector of log class priors (maximum-likelihood estimate)."""
    Y = my_one_hot(y)
    with np.errstate(divide="ignore"):
        return np.log((Y.T @ np.ones(len(Y))) / len(Y))


# Step 5: S = X (log Theta)^T + 1 (log pi)^T   (Theorem 6)
def my_scores(X, log_theta, log_prior):
    """m x 2 log-scores. A word with count 0 adds nothing, even where log theta = -inf."""
    X = _as_matrix(X)
    finite = np.isfinite(log_theta)
    S = X @ np.where(finite, log_theta, 0.0).T + log_prior
    hits_zero = ((X > 0).astype(int) @ (~finite).T.astype(int)) > 0
    S[hits_zero] = -np.inf
    return S


# w = log theta_1 - log theta_0,  b = log pi_1 - log pi_0;  spam iff w^T x + b > 0
def my_linear_rule(log_theta, log_prior):
    """Weight vector w (|V|,) and bias b of the equivalent linear classifier."""
    return log_theta[1] - log_theta[0], log_prior[1] - log_prior[0]


# Step 6: y_hat_d = argmax_c S_dc   (Proposition 5)
def my_predict(S):
    """Input: S, shape (m, 2). Output: predicted class of each message, shape (m,)."""
    return np.argmax(S, axis=1)


# Step 6: P(c | x) = exp(s_c - M - log sum_k exp(s_k - M)),  M = max_k s_k   (Proposition 9)
def my_posterior(S):
    """m x 2 posterior probabilities via log-sum-exp (no underflow, rows sum to 1)."""
    M = S.max(axis=1, keepdims=True)
    log_Z = M + np.log(np.exp(S - M).sum(axis=1, keepdims=True))
    return np.exp(S - log_Z)


# Step 7: CM = Y_true^T Y_pred = [[TN, FP], [FN, TP]]   (Definition 10)
def my_confusion_matrix(y_true, y_pred):
    """2 x 2 confusion matrix, rows = true class, columns = predicted class.
    Computed as a matrix product of one-hot matrices: CM = Y_true^T Y_pred."""
    return my_one_hot(y_true).T @ my_one_hot(y_pred)


# Step 7: precision = TP / (TP + FP),  recall = TP / (TP + FN)   (Proposition 7)
def my_precision_recall(cm):
    """(precision, recall); nan when a denominator is 0."""
    fp, fn, tp = cm[0, 1], cm[1, 0], cm[1, 1]
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    rec = tp / (tp + fn) if tp + fn > 0 else np.nan
    return prec, rec


# Step 7: (p_hat + z^2/2N +/- z sqrt(p_hat(1 - p_hat)/N + z^2/4N^2)) / (1 + z^2/N)   (Theorem 10)
def my_wilson(k, N, z=1.959963984540054):
    """95% Wilson interval (lower, upper) for k successes in N trials."""
    if N == 0:
        return (np.nan, np.nan)
    p = k / N
    centre = (p + z**2 / (2 * N)) / (1 + z**2 / N)
    half = z * np.sqrt(p * (1 - p) / N + z**2 / (4 * N**2)) / (1 + z**2 / N)
    return (centre - half, centre + half)


# Steps 1-4
def my_nb_fit(X, y, alpha=1.0):
    """Steps 1-4. Input: X (n x |V|, dense or sparse), y (n,), alpha.
    Output: dict with C (2 x |V|), N (2,), alpha, log_lik (2 x |V|) and log_prior (2,)."""
    C = my_class_counts(X, y)
    N = my_class_totals(C)
    return {"C": C, "N": N, "alpha": alpha,
            "log_lik": my_log_likelihoods(C, N, alpha),
            "log_prior": my_log_priors(y)}


# Steps 5-6
def my_nb_predict(model, X):
    """(predictions, S), where S is the m x 2 matrix of joint log-scores."""
    S = my_scores(X, model["log_lik"], model["log_prior"])
    return my_predict(S), S


# Q5: P_hat(w1, w2 | c) = sum_d x_dw1 x_dw2 / sum_d L_d (L_d - 1)   (w1 != w2).
# Under conditional independence this is theta_w1 theta_w2, so the ratio should be near 1.
def my_pair_ratio_matrix(X, y, c):
    """(R, pairs, theta) for class c; R is |V| x |V| with nan on the diagonal."""
    Xc = _as_matrix(X)[np.asarray(y) == c].astype(float)
    L = np.asarray(Xc.sum(axis=1)).ravel()
    XtX = Xc.T @ Xc
    XtX = XtX.toarray() if sp.issparse(XtX) else XtX
    pairs = XtX / np.sum(L * (L - 1))
    theta = np.asarray(Xc.sum(axis=0)).ravel() / Xc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        R = pairs / np.outer(theta, theta)
    np.fill_diagonal(R, np.nan)
    return R, pairs, theta


# ---------------------------------------------------------------------------------------
# Final report additions: ROC / AUC (Q4) and calibration (Q5). All from scratch, NumPy only.
# ---------------------------------------------------------------------------------------

# ROC: sweep the threshold t over every distinct score; TPR(t) = P(s > t | spam),
# FPR(t) = P(s > t | ham). Tied scores move together, so the curve has one point per tie group.
def my_roc_curve(scores, y):
    """(fpr, tpr) arrays, starting at (0, 0) and ending at (1, 1)."""
    scores, y = np.asarray(scores, float), np.asarray(y, int)
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    last_of_tie = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(yy)[last_of_tie]
    fp = np.cumsum(1 - yy)[last_of_tie]
    return np.r_[0.0, fp / fp[-1]], np.r_[0.0, tp / tp[-1]]


# AUC = P(s_spam > s_ham) + 0.5 P(s_spam = s_ham)   (Mann-Whitney form, uses ranks)
def my_auc(scores, y):
    """Area under the ROC curve from average ranks (ties count one half)."""
    scores, y = np.asarray(scores, float), np.asarray(y, int)
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):                      # average rank inside each tie group
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# Platt scaling: P(spam | s) = sigma(a s + c), fit by Newton's method on the log-likelihood.
# Gradient g = Z^T (y - p), Hessian H = -Z^T diag(p(1-p)) Z with Z = [s, 1].
def my_platt(s, y, iters=100, tol=1e-12):
    """(a, c) maximising sum_d [y_d log p_d + (1 - y_d) log(1 - p_d)], p_d = sigma(a s_d + c).
    Uses Platt's (1999) smoothed targets so that separable data still gives finite a."""
    s, y = np.asarray(s, float), np.asarray(y, int)
    n1, n0 = y.sum(), len(y) - y.sum()
    t = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    Z = np.column_stack([s, np.ones_like(s)])
    beta = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ beta)))
        g = Z.T @ (t - p)
        H = (Z * (p * (1 - p))[:, None]).T @ Z + 1e-12 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    return beta[0], beta[1]


def my_sigmoid(z):
    """1 / (1 + exp(-z)) without overflow warnings."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


# ECE = sum_k (n_k / n) |mean predicted_k - observed rate_k| over equal-width bins
def my_ece(p, y, bins=10):
    """Expected calibration error of predicted P(spam) p against labels y."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    total = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return total


# Brier = (1/n) sum (p_d - y_d)^2;  log loss = -(1/n) sum [y log p + (1 - y) log(1 - p)]
def my_brier(p, y):
    """Mean squared error of the probability forecast."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def my_log_loss(p, y, eps=1e-15):
    """Mean negative log-likelihood; p is clipped to [eps, 1 - eps]."""
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
