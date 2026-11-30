"""
demo.py -- Live demo: classify SMS messages with the from-scratch Naive Bayes model.

Trains on the same stratified 80/20 training split as run_real.py (seed 0), then for each
message prints P(spam | x), the decision, and the words that pushed hardest toward each
class, using the linear rule  log-odds = w^T x + b  (report, Theorem 6).

Run from the repository root:
    python src/demo.py                      # type messages, empty line to quit
    python src/demo.py --examples           # built-in examples (no typing; presentation back-up)
    python src/demo.py "Free entry! Txt WIN to 80086"   # classify the given messages
"""
import sys
import numpy as np
import config as cfg
from load_data import load_sms, stratified_split
from methods import (my_tokenize, my_build_vocab, my_count_matrix, my_nb_fit,
                     my_nb_predict, my_posterior, my_linear_rule)

EXAMPLES = [
    "Congratulations! You have won a guaranteed prize. Call now to claim your reward.",
    "Are we still meeting for lunch later? I'll be there at 1.",
    "URGENT! Your mobile number has been awarded a 2000 cash prize. Txt CLAIM to 81010",
    "Sorry, I can't talk right now, I will call you later tonight.",
]


def train():
    """Fit on the stratified training split. Returns model, vocabulary, index->word map, w, b, n."""
    df = load_sms()
    texts, y = df["text"].tolist(), df["y"].to_numpy()
    train_idx, _ = stratified_split(y)                          # cfg.TEST_FRAC, cfg.SEED
    toks = [my_tokenize(texts[i]) for i in train_idx]
    vocab = my_build_vocab(toks)
    model = my_nb_fit(my_count_matrix(toks, vocab, sparse=cfg.SPARSE), y[train_idx], alpha=cfg.ALPHA)
    w, b = my_linear_rule(model["log_lik"], model["log_prior"])
    inv = {j: t for t, j in vocab.items()}
    return model, vocab, inv, w, b, len(train_idx)


def explain(msg, model, vocab, inv, w, b, k=5):
    """Print the decision for one message and the words with the largest w_j * x_j."""
    x = my_count_matrix([my_tokenize(msg)], vocab)              # 1 x |V| counts
    pred, S = my_nb_predict(model, x)
    p_spam = my_posterior(S)[0, 1]
    contrib = w * x[0]                                          # each word's share of w^T x
    used = np.flatnonzero(x[0])
    unseen = [t for t in my_tokenize(msg) if t not in vocab]
    print("-" * 72)
    print(f"Message : {msg}")
    print(f"Decision: {'SPAM' if pred[0] == 1 else 'ham'}    P(spam | x) = {p_spam:.4f}    "
          f"log-odds w^T x + b = {contrib.sum() + b:+.2f}  (b = {b:+.2f})")
    if used.size:
        spam_side = [j for j in used[np.argsort(-contrib[used])] if contrib[j] > 0][:k]
        ham_side = [j for j in used[np.argsort(contrib[used])] if contrib[j] < 0][:k]
        if spam_side:
            print("  toward spam: " + ", ".join(f"{inv[j]} ({contrib[j]:+.2f})" for j in spam_side))
        if ham_side:
            print("  toward ham : " + ", ".join(f"{inv[j]} ({contrib[j]:+.2f})" for j in ham_side))
    if unseen:
        print(f"  not in vocabulary (ignored): {', '.join(unseen)}")


def main(argv):
    model, vocab, inv, w, b, n = train()
    print(f"Trained on {n} messages, |V| = {len(vocab)} words, smoothing alpha = {cfg.ALPHA:g}.")
    if argv and argv[0] == "--examples":
        msgs = EXAMPLES
    elif argv:
        msgs = argv
    else:
        print("Type a message and press Enter (empty line to quit).")
        while True:
            try:
                msg = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not msg:
                break
            explain(msg, model, vocab, inv, w, b)
        return
    for m in msgs:
        explain(m, model, vocab, inv, w, b)


if __name__ == "__main__":
    main(sys.argv[1:])
