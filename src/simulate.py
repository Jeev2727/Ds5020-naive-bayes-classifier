import numpy as np

import config as cfg


def simulate_nb(n_docs=cfg.SIM_N_DOCS, V=cfg.SIM_V, L=cfg.SIM_L, seed=cfg.SEED,
                prior=cfg.SIM_PRIOR, mix=0.0):
    """Return (counts, labels, theta) drawn from the Iteration 2 model.

    mix moves the spam distribution toward ham: theta_spam <- (1 - mix) theta_spam + mix theta_ham.
    """
    rng = np.random.default_rng(seed)
    theta = {0: rng.dirichlet(np.ones(V)), 1: rng.dirichlet(np.ones(V))}
    theta[1] = (1 - mix) * theta[1] + mix * theta[0]
    y = rng.choice(2, size=n_docs, p=np.asarray(prior))
    Xc = np.array([rng.multinomial(L, theta[c]) for c in y])
    return Xc, y, theta
