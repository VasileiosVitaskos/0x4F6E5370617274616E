#!/usr/bin/env python3
"""Task 1: 1-NN classification on the UCR archive.

Every test series takes the label of its nearest train series, the distance
computed from words alone. A UCR series is one window (window = stride =
series length m).

For every dataset and configuration, results.csv gets these rows (metric acc
for each, and viol for every true lower bound):

    method          form      meaning
    ed              -         Euclidean on the raw series, the reference
    online          search    ours on the stream (warm-up, train, test)
    online          box
    online          join
    online          l1        ours, symbolic L1 in the search form
    online          -         epochs_t1, epochs_t2: epochs the stream opened
    offline         search    ours, warm-up = all of train: the test series
    offline         l1          are live queries in that one epoch
    offline         -         epochs: must be 1, nothing re-based
    spartan_batch   mindist   theirs, fitted on all of train
    spartan_batch   l1
    spartan_static  mindist   theirs, fitted on our warm-up only
    spartan_static  l1
    sax, sfa        mindist   their classifiers, their lower-bound distance
    sax, sfa        l1        (sfa's is raised to the power sqrt(2) in their
                              code: the order of neighbours, so 1-NN, is
                              kept, but it is no bound, so no viol)
    esax, 1d-sax,   l1        their classifiers, symbolic L1
    sax-dr, tfsax,
    sax-vfd
    psax, csax      mindist   bench/psax_csax.py, our port of the authors'
    psax, csax      l1          MATLAB code, cut lines learned from train
    psax, csax      -         alphabet: letters used (cSAX chooses its own)

viol: train/test pairs whose bound is larger than the Euclidean distance
(must be 0).

    python3 bench/task1_classification.py --out out/task1
    python3 bench/task1_classification.py --out out/task1 --profile full
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402  bench/common.py
import psax_csax  # noqa: E402  bench/psax_csax.py

import onlinespartan as osp  # noqa: E402

TASK = "task1"

# Ours: (form, metric) pairs asked of the representation. l1 is defined for
# the search form only
OURS = (
    ("search", "mindist"),
    ("box", "mindist"),
    ("join", "mindist"),
    ("search", "l1"),
)

# Their classifiers: (method, their metric name, our form, is it a bound)
THEIRS = (
    ("sax", "sax_mindist", "mindist", True),
    ("sax", "symbolic_l1", "l1", False),
    ("sfa", "sfa_mindist", "mindist", False),
    ("sfa", "symbolic_l1", "l1", False),
    ("esax", "symbolic_l1", "l1", False),
    ("1d-sax", "symbolic_l1", "l1", False),
    ("sax-dr", "symbolic_l1", "l1", False),
    ("tfsax", "symbolic_l1", "l1", False),
    ("sax-vfd", "symbolic_l1", "l1", False),
)


def encoder(cfg, m, warmup, ring):
    """Our encoder for one UCR dataset: one series per window, the
    configuration's budget and theta, our fixed settings."""
    return osp.Encoder(
        m,
        cfg["k"],
        cfg["total_bits"],
        lamda=cfg["lam"],
        stride=m,
        warmup=warmup,
        ring_window=ring,
        theta_threshold_deg=cfg["theta"],
        **common.OURS_UCR,
    )


def evaluate(job):
    """One dataset under one configuration. Returns its results rows."""
    name, cfg, args = job
    data = common.load_ucr(args.ucr_dir, name, args.spartan_repo)
    if data is None:
        return [common.row(TASK, name, cfg, error="missing files or gaps")]
    X_tr, y_tr, X_te, y_te = data
    m = X_tr.shape[1]
    if cfg["k"] > m:
        return [common.row(TASK, name, cfg, error="k > m")]

    # The stream: warm-up (drawn from train), train shuffled, test. X_tr and
    # y_tr come back in stream order. The words start after the warm-up, so
    # rows 0..n_tr-1 of the representation are train, the next n_te test
    warmup, ring = common.ucr_warmup(len(X_tr))
    stream, X_tr, y_tr = common.ucr_stream(X_tr, y_tr, X_te, warmup)
    n_tr, n_te = len(X_tr), len(X_te)
    train = np.arange(n_tr)
    test = np.arange(n_tr, n_tr + n_te)

    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def score(method, form, D, seconds, bound=True):
        """acc of one (n_te, n_tr) distance matrix D, and viol if it is a
        lower bound."""
        add(method, form, "acc", common.knn1(D, y_tr, y_te), seconds)
        if bound:
            add(method, form, "viol", common.violations(D, ED))

    # Euclidean, the reference
    t = common.timer()
    ED = common.euclidean(args.spartan_repo, X_te, X_tr)
    add("ed", "-", "acc", common.knn1(ED, y_tr, y_te), t())

    # Ours, online: the whole stream through the C
    t = common.timer()
    frames = stream.reshape(-1)  # series after series, (n * m,)
    rep = encoder(cfg, m, warmup, ring).encode(frames)
    t_encode = t()
    if len(rep.words) != n_tr + n_te:
        raise RuntimeError("%d words for %d series" % (len(rep.words), n_tr + n_te))
    types = [e["type"] for e in rep.epochs]
    add("online", "-", "epochs_t1", types.count(1))
    add("online", "-", "epochs_t2", types.count(2))
    for form, metric in OURS:
        t = common.timer()
        D = rep.distance(test, train, form=form, frames=frames, metric=metric)
        score(
            "online",
            "l1" if metric == "l1" else form,
            D,
            t_encode + t(),
            bound=metric == "mindist",
        )

    # Ours, offline: train twice, the first copy is the warm-up (exact PCA
    # on all of train, no words), the second gives the train words in that
    # one epoch. The test series are then live queries, cut in it
    t = common.timer()
    off = encoder(cfg, m, n_tr, max(16, n_tr)).encode(
        np.vstack([X_tr, X_tr]).reshape(-1)
    )
    t_encode = t()
    add("offline", "-", "epochs", len(off.epochs))
    for metric in ("mindist", "l1"):
        t = common.timer()
        D = off.query(X_te, c=train, metric=metric)
        score(
            "offline",
            "l1" if metric == "l1" else "search",
            D,
            t_encode + t(),
            bound=metric == "mindist",
        )

    # Their SPARTAN: batch on all of train, static on our warm-up
    for method, fit_on in (
        ("spartan_batch", X_tr),
        ("spartan_static", stream[:warmup]),
    ):
        t = common.timer()
        sp = common.spartan_fit(args.spartan_repo, fit_on, cfg)
        W_tr, W_te = common.spartan_words(sp, X_tr), common.spartan_words(sp, X_te)
        t_fit = t()
        t = common.timer()
        score(
            method,
            "mindist",
            common.spartan_mindist(args.spartan_repo, sp, W_te, W_tr),
            t_fit + t(),
        )
        t = common.timer()
        score(method, "l1", common.symbolic_l1(W_te, W_tr), t_fit + t(), bound=False)

    # Their other classifiers. One that fails (their code on an odd
    # dataset) costs only its own row
    for method, metric, form, bound in THEIRS:
        t = common.timer()
        try:
            D = common.their_distances(
                args.spartan_repo, method, cfg, metric, X_tr, y_tr, X_te
            )
        except Exception as exc:
            rows.append(
                common.row(
                    TASK,
                    name,
                    cfg,
                    method,
                    form,
                    error="%s: %s" % (type(exc).__name__, exc),
                )
            )
            continue
        score(method, form, D, t(), bound=bound)

    # pSAX and cSAX: cut lines learned from train (cSAX picks its own number
    # of letters, so alpha does not apply and its budget is reported)
    for method in ("psax", "csax"):
        t = common.timer()
        if method == "psax":
            cut = psax_csax.psax_fit(X_tr, cfg["k"], cfg["alpha"], common.SEED)
        else:
            cut = psax_csax.csax_fit(X_tr, cfg["k"], common.SEED)
        W_tr = psax_csax.letters(X_tr, cfg["k"], cut)
        W_te = psax_csax.letters(X_te, cfg["k"], cut)
        t_fit = t()
        add(method, "-", "alphabet", len(cut) + 1)
        t = common.timer()
        score(method, "mindist", psax_csax.mindist(W_te, W_tr, cut, m), t_fit + t())
        t = common.timer()
        score(method, "l1", common.symbolic_l1(W_te, W_tr), t_fit + t(), bound=False)

    # Next: bag-of-patterns
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--ucr-dir", **common.from_env("UCR_DIR"))
    args = ap.parse_args()
    names = common.ucr_names(args.ucr_dir, args.datasets)
    common.run_task(TASK, names, common.configs(args.profile), evaluate, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
