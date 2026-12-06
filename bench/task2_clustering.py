#!/usr/bin/env python3
"""Task 2: clustering on the UCR archive, train and test merged, distances from words alone."""

import argparse
import os
import sys

import kmedoids
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    rand_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import psax_csax  # noqa: E402
from task1_classification import BOX_FORMS, encoder  # noqa: E402

TASK = "task2"
REPEATS = 10  # random_state 0..9 for k-medoids and k-means, mean reported (eval_clustering.py:206-213)
SCORES = ("ri", "ari", "nmi")  # util/tools.py:617-619

# (method, their metric, our form); SAX-VFD out: it picks features by comparing a train set with a test set
THEIRS = (
    ("sax", "sax_mindist", "mindist"),
    ("sax", "symbolic_l1", "l1"),
    ("sfa", "sfa_mindist", "mindist"),
    ("sfa", "symbolic_l1", "l1"),
    ("sax-dr", "symbolic_l1", "l1"),
    ("esax", "symbolic_l1", "l1"),
    ("1d-sax", "symbolic_l1", "l1"),
    ("tfsax", "symbolic_l1", "l1"),
)


def scores(y, labels):
    return np.array(
        [
            rand_score(y, labels),
            adjusted_rand_score(y, labels),
            normalized_mutual_info_score(y, labels),
        ]
    )


def cut(Z, k):
    """Labels after the first n-k merges of Z in Z's order: sklearn's cut (_hc_cut); scipy's cut_tree re-sorts tied heights and differs."""
    n = len(Z) + 1
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rep = list(range(n)) + [0] * (
        n - 1
    )  # node n+i -> a leaf of the cluster merge i made
    for i in range(n - k):
        a, b = find(rep[int(Z[i, 0])]), find(rep[int(Z[i, 1])])
        parent[b] = a
        rep[n + i] = a
    return np.array([find(x) for x in range(n)])


def fill(n, block):
    """n x n from block(i0, i1) -> (i1 - i0, i1): rows i0..i1 against every column before i1, the upper half mirrored."""
    D = np.empty((n, n))
    for i0, i1 in common.blocks(n, common._rows_for(n, 1)):
        B = block(i0, i1)
        D[i0:i1, :i1] = B
        D[:i0, i0:i1] = B[:, :i0].T
    return D


def ucr_size(ucr_dir, name):
    """Series in TRAIN + TEST: data lines after @data, counted without parsing."""
    n = 0
    for part in ("TRAIN", "TEST"):
        path = os.path.join(ucr_dir, name, "%s_%s.ts" % (name, part))
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                if line.lower().startswith("@data"):
                    break
            n += sum(1 for line in f if line.strip())
    return n


def evaluate(job):
    """One dataset under one configuration: its results rows."""
    name, cfg, args = job
    data = common.load_ucr(args.ucr_dir, name, args.spartan_repo)
    if data is None:
        return [common.row(TASK, name, cfg, error="missing files or gaps")]
    X_tr, y_tr, X_te, y_te = data
    X, y = np.vstack([X_tr, X_te]), np.concatenate([y_tr, y_te])
    perm = np.random.default_rng(common.SEED).permutation(len(X))
    X, y = X[perm], y[perm]  # one order for every method; no labels used from here on
    n, m = X.shape
    if cfg["k"] > m:
        return [common.row(TASK, name, cfg, error="k > m")]
    n_clusters = len(np.unique(y))

    warmup, ring = common.ucr_warmup(n)
    stream = np.vstack(
        [X[:warmup], X]
    )  # the warm-up fits the first basis and gets no words: its series come again
    frames = stream.reshape(-1)
    others = cfg["first_alpha"]
    repo = args.spartan_repo
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def guarded(method, form, fn):
        """fn() writes its own rows; if it raises, one error row instead and the other methods go on."""
        try:
            fn()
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

    def cluster(method, form, block, t_fit):
        """Six rows: 10 k-medoids runs (mean) and complete linkage on one matrix; seconds = fit + matrix."""
        t = common.timer()
        D = fill(n, block)
        seconds = t_fit + t()
        pam = np.mean(
            [
                scores(
                    y,
                    kmedoids.fasterpam(
                        D,
                        n_clusters,
                        max_iter=100,
                        init="random",
                        random_state=s,
                        n_cpu=1,
                    ).labels,
                )
                for s in range(REPEATS)
            ],
            axis=0,
        )
        cond = squareform(D, checks=False)
        del D  # one n x n alive per worker: linkage copies the condensed half once more
        hc = scores(y, cut(linkage(cond, "complete"), n_clusters))
        del cond
        for s, v in zip(SCORES, pam):
            add(method, form, s + "_pam", v, seconds)
        for s, v in zip(SCORES, hc):
            add(method, form, s + "_hc", v, seconds)

    add("-", "-", "n", n)
    add("-", "-", "clusters", n_clusters)
    if cfg["first_w"] and cfg["k"] == common.W_MAIN:  # raw data: once per dataset

        def kmeans():
            t = common.timer()
            res = np.mean(
                [
                    scores(
                        y,
                        KMeans(n_clusters=n_clusters, random_state=s, n_init="auto")
                        .fit(X)
                        .labels_,
                    )
                    for s in range(REPEATS)
                ],
                axis=0,
            )
            seconds = t()
            for s, v in zip(SCORES, res):
                add("-", "-", s + "_kmeans", v, seconds)

        guarded("-", "-", kmeans)

    def online(theta):
        method = "online_t%g" % theta
        t = common.timer()
        rep = encoder(cfg, m, warmup, ring, theta).encode(frames)
        t_encode = t()
        if len(rep.words) != n:
            raise RuntimeError("%d words for %d series" % (len(rep.words), n))
        new = [e for e in rep.epochs if e["type"] in (1, 2)]
        add(method, "-", "epochs_t1", sum(e["type"] == 1 for e in new))
        add(method, "-", "epochs_t2", sum(e["type"] == 2 for e in new))
        add(method, "-", "worst_noise_deg", np.degrees(rep.stats["worst_noise"]))
        # one metric per matrix (not "both"): two n x n at once would break the memory plan
        for form, metric in (("search", "mindist"), ("l1", "l1")):
            cluster(
                method,
                form,
                lambda i0, i1: rep.distance(
                    np.arange(i0, i1),
                    np.arange(i1),
                    form="search",
                    frames=frames,
                    metric=metric,
                ),
                t_encode,
            )
        for form in BOX_FORMS:
            cluster(
                method,
                form,
                lambda i0, i1: rep.distance(
                    np.arange(i0, i1), np.arange(i1), form=form
                ),
                t_encode,
            )

    for theta in common.THETAS:
        guarded("online_t%g" % theta, "-", lambda: online(theta))

    def offline():
        t = common.timer()
        off_frames = np.vstack([X, X]).reshape(-1)
        off = encoder(cfg, m, n, max(16, n), common.THETA).encode(off_frames)
        t_encode = t()
        add("offline", "-", "epochs", len(off.epochs))  # must be 1
        # words of the second copy are rows 0..n-1, all in one epoch
        for form, metric in (("search", "mindist"), ("l1", "l1")):
            cluster(
                "offline",
                form,
                lambda i0, i1: off.distance(
                    np.arange(i0, i1),
                    np.arange(i1),
                    form="search",
                    frames=off_frames,
                    metric=metric,
                ),
                t_encode,
            )

    guarded("offline", "-", offline)

    def spartan(method, fit_on):
        t = common.timer()
        clf = common.spartan_fit(repo, fit_on, cfg)
        W = common.spartan_words(clf, X)
        t_fit = t()
        cluster(
            method,
            "mindist",
            lambda i0, i1: common.spartan_mindist(repo, clf, W[i0:i1], W[:i1]),
            t_fit,
        )
        cluster(
            method, "l1", lambda i0, i1: common.symbolic_l1(W[i0:i1], W[:i1]), t_fit
        )

    guarded("spartan_batch", "-", lambda: spartan("spartan_batch", X))
    guarded("spartan_static", "-", lambda: spartan("spartan_static", X[:warmup]))

    def their(method, metric, form):
        t = common.timer()
        dist = common.their_model(repo, method, cfg, metric, X, y)
        t_fit = t()
        # their predict always scores against all n: the half past i1 is dropped
        cluster(method, form, lambda i0, i1: dist(X[i0:i1])[:, :i1], t_fit)

    for method, metric, form in THEIRS:
        if others and common.takes_part(method, cfg):
            guarded(method, form, lambda: their(method, metric, form))

    def sax_family(method):
        t = common.timer()
        if method == "psax":
            cutlines = psax_csax.psax_fit(X, cfg["k"], cfg["alpha"], common.SEED)
        else:
            cutlines = psax_csax.csax_fit(X, cfg["k"], common.SEED)
        W = psax_csax.letters(X, cfg["k"], cutlines)
        t_fit = t()
        add(method, "-", "alphabet", len(cutlines) + 1)
        cluster(
            method,
            "mindist",
            lambda i0, i1: psax_csax.mindist(W[i0:i1], W[:i1], cutlines, m),
            t_fit,
        )
        cluster(
            method, "l1", lambda i0, i1: common.symbolic_l1(W[i0:i1], W[:i1]), t_fit
        )

    if others:
        guarded("psax", "-", lambda: sax_family("psax"))
    if cfg["first_w"]:
        guarded("csax", "-", lambda: sax_family("csax"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--ucr-dir", **common.from_env("UCR_DIR"))
    ap.add_argument(
        "--n-min",
        type=int,
        default=0,
        help="only datasets with at least this many series (train + test)",
    )
    ap.add_argument(
        "--n-max",
        type=int,
        default=None,
        help="only datasets with at most this many series",
    )
    args = ap.parse_args()
    hi = args.n_max if args.n_max is not None else float("inf")
    names = [
        d
        for d in common.ucr_names(args.ucr_dir, args.datasets)
        if args.n_min <= ucr_size(args.ucr_dir, d) <= hi
    ]
    # quick runs the authors' clustering pair (5.4), the one plots_task2 reads, not task 1's classification pair
    cfgs = (
        common.configs("full")
        if args.profile == "full"
        else [common.config(common.W_MAIN, 4, 0.2, True, True)]
    )
    common.run_task(TASK, names, cfgs, evaluate, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
