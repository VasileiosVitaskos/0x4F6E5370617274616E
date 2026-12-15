#!/usr/bin/env python3
"""Task 2: Clustering on the UCR archive (train and test merged) using symbolic distances."""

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

# Number of random initializations (seeds 0..9) averaged for k-medoids and k-means, matching the SPARTAN protocol.
REPEATS = 10

# Clustering quality metrics: Rand Index, Adjusted Rand Index, and Normalized Mutual Information.
SCORES = ("ri", "ari", "nmi")

# Reference baselines: (method_name, reference_metric, output_form).
# SAX-VFD is excluded because its feature selection requires a separate train/test split.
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
    """Computes Rand Index, Adjusted Rand Index, and Normalized Mutual Information against ground-truth labels."""
    return np.array(
        [
            rand_score(y, labels),
            adjusted_rand_score(y, labels),
            normalized_mutual_info_score(y, labels),
        ]
    )


def cut(Z, k):
    """Extracts k flat cluster labels by following the first n-k merges of linkage matrix Z in exact merge order."""
    # Matches scikit-learn's _hc_cut tie-breaking behavior rather than scipy's cut_tree re-sorting.
    n = len(Z) + 1
    parent = list(range(n))

    def find(x):
        """Returns the disjoint-set root of node x with path halving."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rep = list(range(n)) + [0] * (n - 1)
    for i in range(n - k):
        a, b = find(rep[int(Z[i, 0])]), find(rep[int(Z[i, 1])])
        parent[b] = a
        rep[n + i] = a
    return np.array([find(x) for x in range(n)])


def fill(n, block):
    """Assembles a symmetric n x n distance matrix by evaluating only the lower triangle in memory-bounded blocks."""
    D = np.empty((n, n))
    for i0, i1 in common.blocks(n, common._rows_for(n, 1)):
        B = block(i0, i1)
        D[i0:i1, :i1] = B
        D[:i0, i0:i1] = B[:, :i0].T
    return D


def ucr_size(ucr_dir, name):
    """Counts total series across TRAIN and TEST .ts files without parsing numerical values, for size filtering."""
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
    """Runs all eligible clustering baselines on one (UCR dataset, configuration) pair and returns its result rows."""
    name, cfg, args = job
    data = common.load_ucr(args.ucr_dir, name, args.spartan_repo)
    if data is None:
        return [common.row(TASK, name, cfg, error="missing files or gaps")]
    X_tr, y_tr, X_te, y_te = data
    X, y = np.vstack([X_tr, X_te]), np.concatenate([y_tr, y_te])
    perm = np.random.default_rng(common.SEED).permutation(len(X))
    # All methods see the same deterministic stream order; labels are used solely for final evaluation.
    X, y = X[perm], y[perm]
    n, m = X.shape
    if cfg["k"] > m:
        return [common.row(TASK, name, cfg, error="k > m")]
    n_clusters = len(np.unique(y))

    warmup, ring = common.ucr_warmup(n)
    # Warm-up series initialize the first basis without emitting words, then reappear in the encoded stream.
    stream = np.vstack([X[:warmup], X])
    frames = stream.reshape(-1)
    others = cfg["first_alpha"]
    repo = args.spartan_repo
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        """Appends one formatted measurement row to this job's result list."""
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def guarded(method, form, fn):
        """Isolates per-method failures into an error row so remaining methods still complete."""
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
        """Evaluates 10-run mean FasterPAM k-medoids and complete-linkage hierarchical clustering on one distance matrix."""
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
        del D  # Release full n x n matrix before linkage allocates its working copy
        hc = scores(y, cut(linkage(cond, "complete"), n_clusters))
        del cond
        for s, v in zip(SCORES, pam):
            add(method, form, s + "_pam", v, seconds)
        for s, v in zip(SCORES, hc):
            add(method, form, s + "_hc", v, seconds)

    add("-", "-", "n", n)
    add("-", "-", "clusters", n_clusters)
    # Raw-data k-means reference baseline, evaluated once per dataset.
    if cfg["first_w"] and cfg["k"] == common.W_MAIN:

        def kmeans():
            """Evaluates 10-run mean k-means directly on the raw z-normalized series."""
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
        """Encodes the stream with Online SPARTAN at angle threshold theta and clusters all distance forms."""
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
        # Evaluate MINDIST and L1 sequentially so only one n x n distance matrix is resident in RAM.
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
        """Evaluates the single-epoch offline variant by warming up on all series before encoding the second copy."""
        t = common.timer()
        off_frames = np.vstack([X, X]).reshape(-1)
        off = encoder(cfg, m, n, max(16, n), common.THETA).encode(off_frames)
        t_encode = t()
        add("offline", "-", "epochs", len(off.epochs))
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
        """Fits reference offline SPARTAN on fit_on and evaluates clustering on both MINDIST and symbolic L1."""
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

    # Compare against offline SPARTAN fitted on the full dataset (batch) and on warm-up only (static).
    guarded("spartan_batch", "-", lambda: spartan("spartan_batch", X))
    guarded("spartan_static", "-", lambda: spartan("spartan_static", X[:warmup]))

    def their(method, metric, form):
        """Fits a reference baseline on X and evaluates clustering on the lower triangle of its distance matrix."""
        t = common.timer()
        dist = common.their_model(repo, method, cfg, metric, X, y)
        t_fit = t()
        # Slice to the lower triangle (:i1) since the reference predict() scores against all n series.
        cluster(method, form, lambda i0, i1: dist(X[i0:i1])[:, :i1], t_fit)

    for method, metric, form in THEIRS:
        if others and common.takes_part(method, cfg):
            guarded(method, form, lambda: their(method, metric, form))

    def sax_family(method):
        """Fits pSAX or cSAX cutlines on X and evaluates clustering on both MINDIST and symbolic L1."""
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
    """Parses CLI arguments, filters UCR datasets by size, and dispatches Task 2."""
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
    # Quick profile uses the SPARTAN paper's clustering setting (w=12, alpha=4, lambda=0.2; Section 5.4).
    cfgs = (
        common.configs("full")
        if args.profile == "full"
        else [common.config(common.W_MAIN, 4, 0.2, True, True)]
    )
    common.run_task(TASK, names, cfgs, evaluate, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
