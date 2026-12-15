#!/usr/bin/env python3
"""Task 3a: Univariate anomaly detection (TSB-UAD, TSB-AD-U) via KNN on symbolic words of strided windows."""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import onlinespartan as osp  # noqa: E402

TASK = "task3a"

# Reference SPARTAN anomaly-detection parameters (configs/spartan_anomaly.json).
WINDOW, W, ALPHA, LAM = 100, 16, 16, 0.5

# Number of neighbors for k-th largest distance anomaly scoring (eval_anomaly.py:121).
K_NN = 50

# Maximum series length evaluated, matching the reference benchmark protocol (main.py:117).
MAX_LEN = 10**6

# Standard TSB-UAD benchmark collections (main.py:84).
TSB_UAD = (
    "Occupancy",
    "SensorScope",
    "SMD",
    "Dodgers",
    "Genesis",
    "IOPS",
    "MGAB",
    "NAB",
    "NASA-MSL",
    "NASA-SMAP",
    "Daphnet",
    "ECG",
    "GHL",
    "OPPORTUNITY",
    "MITDB",
    "YAHOO",
    "SVDB",
    "KDD21",
)

# Byte pattern detecting at least one positive anomaly label (1) in the trailing column.
ANOMALY = re.compile(rb",\s*1(\.0*)?\s*(\r?\n|$)")


def find_series(archive, root, only=None):
    """Discovers univariate series files for TSB-UAD or TSB-AD-U, optionally filtered by collection or filename."""
    if archive == "tsb-uad":
        items = [
            ("%s/%s" % (col, f), os.path.join(root, col, f))
            for col in TSB_UAD
            if os.path.isdir(os.path.join(root, col))
            for f in sorted(os.listdir(os.path.join(root, col)))
            if f.endswith(".out")
        ]
    else:
        items = [
            (f, os.path.join(root, f))
            for f in sorted(os.listdir(root))
            if f.endswith(".csv")
        ]
    if only:
        items = [
            (n, p)
            for n, p in items
            if any(o == n or n.startswith(o + "/") for o in only)
        ]
    return items


def screen(items):
    """Filters series by scanning raw bytes to retain only those within MAX_LEN that contain at least one anomaly."""
    kept, long_, clean = [], 0, 0
    for name, path in items:
        with open(path, "rb") as f:
            raw = f.read()
        if raw.count(b"\n") - 1 > MAX_LEN:  # Exclude header line from point count
            long_ += 1
        elif not ANOMALY.search(raw):
            clean += 1
        else:
            kept.append(name)
    return kept, long_, clean


def load_series(path):
    """Loads raw univariate values and binary anomaly labels following the reference eval_anomaly.py reader."""
    df = pd.read_csv(path).dropna()
    x = df.iloc[:, 0:-1].values.astype(float)
    if x.shape[1] != 1:
        raise ValueError("%d value columns, univariate expected" % x.shape[1])
    return x.reshape(-1), df.iloc[:, -1].astype(int).to_numpy()


def strided(x, stride):
    """Extracts contiguous strided windows of length WINDOW along with their starting point indices."""
    v = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::stride]
    return np.ascontiguousarray(v), np.arange(len(v)) * stride


def point_scores(win_scores, starts, n):
    """Maps window-level anomaly scores to point-level scores via center interpolation and MinMax scaling."""
    # At stride=1, this reproduces the reference padding in knn.py:281-288.
    s = np.interp(np.arange(n, dtype=float), starts + WINDOW // 2, win_scores)
    return MinMaxScaler().fit_transform(s.reshape(-1, 1)).ravel()


def their_knn(repo, X, metric):
    """Computes k-th nearest neighbor anomaly scores using the reference KNN detector (method='largest')."""
    return common.their_knn(repo, X, metric, min(K_NN, len(X) - 1))


def their_metrics(repo, score, label):
    """Evaluates point-level anomaly scores with reference VUS-PR/VUS-ROC (buffer 2*WINDOW) and AUC-PR/AUC-ROC."""
    return common.their_anomaly_metrics(repo, score, label, WINDOW)


def digitize(Y, e):
    """Quantizes projected coordinates Y against epoch e's breakpoints, matching the C library's digitize()."""
    return np.stack(
        [
            np.searchsorted(e["bkpt"][j, : e["alphabet"][j] - 1], Y[:, j], side="left")
            for j in range(Y.shape[1])
        ],
        axis=1,
    )


def kth_epochs(word_of, ep, n_epochs, k_nn):
    """Computes each window's k_nn-th nearest L1 symbolic distance by evaluating cross-epoch pairs in the older epoch."""
    n = len(ep)
    best = np.full((n, k_nn), np.inf)

    def merge(rows, d):
        """Retains the k_nn smallest candidate distances per window across epoch comparisons."""
        if d.shape[1] < k_nn:
            d = np.hstack([d, np.full((len(d), k_nn - d.shape[1]), np.inf)])
        best[rows] = np.partition(np.hstack([best[rows], d]), k_nn - 1, axis=1)[
            :, :k_nn
        ]

    for e in range(n_epochs):
        S, L = np.flatnonzero(ep == e), np.flatnonzero(ep > e)
        if len(S) == 0:
            continue
        WS = word_of(e, S)
        tree = NearestNeighbors(metric="l1").fit(WS)
        merge(S, tree.kneighbors(WS, n_neighbors=min(k_nn + 1, len(S)))[0][:, 1:])
        if len(L):
            WL = word_of(e, L)
            merge(L, tree.kneighbors(WL, n_neighbors=min(k_nn, len(S)))[0])
            merge(
                S,
                NearestNeighbors(metric="l1")
                .fit(WL)
                .kneighbors(WS, n_neighbors=min(k_nn, len(L)))[0],
            )
    # The k-th smallest distance is invariant to tie-breaking, matching the reference KNN score.
    return best.max(axis=1)


def encoder(warmup, ring, theta):
    """Instantiates an Online SPARTAN encoder on raw (unnormalized) windows so level and amplitude anomalies persist."""
    return osp.Encoder(
        WINDOW,
        W,
        W * int(np.log2(ALPHA)),
        lamda=LAM,
        stride=WINDOW,
        warmup=warmup,
        ring_window=ring,
        theta_threshold_deg=theta,
        **dict(common.OURS_UCR, window_znorm=False),
    )


def evaluate(job):
    """Evaluates Online SPARTAN and all anomaly-detection baselines on one univariate series."""
    name, cfg, args = job
    repo = args.spartan_repo
    raw, label = load_series(os.path.join(args.tsb_dir, name))
    sd = raw.std()
    if sd == 0:
        return [common.row(TASK, name, cfg, error="constant series")]
    n = len(raw)
    if n < WINDOW + args.stride * (W + 4):
        return [common.row(TASK, name, cfg, error="too short for %d windows" % (W + 4))]
    # Reference baselines use whole-series z-normalization (eval_anomaly.py:110); ours uses raw windows to avoid lookahead.
    X, starts = strided((raw - raw.mean()) / sd, args.stride)
    Xr = strided(raw, args.stride)[0]
    n_win = len(X)
    warmup = min(
        512, max(W + 4, n_win // 2)
    )  # Guarantee at least half of all windows stream
    ring = max(W + 4, warmup)
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        """Appends one formatted measurement row to this job's result list."""
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def scored(method, form, win_scores, seconds):
        """Converts window scores to point scores and records all four anomaly-detection metrics."""
        for metric, value in their_metrics(
            repo, point_scores(win_scores, starts, n), label
        ).items():
            add(method, form, metric, value, seconds)

    def guarded(method, fn):
        """Isolates per-method failures into an error row so remaining methods still complete."""
        try:
            fn()
        except Exception as exc:
            rows.append(
                common.row(
                    TASK, name, cfg, method, error="%s: %s" % (type(exc).__name__, exc)
                )
            )

    add("-", "-", "n_windows", n_win)
    add("-", "-", "warmup", warmup)
    # Warm-up windows initialize the first basis without emitting words, then reappear in the encoded stream.
    frames = np.vstack([Xr[:warmup], Xr]).reshape(-1)

    def online(theta):
        """Encodes the stream with Online SPARTAN at threshold theta and scores anomalies via cross-epoch L1 KNN."""
        method = "online_t%g" % theta
        t = common.timer()
        rep = encoder(warmup, ring, theta).encode(frames)
        if len(rep.words) != n_win:
            raise RuntimeError("%d words for %d windows" % (len(rep.words), n_win))
        words, ep = rep.words.astype(np.int64), rep.epoch_of
        # Verify that Python-side re-quantization reproduces the C library's words up to floating-point boundary ties.
        for e in np.unique(ep):
            ix = np.flatnonzero(ep == e)
            Ye = Xr[ix] @ rep.epochs[e]["basis"].T
            off = digitize(Ye, rep.epochs[e]) != words[ix]
            if off.any():
                cuts = rep.epochs[e]["bkpt"]
                near = [
                    np.min(
                        np.abs(cuts[j, : rep.epochs[e]["alphabet"][j] - 1] - Ye[i, j])
                    )
                    for i, j in zip(*np.nonzero(off))
                ]
                if max(near) > 1e-9 * (1 + np.abs(Ye).max()):
                    raise RuntimeError(
                        "recut differs from the C's words in epoch %d" % e
                    )

        def word_of(e, idx):
            """Returns words for window indices idx expressed in epoch e's basis and dictionary."""
            out = words[idx].copy()
            later = ep[idx] != e
            if later.any():
                out[later] = digitize(
                    Xr[idx[later]] @ rep.epochs[e]["basis"].T, rep.epochs[e]
                )
            return out

        kth = kth_epochs(word_of, ep, len(rep.epochs), min(K_NN, n_win - 1))
        seconds = t()
        new = [e for e in rep.epochs if e["type"] in (1, 2)]
        add(method, "-", "epochs_t1", sum(e["type"] == 1 for e in new))
        add(method, "-", "epochs_t2", sum(e["type"] == 2 for e in new))
        add(method, "-", "worst_noise_deg", np.degrees(rep.stats["worst_noise"]))
        scored(method, "search", kth, seconds)

    for theta in common.THETAS:
        guarded("online_t%g" % theta, lambda: online(theta))

    def offline():
        """Evaluates the single-epoch offline variant by warming up on all windows before encoding the second copy."""
        t = common.timer()
        off = encoder(n_win, max(16, n_win), common.THETA).encode(
            np.vstack([Xr, Xr]).reshape(-1)
        )
        kth = their_knn(repo, off.words.astype(np.int64), "l1")
        add("offline", "-", "epochs", len(off.epochs))
        scored("offline", "search", kth, t())

    guarded("offline", offline)

    def spartan(method, fit_on):
        """Fits reference offline SPARTAN on fit_on and scores anomalies via L1 KNN on its symbolic words."""
        t = common.timer()
        clf = common.spartan_fit(repo, fit_on, cfg)
        scored(method, "l1", their_knn(repo, common.spartan_words(clf, X), "l1"), t())

    # Compare against offline SPARTAN fitted on all windows (batch) and on warm-up windows only (static).
    guarded("spartan_batch", lambda: spartan("spartan_batch", X))
    guarded("spartan_static", lambda: spartan("spartan_static", X[:warmup]))

    def their_words(method):
        """Encodes all strided windows with reference SAX or SFA and scores anomalies via L1 KNN."""
        t = common.timer()
        scored(
            method,
            "l1",
            their_knn(repo, common.their_anomaly_words(repo, method, cfg, X), "l1"),
            t(),
        )

    guarded("sax", lambda: their_words("sax"))
    guarded("sfa", lambda: their_words("sfa"))

    def ed():
        """Scores anomalies directly on the z-normalized windows using exact Euclidean KNN."""
        t = common.timer()
        scored("ed", "-", their_knn(repo, X, "minkowski"), t())

    guarded("ed", ed)
    return rows


def main():
    """Parses CLI arguments, screens eligible univariate series, and dispatches Task 3a."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--archive", choices=("tsb-uad", "tsb-ad-u"), required=True)
    ap.add_argument("--tsb-dir", **common.from_env("TSB_DIR"))
    ap.add_argument(
        "--stride", type=int, default=25, help="points between window starts"
    )
    args = ap.parse_args()
    items = find_series(args.archive, args.tsb_dir, args.datasets)
    names, long_, clean = screen(items)
    print(
        "series  %d found, %d kept  (%d longer than 10^6 points, %d without anomalies)"
        % (len(items), len(names), long_, clean)
    )
    cfg = dict(common.config(W, ALPHA, LAM, True, True))
    cfg["tag"] += "_s%d" % args.stride
    common.run_task(TASK, names, [cfg], evaluate, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
