#!/usr/bin/env python3
"""Task 3a: univariate anomaly detection (TSB-UAD, TSB-AD-U), KNN on the words of strided windows."""

import argparse
import importlib
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import onlinespartan as osp  # noqa: E402

TASK = "task3a"
WINDOW, W, ALPHA, LAM = (
    100,
    16,
    16,
    0.5,
)  # the authors' anomaly setting (configs/spartan_anomaly.json)
K_NN = 50  # neighbours, 'largest' (eval_anomaly.py:121)
MAX_LEN = 10**6  # longer series are skipped (main.py:117)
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
)  # main.py:84
ANOMALY = re.compile(rb",\s*1(\.0*)?\s*(\r?\n|$)")  # a line whose last field is label 1


def find_series(archive, root, only=None):
    """[(name, path)]: TSB-UAD <collection>/<file>.out, TSB-AD-U <file>.csv; only filters by collection or file name."""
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
    """Keeps what the authors keep (at most MAX_LEN points) and what can be scored (some label 1), read as bytes."""
    kept, long_, clean = [], 0, 0
    for name, path in items:
        with open(path, "rb") as f:
            raw = f.read()
        if (
            raw.count(b"\n") - 1 > MAX_LEN
        ):  # header line: read_csv takes it as column names
            long_ += 1
        elif not ANOMALY.search(raw):
            clean += 1
        else:
            kept.append(name)
    return kept, long_, clean


def load_series(path):
    """(values, labels) exactly as eval_anomaly.py:105-110 reads them, values not yet normalised."""
    df = pd.read_csv(path).dropna()
    x = df.iloc[:, 0:-1].values.astype(float)
    if x.shape[1] != 1:
        raise ValueError("%d value columns, univariate expected" % x.shape[1])
    return x.reshape(-1), df.iloc[:, -1].astype(int).to_numpy()


def strided(x, stride):
    """(n_windows, WINDOW) copy and the start of each window."""
    v = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::stride]
    return np.ascontiguousarray(v), np.arange(len(v)) * stride


def point_scores(win_scores, starts, n):
    """Window score at the window's centre, linear in between, MinMax; at stride 1 exactly their padding (knn.py:281-288)."""
    s = np.interp(np.arange(n, dtype=float), starts + WINDOW // 2, win_scores)
    return MinMaxScaler().fit_transform(s.reshape(-1, 1)).ravel()


def their_knn(repo, X, metric):
    """Their KNN detector (largest, k = K_NN), distance to the K_NN-th other row."""
    common.theirs(repo)
    KNN = importlib.import_module("benchmark.anomaly_detection.knn").KNN
    k = min(K_NN, len(X) - 1)
    return np.asarray(
        KNN(n_neighbors=k, method="largest", n_jobs=1, metric=metric)
        .fit(X)
        .decision_scores_,
        dtype=float,
    )


def their_metrics(repo, score, label):
    """VUS through their generate_curve (Python, as get_metrics: metrics.py:29); AUCs are the sklearn calls theirs makes."""
    common.theirs(repo)
    bm = importlib.import_module("benchmark.anomaly_detection.evaluation.basic_metrics")
    vus_roc, vus_pr = bm.generate_curve(label, score, 2 * WINDOW)[6:8]
    return dict(
        vus_pr=float(vus_pr),
        vus_roc=float(vus_roc),
        auc_pr=float(average_precision_score(label, score)),
        auc_roc=float(roc_auc_score(label, score)),
    )


def digitize(Y, e):
    """Letters of projections Y (n, k) in epoch e's dictionary: cut points strictly below y, as spartan.c digitize."""
    return np.stack(
        [
            np.searchsorted(e["bkpt"][j, : e["alphabet"][j] - 1], Y[:, j], side="left")
            for j in range(Y.shape[1])
        ],
        axis=1,
    )


def kth_epochs(word_of, ep, n_epochs, k_nn):
    """Distance from every window to its k_nn-th nearest other window, L1 on letters, each pair in the older of its two epochs."""
    # epoch e asked by itself (own 0 dropped), its later windows recut into e ask it, and it asks them: every pair once from each end
    n = len(ep)
    best = np.full((n, k_nn), np.inf)

    def merge(rows, d):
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
    # the k-th of a multiset does not depend on how ties were broken: this is what their KNN returns
    return best.max(axis=1)


def encoder(warmup, ring, theta):
    """Ours on raw windows: level and amplitude stay in the letters; search is then the only cross-epoch bound."""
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
    """One series: its results rows."""
    name, cfg, args = job
    repo = args.spartan_repo
    raw, label = load_series(os.path.join(args.tsb_dir, name))
    sd = raw.std()
    if sd == 0:
        return [common.row(TASK, name, cfg, error="constant series")]
    n = len(raw)
    if n < WINDOW + args.stride * (W + 4):
        return [common.row(TASK, name, cfg, error="too short for %d windows" % (W + 4))]
    X, starts = strided(
        (raw - raw.mean()) / sd, args.stride
    )  # theirs: the whole series z-normed (eval_anomaly.py:110)
    Xr = strided(raw, args.stride)[
        0
    ]  # ours: raw, so nothing comes from the series' future
    n_win = len(X)
    warmup = min(512, max(W + 4, n_win // 2))  # at least half the windows always stream
    ring = max(W + 4, warmup)
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def scored(method, form, win_scores, seconds):
        for metric, value in their_metrics(
            repo, point_scores(win_scores, starts, n), label
        ).items():
            add(method, form, metric, value, seconds)

    def guarded(method, fn):
        """fn() writes its own rows; if it raises, one error row instead and the other methods go on."""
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
    frames = np.vstack([Xr[:warmup], Xr]).reshape(
        -1
    )  # warm-up windows fit the first basis and get no words: they come again

    def online(theta):
        method = "online_t%g" % theta
        t = common.timer()
        rep = encoder(warmup, ring, theta).encode(frames)
        if len(rep.words) != n_win:
            raise RuntimeError("%d words for %d windows" % (len(rep.words), n_win))
        words, ep = rep.words.astype(np.int64), rep.epoch_of
        for e in np.unique(
            ep
        ):  # the C's words cut again here must agree, but for a projection sitting on a cut point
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
        t = common.timer()
        off = encoder(n_win, max(16, n_win), common.THETA).encode(
            np.vstack([Xr, Xr]).reshape(-1)
        )
        kth = their_knn(repo, off.words.astype(np.int64), "l1")  # one epoch: plain KNN
        add("offline", "-", "epochs", len(off.epochs))  # must be 1
        scored("offline", "search", kth, t())

    guarded("offline", offline)

    def spartan(method, fit_on):
        t = common.timer()
        clf = common.spartan_fit(repo, fit_on, cfg)
        scored(method, "l1", their_knn(repo, common.spartan_words(clf, X), "l1"), t())

    guarded("spartan_batch", lambda: spartan("spartan_batch", X))
    guarded("spartan_static", lambda: spartan("spartan_static", X[:warmup]))

    def their_words(method):
        # each window an instance of length WINDOW: every method sees the same strided windows, at stride 1 their sliding set
        t = common.timer()
        common.theirs(repo)
        module, cls_name = common.THEIR_CLASSIFIERS[method]
        cls = getattr(
            importlib.import_module("TSB_Symbolic.onennclassifier." + module), cls_name
        )
        kw = common.their_config(
            repo, "sax_anomaly.json", cfg
        )  # the SFA run uses it too (Section5_5_run_anomaly.sh)
        if method == "sfa":
            kw["n_jobs"] = 1
        clf = cls(**kw).fit(X, np.zeros(n_win))
        Wd = clf.train_words_bps if method == "sax" else clf.train_word_indices
        scored(
            method,
            "l1",
            their_knn(repo, np.asarray(Wd)[:, 0, :].astype(np.int64), "l1"),
            t(),
        )

    guarded("sax", lambda: their_words("sax"))
    guarded("sfa", lambda: their_words("sfa"))

    def ed():
        t = common.timer()
        scored("ed", "-", their_knn(repo, X, "minkowski"), t())

    guarded("ed", ed)
    return rows


def main():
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
