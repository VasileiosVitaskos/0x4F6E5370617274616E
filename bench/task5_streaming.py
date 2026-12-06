#!/usr/bin/env python3
"""Task 5: what streaming buys: memory, time and tracking against a rebuilt batch (part uni); a change seen only jointly and the cost of channels (part multi)."""

import argparse
import os
import sys

import numpy as np
from scipy.linalg import subspace_angles

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import synthetic  # noqa: E402
import task4_indexing as t4  # noqa: E402
import task3a_anomaly as t3  # noqa: E402

import onlinespartan as osp  # noqa: E402

TASK = "task5"
W, ALPHA, LAM, THETA = 8, 4, 0.5, 35.0  # task 4's main configuration
WINDOW, STRIDE, WARMUP = 100, 25, 512
CHECKPOINTS = 20
MAX_TIMED = 50  # rebuilds timed per stream at most, evenly spread; a flat stream can open thousands of epochs (task 3, NASA A-1)
OFFLINE_THETA = 89.9  # [deg] a rebuild keeps one basis, as task 4's OFFSPARTAN
CHANNELS = (1, 2, 4, 8)
CHANNEL_POINTS = 120_000  # [points] per channel in the cost-of-channels runs
MULTI = ["correlation/change", "correlation/none"] + [
    "channels/d%d" % d for d in CHANNELS
]


def settings(d=1, warmup=WARMUP, ring=WARMUP, theta=THETA):
    return dict(
        window=WINDOW,
        components=W,
        total_bits=W * int(np.log2(ALPHA)),
        lamda=LAM,
        stride=STRIDE,
        warmup=warmup,
        ring_window=ring,
        theta_threshold_deg=theta,
        channels=d,
        **common.OURS_UCR,
    )


def encode(x, rebase="pca", **kw):
    """(Representation, seconds) of the whole stream in one C call per epoch."""
    t = common.timer()
    rep = osp.encode(x, settings(x.shape[1] if x.ndim == 2 else 1, **kw), rebase=rebase)
    return rep, t()


def state_bytes(x, rebase):
    """(bytes during the warm-up, bytes after it) of the C state, from a stream fed one window past the warm-up."""
    d = x.shape[1] if x.ndim == 2 else 1
    frames = x.reshape(len(x), d)
    with osp.Stream(osp.settings_text(settings(d)), rebase=rebase) as s:
        warm = s.bytes()
        for i in range(WARMUP + 1):
            s.push(
                frames[i * STRIDE : i * STRIDE + WINDOW].T.reshape(-1)
            )  # channel after channel, as the C unfolds a window
        return warm, s.bytes()


def epoch_bytes(rep):
    """Bytes each epoch adds outside the C: a dictionary, plus a basis when the basis is new (type 0 and 2)."""
    k, m = rep.epochs[0]["basis"].shape
    dictionary = (
        k * 8
        + 2 * k * np.dtype(osp.C_INT).itemsize
        + k * rep.epochs[0]["bkpt"].shape[1] * 8
    )  # ev, bits, alphabet, cuts
    return [dictionary + (k * m * 8 if e["type"] != 1 else 0) for e in rep.epochs]


def znormed_windows(x):
    Wn = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::STRIDE]
    Z = Wn - Wn.mean(axis=1, keepdims=True)
    return Z / (np.sqrt((Z * Z).mean(axis=1, keepdims=True)) + 1e-12)


def exact_basis(Z):
    """Top W directions of the centred windows: the exact PCA of the recent data."""
    return np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)[2][:W]


def evaluate_uni(job):
    """One long stream: memory, time per window against two rebuilt batches, and the angle to the exact PCA, at CHECKPOINTS points."""
    name, cfg, args = job
    x = (
        synthetic.make(name.split("/", 1)[1])[0]
        if name.startswith("synthetic/")
        else t3.load_series(os.path.join(args.tsb_dir, name))[0]
    )
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    rep, seconds = encode(x)
    n_win = WARMUP + len(rep.words)
    first = np.array([e["first_window"] for e in rep.epochs])
    add("-", "-", "n_windows", n_win)
    add("online_t%g" % THETA, "-", "seconds_per_window", seconds / n_win, seconds)
    add("online_t%g" % THETA, "-", "epochs_t1", sum(e["type"] == 1 for e in rep.epochs))
    add("online_t%g" % THETA, "-", "epochs_t2", sum(e["type"] == 2 for e in rep.epochs))
    add("online_t%g" % THETA, "-", "noise_deg", np.degrees(rep.stats["worst_noise"]))
    for rebase in ("pca", "oja"):
        warm, steady = state_bytes(x, rebase)
        add("online_t%g_%s" % (THETA, rebase), "-", "state_bytes_warmup", warm)
        add("online_t%g_%s" % (THETA, rebase), "-", "state_bytes", steady)

    # the batch rebuilt at the moments we open epochs, on all data so far or on our ring only; timed is the fit alone (our C, same PCA),
    # a lower bound for the batch: a real rebuild also encodes the whole index again
    t_all = t_ring = 0.0
    moments = rep.epochs[1:]
    timed = (
        [
            moments[i]
            for i in np.unique(
                np.linspace(0, len(moments) - 1, min(MAX_TIMED, len(moments))).astype(
                    int
                )
            )
        ]
        if moments
        else []
    )
    for e in timed:
        upto = (
            e["first_window"] * STRIDE + WINDOW - STRIDE
        )  # points of the windows seen so far
        prefix = x[:upto]
        n_seen = 1 + (len(prefix) - WINDOW) // STRIDE
        _, s_all = encode(
            prefix, warmup=n_seen, ring=WARMUP, theta=OFFLINE_THETA
        )  # every window seen is warm-up: the fit, no words
        ring_pts = x[max(0, upto - (WARMUP - 1) * STRIDE - WINDOW) : upto]
        _, s_ring = encode(
            ring_pts,
            warmup=1 + (len(ring_pts) - WINDOW) // STRIDE,
            ring=WARMUP,
            theta=OFFLINE_THETA,
        )
        t_all += s_all
        t_ring += s_ring
    scale = (
        len(moments) / len(timed) if timed else 0.0
    )  # all rebuilds from the timed ones when there are more than MAX_TIMED
    t_all, t_ring = t_all * scale, t_ring * scale
    add("-", "-", "rebuilds_timed", len(timed))
    # fits only: writing the words, which the batch pays as well, is not added to it
    add("batch_all", "-", "rebuild_seconds", t_all, t_all)
    add("batch_ring", "-", "rebuild_seconds", t_ring, t_ring)
    add("-", "-", "rebuilds", len(rep.epochs) - 1)

    # memory and tracking at the checkpoints
    Z = znormed_windows(x)
    S = {
        r["method"].rsplit("_", 1)[1]: float(r["value"])
        for r in rows
        if r["metric"] == "state_bytes"
    }
    per_epoch = np.array(epoch_bytes(rep))
    edges = np.linspace(WARMUP, n_win, CHECKPOINTS + 1).astype(int)[1:]
    for c, t in enumerate(edges, 1):
        tag = "_t%02d" % c
        e_now = (
            int(np.searchsorted(first, t - 1, side="right")) - 1
        )  # the epoch that wrote window t - 1
        add("-", "-", "window" + tag, t)
        for rebase in ("pca", "oja"):
            add(
                "online_t%g_%s" % (THETA, rebase),
                "-",
                "bytes" + tag,
                S[rebase] + per_epoch[: e_now + 1].sum(),
            )
        add(
            "batch", "-", "bytes" + tag, ((t - 1) * STRIDE + WINDOW) * 8
        )  # the raw points of the windows seen, kept once, to rebuild from
        exact = exact_basis(Z[max(0, t - WARMUP) : t])
        for method, e in (("online_t%g" % THETA, e_now), ("static", 0)):
            theta = np.sort(
                np.degrees(subspace_angles(rep.epochs[e]["basis"].T, exact.T))
            )  # all W principal angles, smallest first
            for i, a in enumerate(theta, 1):
                add(method, "-", "angle%d_deg%s" % (i, tag), a)
    return rows


def evaluate_multi(job):
    """correlation/*: epochs of the shared basis and of one stream per channel; channels/d*: time and bytes per build."""
    name, cfg, args = job
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    kind, what = name.split("/")
    if kind == "correlation":
        X, changes = synthetic.make_correlation(change=what == "change")
        rep, s = encode(X)
        t2 = [e["first_window"] for e in rep.epochs if e["type"] == 2]
        add("shared", "-", "epochs_t2", len(t2), s)
        add("shared", "-", "epochs_t1", sum(e["type"] == 1 for e in rep.epochs))
        if changes:
            cw = changes[0] // STRIDE
            after = [w - cw for w in t2 if w >= cw]
            add("-", "-", "change_window", cw)
            add("shared", "-", "delay_windows", after[0] if after else -1)
            add(
                "shared", "-", "settled_windows", after[-1] if after else -1
            )  # last epoch the change opened
        per = [encode(X[:, c])[0] for c in range(X.shape[1])]
        add(
            "per_channel",
            "-",
            "epochs_t2",
            sum(e["type"] == 2 for r in per for e in r.epochs),
        )
        add(
            "per_channel",
            "-",
            "epochs_t1",
            sum(e["type"] == 1 for r in per for e in r.epochs),
        )
        for i, w in enumerate(t2, 1):
            add("shared", "-", "epoch_window_%02d" % i, w)
        return rows
    d = int(what[1:])
    X = np.column_stack(
        [synthetic.make("stationary", CHANNEL_POINTS, seed=c)[0] for c in range(d)]
    )
    for rebase in ("pca", "oja"):
        rep, s = encode(X, rebase=rebase)
        n_win = WARMUP + len(rep.words)
        add(rebase, "-", "seconds_per_window", s / n_win, s)
        add(rebase, "-", "state_bytes", state_bytes(X, rebase)[1])
        add(rebase, "-", "epochs", len(rep.epochs))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--part", choices=("uni", "multi"), required=True)
    ap.add_argument(
        "--tsb-dir",
        default=os.environ.get("TSB_DIR"),
        help="part uni, TSB-UAD; default: $TSB_DIR",
    )
    ap.add_argument(
        "--source",
        choices=("all", "real", "synthetic"),
        default="all",
        help="part uni: which streams",
    )
    args = ap.parse_args()
    cfg = dict(common.config(W, ALPHA, LAM, True, True))
    cfg["tag"] += "_s%d" % STRIDE
    if args.part == "uni":
        real = (
            t4.long_series(args.tsb_dir)
            if args.tsb_dir and args.source != "synthetic"
            else []
        )
        names = real + (
            ["synthetic/" + k for k in synthetic.KINDS] if args.source != "real" else []
        )
        n_fam = len({n.split("/")[0] for n in real})
        print(
            "series  %d real (%d families, as task 4) + %d synthetic"
            % (len(real), n_fam, len(names) - len(real))
        )
        worker = evaluate_uni
    else:
        names, worker = MULTI, evaluate_multi
        print(
            "runs  %d  (correlation change and control, channels %s)"
            % (len(names), ", ".join(map(str, CHANNELS)))
        )
    if args.datasets:
        names = [n for n in names if n in args.datasets]
    common.run_task(TASK, names, [cfg], worker, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
