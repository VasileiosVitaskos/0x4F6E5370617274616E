#!/usr/bin/env python3
"""Task 3b: multivariate anomaly detection (TSB-AD-M, d <= 8), one shared basis against one ONSPARTAN per channel."""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import task3a_anomaly as t3  # noqa: E402

import onlinespartan as osp  # noqa: E402

TASK = "task3b"
WINDOW, W, ALPHA, LAM, K_NN = t3.WINDOW, t3.W, t3.ALPHA, t3.LAM, t3.K_NN
THETA = 35.0  # [deg] the main one only: 3b compares bases, not thresholds
MAX_D = 8
ALARMS = (0.5, 1.0, 2.0)  # alarms = q * labelled points, for the 2x2 tables
EPS = 1e-12  # SPARTAN_EPS, spartan.h:16


def screen(items):
    """Keeps d <= MAX_D, at most MAX_LEN points and some label 1; reads bytes, as task3a screen."""
    kept, wide, long_, clean = [], 0, 0, 0
    for name, path in items:
        with open(path, "rb") as f:
            raw = f.read()
        d = raw[: raw.index(b"\n")].count(b",")  # header: d channels, then the label
        if d > MAX_D:
            wide += 1
        elif raw.count(b"\n") - 1 > t3.MAX_LEN:
            long_ += 1
        elif not t3.ANOMALY.search(raw):
            clean += 1
        else:
            kept.append(name)
    return kept, wide, long_, clean


def load_series(path):
    """(values (n, d), labels) as TSB-AD reads them: last column the label."""
    df = pd.read_csv(path).dropna()
    return df.iloc[:, :-1].values.astype(float), df.iloc[:, -1].astype(int).to_numpy()


def znormed(Xw):
    """(n_win, d, WINDOW) windows, each channel slice z-normed as znorm_row (divide by m, + EPS)."""
    Z = Xw - Xw.mean(axis=2, keepdims=True)
    return Z / (np.sqrt((Z * Z).mean(axis=2, keepdims=True)) + EPS)


def encoder(warmup, ring):
    return osp.Encoder(
        WINDOW,
        W,
        W * int(np.log2(ALPHA)),
        lamda=LAM,
        stride=WINDOW,
        warmup=warmup,
        ring_window=ring,
        theta_threshold_deg=THETA,
        **common.OURS_UCR,  # window_znorm = true
    )


def encode(Xw, warmup, ring):
    """Xw (n_win, d, WINDOW) raw -> Representation; warm-up windows come first once more, as task3a."""
    rows = np.concatenate([Xw[:warmup], Xw])
    frames = rows.transpose(0, 2, 1).reshape(
        -1, Xw.shape[1]
    )  # (rows * WINDOW, d): stride = WINDOW cuts them back
    rep = encoder(warmup, ring).encode(frames)
    if len(rep.words) != len(Xw):
        raise RuntimeError("%d words for %d windows" % (len(rep.words), len(Xw)))
    return rep


def recut(rep, Zf, e, idx):
    """Letters of the z-normed flat windows Zf[idx] in epoch e of rep."""
    return t3.digitize(Zf[idx] @ rep.epochs[e]["basis"].T, rep.epochs[e])


def check(rep, Zf):
    """The C's words cut again here must agree, but for a projection sitting on a cut point (as task3a)."""
    words, ep = rep.words.astype(np.int64), rep.epoch_of
    for e in np.unique(ep):
        ix = np.flatnonzero(ep == e)
        Ye = Zf[ix] @ rep.epochs[e]["basis"].T
        off = t3.digitize(Ye, rep.epochs[e]) != words[ix]
        if off.any():
            cuts = rep.epochs[e]["bkpt"]
            near = [
                np.min(np.abs(cuts[j, : rep.epochs[e]["alphabet"][j] - 1] - Ye[i, j]))
                for i, j in zip(*np.nonzero(off))
            ]
            if max(near) > 1e-9 * (1 + np.abs(Ye).max()):
                raise RuntimeError("recut differs from the C's words in epoch %d" % e)


def kth_shared(rep, Zf, k_nn):
    """One stream: task3a's kth_epochs over its epochs."""
    words, ep = rep.words.astype(np.int64), rep.epoch_of

    def word_of(e, idx):
        out = words[idx].copy()
        later = ep[idx] != e
        if later.any():
            out[later] = recut(rep, Zf, e, idx[later])
        return out

    return t3.kth_epochs(word_of, ep, len(rep.epochs), k_nn)


def kth_per_channel(reps, Zs, k_nn):
    """Joined words of d streams; a pair lives in each channel's epoch of its earlier window."""
    # epochs are runs of time, so cutting time wherever any channel changes epoch gives segments in which
    # every channel sits in one epoch: a segment then plays an epoch's part in kth_epochs, unchanged
    eps = np.stack([r.epoch_of for r in reps], axis=1)  # (n_win, d)
    change = np.any(np.diff(eps, axis=0) != 0, axis=1)
    seg = np.concatenate([[0], np.cumsum(change)])
    first = np.flatnonzero(
        np.concatenate([[True], change])
    )  # first window of each segment
    words = [r.words.astype(np.int64) for r in reps]
    cache = {}  # (channel, epoch) -> (first row, letters of every later window in that epoch), each cut once

    def letters(c, e, idx):
        if (c, e) not in cache:
            start = np.flatnonzero(eps[:, c] == e)[0]
            cache[c, e] = (
                start,
                recut(reps[c], Zs[c], e, np.arange(start, len(eps))).astype(np.int16),
            )
        start, L = cache[c, e]
        return L[idx - start]

    def word_of(s, idx):
        parts = []
        for c in range(len(reps)):
            e = eps[first[s], c]
            out = words[c][idx].copy()
            later = eps[idx, c] != e
            if later.any():
                out[later] = letters(c, e, idx[later])
            parts.append(out)
        return np.hstack(parts)

    return t3.kth_epochs(word_of, seg, len(first), k_nn)


def events_of(label):
    """[(start, end)] of the runs of label 1, end exclusive."""
    edge = np.diff(np.concatenate([[0], label, [0]]))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def caught(score, events, n_alarms, order_tie):
    """Per event: did one of its points fall among the n_alarms highest scores (ties broken by order_tie)?"""
    rank = np.lexsort(
        (order_tie, -score)
    )  # highest score first, equal scores in a fixed random order
    flag = np.zeros(len(score), bool)
    flag[rank[:n_alarms]] = True
    return np.array([flag[a:b].any() for a, b in events])


def prepared(X, stride):
    """Windows of X (n, d) and what both methods share: (n_win, d, WINDOW) raw, z-normed, starts, warm-up, ring, k."""
    Xw = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(X, WINDOW, axis=0)[::stride]
    )
    n_win = len(Xw)
    warmup = min(512, max(W + 4, n_win // 2))  # as task3a
    return dict(
        Xw=Xw,
        Z=znormed(Xw),
        starts=np.arange(n_win) * stride,
        warmup=warmup,
        ring=max(W + 4, warmup),
        k_nn=min(K_NN, n_win - 1),
    )


def shared(p):
    """One stream over all channels -> (k-th neighbour distance per window, [Representation])."""
    rep = encode(p["Xw"], p["warmup"], p["ring"])
    Zf = p["Z"].reshape(
        len(p["Xw"]), -1
    )  # channel after channel, as the C unfolds a window
    check(rep, Zf)
    return kth_shared(rep, Zf, p["k_nn"]), [rep]


def per_channel(p):
    """One stream per channel, words joined -> (k-th neighbour distance per window, reps)."""
    d = p["Xw"].shape[1]
    reps = [encode(p["Xw"][:, c : c + 1], p["warmup"], p["ring"]) for c in range(d)]
    Zs = [p["Z"][:, c] for c in range(d)]
    for r, Zc in zip(reps, Zs):
        check(r, Zc)
    return kth_per_channel(reps, Zs, p["k_nn"]), reps


METHODS = (("shared", shared), ("per_channel", per_channel))


def evaluate(job):
    """One series: its results rows; its events go to <out>/events/<series>."""
    name, cfg, args = job
    repo = args.spartan_repo
    X, label = load_series(os.path.join(args.tsb_dir, name))
    n, d = X.shape
    if n < WINDOW + args.stride * (W + 4):
        return [common.row(TASK, name, cfg, error="too short for %d windows" % (W + 4))]
    p = prepared(X, args.stride)
    rows, scores = [], {}

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    add("-", "-", "channels", d)
    add("-", "-", "n_windows", len(p["Xw"]))
    add("-", "-", "warmup", p["warmup"])
    for method, fn in METHODS:
        t = common.timer()
        kth, reps = fn(p)
        seconds = t()
        scores[method] = t3.point_scores(kth, p["starts"], n)
        for metric, value in t3.their_metrics(repo, scores[method], label).items():
            add(method, "search", metric, value, seconds)
        new = [e for r in reps for e in r.epochs if e["type"] in (1, 2)]
        add(method, "-", "epochs_t1", sum(e["type"] == 1 for e in new))
        add(method, "-", "epochs_t2", sum(e["type"] == 2 for e in new))

    events = events_of(label)
    add("-", "-", "events", len(events))
    tie = np.random.default_rng(common.SEED).permutation(
        n
    )  # one order for both methods
    table = {}
    for q in ALARMS:
        alarms = max(1, int(round(q * label.sum())))
        sh, pc = (
            caught(scores[m], events, alarms, tie) for m in ("shared", "per_channel")
        )
        table[q] = (sh, pc)
        for cell, value in zip(
            "abcd",
            ((sh & pc).sum(), (sh & ~pc).sum(), (~sh & pc).sum(), (~sh & ~pc).sum()),
        ):
            add("-", "k%g" % q, cell, int(value))

    ev = pd.DataFrame(events, columns=["start", "end"])
    for q, (sh, pc) in table.items():
        ev["shared_k%g" % q], ev["per_channel_k%g" % q] = sh.astype(int), pc.astype(int)
    os.makedirs(os.path.join(args.out, "events"), exist_ok=True)
    ev.to_csv(os.path.join(args.out, "events", name), index=False)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--tsb-dir", **common.from_env("TSB_AD_M"))
    ap.add_argument(
        "--stride", type=int, default=10, help="points between window starts"
    )
    args = ap.parse_args()
    items = t3.find_series("tsb-ad-m", args.tsb_dir, args.datasets)
    names, wide, long_, clean = screen(items)
    print(
        "series  %d found, %d kept  (%d with more than %d channels, %d longer than 10^6 points, %d without anomalies)"
        % (len(items), len(names), wide, MAX_D, long_, clean)
    )
    cfg = dict(common.config(W, ALPHA, LAM, True, True))
    cfg["tag"] += "_s%d" % args.stride
    common.run_task(TASK, names, [cfg], evaluate, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
