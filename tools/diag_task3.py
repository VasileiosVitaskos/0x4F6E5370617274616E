#!/usr/bin/env python3
"""Task 3a diagnosis of single series: words per epoch, edge letters, and why the KNN score is constant."""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import common  # noqa: E402
import task3a_anomaly as t3  # noqa: E402


def diagnose(name, path, args):
    raw, _ = t3.load_series(path)
    n = len(raw)
    X, _ = t3.strided((raw - raw.mean()) / raw.std(), args.stride)
    Xr = t3.strided(raw, args.stride)[0]
    n_win = len(X)
    warmup = min(512, max(t3.W + 4, n_win // 2))  # as task3a evaluate
    ring = max(t3.W + 4, warmup)
    k_nn = min(t3.K_NN, n_win - 1)
    print("%s  points %d  windows %d  warm-up %d  stride %d  θ %g" % (name, n, n_win, warmup, args.stride, args.theta))

    rep = t3.encoder(warmup, ring, args.theta).encode(np.vstack([Xr[:warmup], Xr]).reshape(-1))
    words, ep = rep.words.astype(np.int64), rep.epoch_of
    print("epoch  type  windows  distinct words  edge letters")
    for e, info in enumerate(rep.epochs):
        ix = np.flatnonzero(ep == e)
        if len(ix) == 0:
            print("%5d  %4s  %7d  %14s  %12s" % (e, info["type"] or "-", 0, "-", "-"))
            continue
        Wd = words[ix]
        top = rep.epochs[e]["alphabet"] - 1  # last cell per component
        edge = ((Wd == 0) | (Wd == top)).mean()  # letters in cell 0 or alphabet-1
        print("%5d  %4s  %7d  %14d  %11.0f%%" % (e, info["type"] or "-", len(ix), len(np.unique(Wd, axis=0)), 100 * edge))

    def word_of(e, idx):
        # same as task3a: a later window recut into the older epoch e
        out = words[idx].copy()
        later = ep[idx] != e
        if later.any():
            out[later] = t3.digitize(Xr[idx[later]] @ rep.epochs[e]["basis"].T, rep.epochs[e])
        return out

    kth = t3.kth_epochs(word_of, ep, len(rep.epochs), k_nn)
    print("score   distinct values %d / %d   min %.3f  max %.3f" % (len(np.unique(kth)), n_win, kth.min(), kth.max()))
    print("k-th neighbour distance 0 in %d / %d windows (k = %d)" % ((kth == 0).sum(), n_win, k_nn))

    clf = common.spartan_fit(args.spartan_repo, X[:warmup], dict(common.config(t3.W, t3.ALPHA, t3.LAM, True, True)))
    Ws = np.asarray(common.spartan_words(clf, X)).astype(np.int64)
    ks = t3.their_knn(args.spartan_repo, Ws, "l1")
    print("static  distinct words %d   distinct score values %d / %d" % (len(np.unique(Ws, axis=0)), len(np.unique(ks)), n_win))
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("series", nargs="+", help="TSB-UAD <collection>/<file>, the file's extension may be left out")
    ap.add_argument("--tsb-dir", **common.from_env("TSB_DIR"))
    ap.add_argument("--spartan-repo", **common.from_env("SPARTAN_REPO"))
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--theta", type=float, default=45.0, help="[deg] as the old base run")
    args = ap.parse_args()
    items = t3.find_series("tsb-uad", args.tsb_dir)
    for q in args.series:
        hit = [(n, p) for n, p in items if n == q or n.startswith(q + ".")]
        if len(hit) != 1:
            print("%s: %d files match, expected 1" % (q, len(hit)))
            continue
        diagnose(*hit[0], args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
