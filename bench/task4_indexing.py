#!/usr/bin/env python3
"""Task 4: indexing with a lower bound: TLB and pruning on UCR (part ucr), TLB over time on long drifting streams (part drift)."""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import synthetic  # noqa: E402
import task3a_anomaly as t3  # noqa: E402
from task1_classification import encoder  # noqa: E402

import onlinespartan as osp  # noqa: E402

TASK = "task4"
ALPHAS = (2, 4, 8, 16)  # powers of 2: every letter a whole number of bits
WORDS = tuple(range(4, 11))  # eval_tlb.py's word lengths 4..10
MAIN = (8, 4)  # (w, alpha): 16 bits
LAM = 0.5  # eval_tlb.py:136
THETA = 35.0  # [deg]
FORMS = ("search", "box", "join")
WINDOW, STRIDE = 100, 25  # part drift
MIN_WINDOWS = 5_000  # part drift: real series at least this long
PER_FAMILY = (
    5  # part drift: the longest of each TSB-UAD family, so no family outweighs the rest
)
CHECKPOINTS = 20
OFFLINE_THETA = 89.9  # [deg] the C allows below 90 only; with one fit and no drift no angle gets there: checked, one epoch


def configs(profile):
    grid = [MAIN] if profile == "quick" else [(w, a) for a in ALPHAS for w in WORDS]
    return [common.config(w, a, LAM, True, True) for w, a in grid]


def tlb_ratio(LB, ED):
    """MINDIST / ED per pair; 0 / 0 counts as 1, as eval_tlb.py:195-198."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((LB == 0) & (ED == 0), 1.0, LB / ED)


def prune(LB, ED):
    """(series read per query, wrong answers): candidates by rising bound, stop once the next bound reaches the best true distance."""
    order = np.argsort(LB, axis=1, kind="stable")
    Ls, Es = np.take_along_axis(LB, order, axis=1), np.take_along_axis(
        ED, order, axis=1
    )
    best = np.minimum.accumulate(
        Es, axis=1
    )  # best true distance after reading the first j+1
    stop = Ls[:, 1:] >= best[:, :-1]
    read = np.where(stop.any(axis=1), stop.argmax(axis=1) + 1, LB.shape[1])
    found = best[np.arange(len(LB)), read - 1]
    wrong = int(np.sum(found > ED.min(axis=1) * (1 + 1e-9) + 1e-12))
    return read, wrong


def evaluate_ucr(job):
    """One dataset under one configuration: TLB on test x test (eval_tlb.py), exact 1-NN pruning of test against train."""
    name, cfg, args = job
    data = common.load_ucr(args.ucr_dir, name, args.spartan_repo)
    if data is None:
        return [common.row(TASK, name, cfg, error="missing files or gaps")]
    X_tr, y_tr, X_te, _ = data
    m = X_tr.shape[1]
    if cfg["k"] > m:
        return [common.row(TASK, name, cfg, error="k > m")]
    warmup, ring = common.ucr_warmup(len(X_tr))
    stream, X_tr, y_tr = common.ucr_stream(
        X_tr, y_tr, X_te, warmup
    )  # as task 1: warm-up, train, test
    n_tr, n_te = len(X_tr), len(X_te)
    train, test = np.arange(n_tr), np.arange(n_tr, n_tr + n_te)
    repo = args.spartan_repo
    rows, methods = (
        [],
        [],
    )  # methods: (method, form, pairs(i0, i1) -> test rows i0..i1 x all test, test x train, seconds)

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def guarded(method, fn):
        try:
            fn()
        except Exception as exc:
            rows.append(
                common.row(
                    TASK, name, cfg, method, error="%s: %s" % (type(exc).__name__, exc)
                )
            )

    add("-", "-", "n_train", n_tr)
    add("-", "-", "n_test", n_te)
    frames = stream.reshape(-1)

    def online():
        method = "online_t%g" % THETA
        t = common.timer()
        rep = encoder(cfg, m, warmup, ring, THETA).encode(frames)
        seconds = t()
        new = [e for e in rep.epochs if e["type"] in (1, 2)]
        add(method, "-", "epochs_t1", sum(e["type"] == 1 for e in new))
        add(method, "-", "epochs_t2", sum(e["type"] == 2 for e in new))
        for form in FORMS:
            fr = frames if form == "search" else None
            methods.append(
                (
                    method,
                    form,
                    lambda i0, i1, f=form, fr=fr: rep.distance(
                        test[i0:i1], test, form=f, frames=fr
                    ),
                    lambda f=form, fr=fr: rep.distance(test, train, form=f, frames=fr),
                    seconds,
                )
            )

    def offline():
        # train twice: the warm-up fits the one basis, the second copy and the test get words in it; ring past the end: no type 1
        off_frames = np.vstack([X_tr, X_tr, X_te]).reshape(-1)
        t = common.timer()
        off = encoder(cfg, m, n_tr, 2 * n_tr + n_te + 1, OFFLINE_THETA).encode(
            off_frames
        )
        seconds = t()
        if len(off.epochs) != 1:
            raise RuntimeError("OFFSPARTAN opened %d epochs" % len(off.epochs))
        methods.append(
            (
                "offline",
                "search",
                lambda i0, i1: off.distance(
                    test[i0:i1], test, form="search", frames=off_frames
                ),
                lambda: off.distance(test, train, form="search", frames=off_frames),
                seconds,
            )
        )

    def spartan(method, fit_on):
        t = common.timer()
        clf = common.spartan_fit(repo, fit_on, cfg)
        W_tr, W_te = common.spartan_words(clf, X_tr), common.spartan_words(clf, X_te)
        methods.append(
            (
                method,
                "mindist",
                lambda i0, i1: common.spartan_mindist(repo, clf, W_te[i0:i1], W_te),
                lambda: common.spartan_mindist(repo, clf, W_te, W_tr),
                t(),
            )
        )

    def sax():
        # SAX learns nothing from data: fitted on test it scores test x test, fitted on train test x train
        t = common.timer()
        on_te = common.their_model(
            repo, "sax", cfg, "sax_mindist", X_te, np.zeros(n_te)
        )
        on_tr = common.their_model(repo, "sax", cfg, "sax_mindist", X_tr, y_tr)
        methods.append(
            (
                "sax",
                "mindist",
                lambda i0, i1: on_te(X_te[i0:i1]),
                lambda: on_tr(X_te),
                t(),
            )
        )

    def sfa():
        t = common.timer()
        words, W_tr, bp = common.sfa_fit(repo, cfg, X_tr)
        W_te = words(X_te)
        methods.append(
            (
                "sfa",
                "mindist",
                lambda i0, i1: common.sfa_distance(W_te[i0:i1], W_te, bp),
                lambda: common.sfa_distance(W_te, W_tr, bp),
                t(),
            )
        )

    guarded("online_t%g" % THETA, online)
    guarded("offline", offline)
    guarded("spartan_batch", lambda: spartan("spartan_batch", X_tr))
    guarded("spartan_static", lambda: spartan("spartan_static", stream[:warmup]))
    guarded("sax", sax)
    if common.takes_part("sfa", cfg):
        guarded("sfa", sfa)

    def score_pruning(method, form, query, seconds, viol):
        t = common.timer()
        LB = query()
        read, wrong = prune(LB, ED)
        add(method, form, "read_frac", float(read.mean()) / n_tr, seconds + t())
        add(method, form, "wrong_answers", wrong)
        add(method, form, "violations", viol + common.violations(LB, ED))

    # TLB over all test x test pairs, in row blocks so no n_te x n_te matrix is ever whole
    acc = {
        (mt, f): [0.0, 0, 0.0] for mt, f, *_ in methods
    }  # sum of ratios, violations, seconds
    for i0, i1 in common.blocks(n_te, max(1, 2**22 // max(1, n_te))):
        ED = common.euclidean(repo, X_te[i0:i1], X_te)
        for method, form, pairs, _, _ in methods:
            if (method, form) not in acc:
                continue
            try:
                t = common.timer()
                LB = pairs(i0, i1)
                a = acc[method, form]
                a[0] += tlb_ratio(LB, ED).sum()
                a[1] += common.violations(LB, ED)
                a[2] += t()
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
                del acc[method, form]
    ED = common.euclidean(repo, X_te, X_tr)
    for method, form, _, query, seconds in methods:
        if (method, form) not in acc:
            continue
        s_tlb, viol, t_tlb = acc[method, form]
        add(method, form, "tlb", s_tlb / n_te**2, seconds + t_tlb)
        guarded(method, lambda: score_pruning(method, form, query, seconds, viol))

    return rows


def windows(x):
    """(n_win, WINDOW) z-normed windows at STRIDE, as the C's znorm_row (divide by m, + EPS)."""
    return common.znorm(np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::STRIDE])


def evaluate_drift(job):
    """One long stream: TLB of static, rebuilt batch and ours at CHECKPOINTS points, with each one's cost so far."""
    name, cfg, args = job
    if name.startswith("synthetic/"):
        x, _ = synthetic.make(name.split("/", 1)[1])
    else:
        x = t3.load_series(os.path.join(args.tsb_dir, name))[0]
    repo = args.spartan_repo
    Z = windows(x)
    n_win, warmup = len(Z), 512
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def ours(n_points):
        return osp.Encoder(
            WINDOW,
            cfg["k"],
            cfg["total_bits"],
            lamda=cfg["lam"],
            stride=STRIDE,
            warmup=warmup,
            ring_window=warmup,
            theta_threshold_deg=THETA,
            **common.OURS_UCR,
        ).encode(x[:n_points])

    rep = ours(len(x))
    if len(rep.words) != n_win - warmup:
        raise RuntimeError(
            "%d words for %d windows after the warm-up"
            % (len(rep.words), n_win - warmup)
        )
    static = common.spartan_fit(repo, Z[:warmup], cfg)
    edges = np.linspace(warmup, n_win, CHECKPOINTS + 1).astype(int)
    batch_cost = 0.0
    add("-", "-", "n_windows", n_win)
    add("online_t%g" % THETA, "-", "epochs", len(rep.epochs))
    for c, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), 1):
        tag = "_t%02d" % c
        block = np.arange(
            lo, hi
        )  # every pair inside the block of windows since the last checkpoint
        ED = common.euclidean(repo, Z[block], Z[block])
        add("-", "-", "window" + tag, hi)
        W = common.spartan_words(static, Z[block])
        add(
            "static",
            "mindist",
            "tlb" + tag,
            tlb_ratio(common.spartan_mindist(repo, static, W, W), ED).mean(),
        )
        t = common.timer()
        clf = common.spartan_fit(
            repo, Z[:hi], cfg
        )  # rebuilt on everything so far, and the whole index encoded again
        common.spartan_words(clf, Z[:hi])
        batch_cost += t()
        W = common.spartan_words(clf, Z[block])
        add(
            "batch_rebuilt",
            "mindist",
            "tlb" + tag,
            tlb_ratio(common.spartan_mindist(repo, clf, W, W), ED).mean(),
        )
        add("batch_rebuilt", "-", "cost" + tag, 0, batch_cost)
        r = block - warmup  # our rows: the warm-up gets no words
        for form in FORMS:
            LB = rep.distance(r, r, form=form, frames=x if form == "search" else None)
            add("online_t%g" % THETA, form, "tlb" + tag, tlb_ratio(LB, ED).mean())
            add(
                "online_t%g" % THETA,
                form,
                "violations" + tag,
                common.violations(LB, ED),
            )
        t = common.timer()
        ours(
            STRIDE * (hi - 1) + WINDOW
        )  # the stream up to this checkpoint, timed from scratch
        add("online_t%g" % THETA, "-", "cost" + tag, 0, t())
    return rows


def long_series(tsb_dir):
    """TSB-UAD series of MIN_WINDOWS windows to MAX_LEN points, the PER_FAMILY longest of each family, by line count."""
    need = WINDOW + STRIDE * (MIN_WINDOWS - 1)
    family = {}
    for name, path in t3.find_series("tsb-uad", tsb_dir):
        with open(path, "rb") as f:
            n = sum(1 for _ in f) - 1  # header line: read_csv takes it as column names
        if need <= n <= t3.MAX_LEN:
            family.setdefault(name.split("/")[0], []).append(
                (-n, name)
            )  # longest first, ties by name
    return [name for f in sorted(family) for _, name in sorted(family[f])[:PER_FAMILY]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--part", choices=("ucr", "drift"), required=True)
    ap.add_argument(
        "--ucr-dir",
        default=os.environ.get("UCR_DIR"),
        help="part ucr; default: $UCR_DIR",
    )
    ap.add_argument(
        "--tsb-dir",
        default=os.environ.get("TSB_DIR"),
        help="part drift, TSB-UAD; default: $TSB_DIR",
    )
    ap.add_argument(
        "--source",
        choices=("all", "real", "synthetic"),
        default="all",
        help="part drift: which streams",
    )
    args = ap.parse_args()
    if args.part == "ucr":
        if not args.ucr_dir:
            ap.error("part ucr needs --ucr-dir or $UCR_DIR")
        names, cfgs = common.ucr_names(args.ucr_dir, args.datasets), configs(
            args.profile
        )
        print(
            "datasets  %d   configs %d   jobs %d"
            % (len(names), len(cfgs), len(names) * len(cfgs))
        )
        common.run_task(TASK, names, cfgs, evaluate_ucr, args)
        return 0
    real = (
        long_series(args.tsb_dir) if args.tsb_dir and args.source != "synthetic" else []
    )
    names = real + (
        ["synthetic/" + k for k in synthetic.KINDS] if args.source != "real" else []
    )
    if args.datasets:
        names = [n for n in names if n in args.datasets]
    n_fam = len({n.split("/")[0] for n in real})
    print(
        "series  %d real (%d families, at most %d each, >= %d windows) + %d synthetic"
        % (len(real), n_fam, PER_FAMILY, MIN_WINDOWS, len(names) - len(real))
    )
    cfg = dict(common.config(*MAIN, LAM, True, True))
    cfg["tag"] += "_s%d" % STRIDE
    common.run_task(TASK, names, [cfg], evaluate_drift, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
