#!/usr/bin/env python3
"""Task 4: Lower-bound indexing evaluation — TLB and exact 1-NN pruning on UCR (part ucr), and TLB/cost over time on long drifting streams (part drift)."""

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

# Power-of-two alphabet sizes so every symbol occupies an integer number of bits.
ALPHAS = (2, 4, 8, 16)

# Word lengths 4..10 matching the reference TLB evaluation grid (eval_tlb.py).
WORDS = tuple(range(4, 11))

# Primary (word_length, alphabet_size) setting (16-bit words) used for quick runs and part drift.
MAIN = (8, 4)

# DAA parameter matching the reference TLB script (eval_tlb.py:136).
LAM = 0.5

# Primary subspace-drift angle threshold [degrees] for Online SPARTAN.
THETA = 35.0

# Lower-bound distance forms evaluated for Online SPARTAN.
FORMS = ("search", "box", "join")

# Sliding-window length and stride [points] for part drift.
WINDOW, STRIDE = 100, 25

# Minimum number of strided windows required for real TSB-UAD streams in part drift.
MIN_WINDOWS = 5_000

# Maximum number of longest series selected per TSB-UAD family to keep family representation balanced.
PER_FAMILY = 5

# Number of equal-interval checkpoints along each drifting stream where TLB and cumulative cost are measured.
CHECKPOINTS = 20

# Near-90-degree threshold [degrees] preventing epoch splits during the single-epoch offline run.
OFFLINE_THETA = 89.9


def configs(profile):
    """Builds the (word_length, alphabet_size) evaluation grid for part ucr: 1 setting for quick, or 28 for full."""
    grid = [MAIN] if profile == "quick" else [(w, a) for a in ALPHAS for w in WORDS]
    return [common.config(w, a, LAM, True, True) for w, a in grid]


def tlb_ratio(LB, ED):
    """Computes pairwise Tightness of Lower Bound (LB / ED), treating 0 / 0 as 1.0 per eval_tlb.py."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((LB == 0) & (ED == 0), 1.0, LB / ED)


def prune(LB, ED):
    """Simulates exact 1-NN lower-bound pruning by scanning candidates in ascending LB order until the next LB reaches the best true distance."""
    order = np.argsort(LB, axis=1, kind="stable")
    Ls, Es = (
        np.take_along_axis(LB, order, axis=1),
        np.take_along_axis(ED, order, axis=1),
    )
    best = np.minimum.accumulate(Es, axis=1)
    stop = Ls[:, 1:] >= best[:, :-1]
    read = np.where(stop.any(axis=1), stop.argmax(axis=1) + 1, LB.shape[1])
    found = best[np.arange(len(LB)), read - 1]
    wrong = int(np.sum(found > ED.min(axis=1) * (1 + 1e-9) + 1e-12))
    return read, wrong


def evaluate_ucr(job):
    """Evaluates test-by-test TLB and exact test-against-train 1-NN pruning on one (UCR dataset, configuration) pair."""
    name, cfg, args = job
    data = common.load_ucr(args.ucr_dir, name, args.spartan_repo)
    if data is None:
        return [common.row(TASK, name, cfg, error="missing files or gaps")]
    X_tr, y_tr, X_te, _ = data
    m = X_tr.shape[1]
    if cfg["k"] > m:
        return [common.row(TASK, name, cfg, error="k > m")]
    warmup, ring = common.ucr_warmup(len(X_tr))
    # Shared deterministic stream order (warm-up, train, test) matching Task 1.
    stream, X_tr, y_tr = common.ucr_stream(X_tr, y_tr, X_te, warmup)
    n_tr, n_te = len(X_tr), len(X_te)
    train, test = np.arange(n_tr), np.arange(n_tr, n_tr + n_te)
    repo = args.spartan_repo
    # Each entry in methods: (method_name, form, test_x_test_block_fn, test_x_train_fn, fit_seconds).
    rows, methods = [], []

    def add(method, form, metric, value, seconds=0.0):
        """Appends one formatted measurement row to this job's result list."""
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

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

    add("-", "-", "n_train", n_tr)
    add("-", "-", "n_test", n_te)
    frames = stream.reshape(-1)

    def online():
        """Encodes the stream with Online SPARTAN and registers its three lower-bound distance forms."""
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
        """Encodes the dataset in a single offline epoch (ring past stream end) and registers its lower-bound evaluator."""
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
        """Fits reference offline SPARTAN on fit_on and registers its MINDIST evaluators."""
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
        """Registers reference SAX MINDIST evaluators for test-by-test TLB and test-against-train pruning."""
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
        """Fits reference SFA on training series and registers its MINDIST evaluators."""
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
        """Runs exact 1-NN pruning on test-against-train and records read fraction, errors, and total violations."""
        t = common.timer()
        LB = query()
        read, wrong = prune(LB, ED)
        add(method, form, "read_frac", float(read.mean()) / n_tr, seconds + t())
        add(method, form, "wrong_answers", wrong)
        add(method, form, "violations", viol + common.violations(LB, ED))

    # Accumulate test-by-test TLB in row blocks so a full n_te x n_te matrix is never materialized.
    acc = {(mt, f): [0.0, 0, 0.0] for mt, f, *_ in methods}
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
    """Extracts strided windows of length WINDOW and z-normalizes each row to match the C library's znorm_row."""
    return common.znorm(np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::STRIDE])


def evaluate_drift(job):
    """Tracks TLB and cumulative indexing cost at CHECKPOINTS intervals for static, rebuilt-batch, and Online SPARTAN."""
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
        """Appends one formatted measurement row to this job's result list."""
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def ours(n_points):
        """Encodes the first n_points of the stream with Online SPARTAN at stride STRIDE."""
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
        # Evaluate pairwise TLB over all windows arriving since the previous checkpoint.
        block = np.arange(lo, hi)
        ED = common.euclidean(repo, Z[block], Z[block])
        add("-", "-", "window" + tag, hi)
        W = common.spartan_words(static, Z[block])
        add(
            "static",
            "mindist",
            "tlb" + tag,
            tlb_ratio(common.spartan_mindist(repo, static, W, W), ED).mean(),
        )
        # Re-fit and re-encode the entire prefix up to hi to measure cumulative batch-rebuild cost.
        t = common.timer()
        clf = common.spartan_fit(repo, Z[:hi], cfg)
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
        # Offset indices by warmup since warm-up windows do not emit encoded words.
        r = block - warmup
        for form in FORMS:
            LB = rep.distance(r, r, form=form, frames=x if form == "search" else None)
            add("online_t%g" % THETA, form, "tlb" + tag, tlb_ratio(LB, ED).mean())
            add(
                "online_t%g" % THETA,
                form,
                "violations" + tag,
                common.violations(LB, ED),
            )
        # Time Online SPARTAN from scratch up to the current checkpoint prefix.
        t = common.timer()
        ours(STRIDE * (hi - 1) + WINDOW)
        add("online_t%g" % THETA, "-", "cost" + tag, 0, t())
    return rows


def long_series(tsb_dir):
    """Selects up to PER_FAMILY longest TSB-UAD series per family with length between MIN_WINDOWS and MAX_LEN."""
    need = WINDOW + STRIDE * (MIN_WINDOWS - 1)
    family = {}
    for name, path in t3.find_series("tsb-uad", tsb_dir):
        with open(path, "rb") as f:
            n = sum(1 for _ in f) - 1  # Exclude header line from point count
        if need <= n <= t3.MAX_LEN:
            family.setdefault(name.split("/")[0], []).append((-n, name))
    return [name for f in sorted(family) for _, name in sorted(family[f])[:PER_FAMILY]]


def main():
    """Parses CLI arguments and dispatches Task 4 for either UCR indexing (part ucr) or long drifting streams (part drift)."""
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
        names, cfgs = (
            common.ucr_names(args.ucr_dir, args.datasets),
            configs(args.profile),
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
