#!/usr/bin/env python3
"""Task 1: 1-NN classification on the UCR archive using symbolic distances."""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import psax_csax  # noqa: E402

import onlinespartan as osp  # noqa: E402

TASK = "task1"

# Cross-epoch lower-bound forms evaluated separately; "search" yields MINDIST and L1 together.
BOX_FORMS = ("box", "join")

# Reference baselines: (method_name, reference_metric, output_form, is_lower_bound).
THEIRS = (
    ("sax", "sax_mindist", "mindist", True),
    ("sax", "symbolic_l1", "l1", False),
    ("sfa", "sfa_mindist", "mindist", True),
    ("sfa", "symbolic_l1", "l1", False),
    ("sax-dr", "symbolic_l1", "l1", False),
    ("esax", "symbolic_l1", "l1", False),
    ("1d-sax", "symbolic_l1", "l1", False),
    ("tfsax", "symbolic_l1", "l1", False),
    ("sax-vfd", "symbolic_l1", "l1", False),
)


def encoder(cfg, m, warmup, ring, theta):
    """Instantiates an Online SPARTAN encoder configured for non-overlapping UCR series (stride = m)."""
    return osp.Encoder(
        m,
        cfg["k"],
        cfg["total_bits"],
        lamda=cfg["lam"],
        stride=m,
        warmup=warmup,
        ring_window=ring,
        theta_threshold_deg=theta,
        **common.OURS_UCR,
    )


def evaluate(job):
    """Runs all eligible methods on one (UCR dataset, configuration) pair and returns its long-format result rows."""
    name, cfg, args = job
    data = common.load_ucr(args.ucr_dir, name, args.spartan_repo)
    if data is None:
        return [common.row(TASK, name, cfg, error="missing files or gaps")]
    X_tr, y_tr, X_te, y_te = data
    m = X_tr.shape[1]
    if cfg["k"] > m:
        return [common.row(TASK, name, cfg, error="k > m")]

    warmup, ring = common.ucr_warmup(len(X_tr))
    # All methods share the same shuffled training order for deterministic 1-NN tie-breaking.
    stream, X_tr, y_tr = common.ucr_stream(X_tr, y_tr, X_te, warmup)
    n_tr, n_te = len(X_tr), len(X_te)
    # Encoded word indices: warm-up series initialize the basis without emitting words.
    train, test = np.arange(n_tr), np.arange(n_tr, n_tr + n_te)
    others = cfg["first_alpha"]
    repo = args.spartan_repo
    rows = []

    def add(method, form, metric, value, seconds=0.0):
        rows.append(common.row(TASK, name, cfg, method, form, metric, value, seconds))

    def score(method, form, D, seconds, bound):
        add(method, form, "acc", common.knn1(D, y_tr, y_te), seconds)
        if bound:
            add(method, form, "viol", common.violations(D, ED))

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

    add("-", "-", "n_train", n_tr)
    t = common.timer()
    ED = common.euclidean(repo, X_te, X_tr)
    if others:
        add("ed", "-", "acc", common.knn1(ED, y_tr, y_te), t())

    frames = stream.reshape(-1)
    # 0-based stream window index where the test split begins (including warm-up windows).
    first_test = warmup + n_tr

    def online(theta):
        method = "online_t%g" % theta
        t = common.timer()
        rep = encoder(cfg, m, warmup, ring, theta).encode(frames)
        t_encode = t()
        if len(rep.words) != n_tr + n_te:
            raise RuntimeError("%d words for %d series" % (len(rep.words), n_tr + n_te))
        new = [e for e in rep.epochs if e["type"] in (1, 2)]
        add(method, "-", "epochs_t1", sum(e["type"] == 1 for e in new))
        add(method, "-", "epochs_t2", sum(e["type"] == 2 for e in new))
        # Count epochs triggered during the test phase (Type 1 triggers one window before first_window; Type 2 at it).
        add(
            method,
            "-",
            "epochs_test",
            sum(e["first_window"] - (e["type"] == 1) >= first_test for e in new),
        )
        add(method, "-", "worst_noise_deg", np.degrees(rep.stats["worst_noise"]))
        t = common.timer()
        D, L1 = rep.distance(test, train, form="search", frames=frames, metric="both")
        seconds = t_encode + t()
        score(method, "search", D, seconds, True)
        score(method, "l1", L1, seconds, False)
        for form in BOX_FORMS:
            t = common.timer()
            D = rep.distance(test, train, form=form)
            score(method, form, D, t_encode + t(), True)

    for theta in common.THETAS:
        guarded("online_t%g" % theta, "-", lambda: online(theta))

    def offline():
        # Single-epoch offline variant: warm up on all training series, then encode the second copy.
        t = common.timer()
        off = encoder(cfg, m, n_tr, max(16, n_tr), common.THETA).encode(
            np.vstack([X_tr, X_tr]).reshape(-1)
        )
        t_encode = t()
        add("offline", "-", "epochs", len(off.epochs))
        t = common.timer()
        D, L1 = off.query(X_te, c=train, metric="both")
        seconds = t_encode + t()
        score("offline", "search", D, seconds, True)
        score("offline", "l1", L1, seconds, False)

    guarded("offline", "-", offline)

    def spartan(method, fit_on):
        t = common.timer()
        clf = common.spartan_fit(repo, fit_on, cfg)
        W_tr, W_te = common.spartan_words(clf, X_tr), common.spartan_words(clf, X_te)
        t_fit = t()
        t = common.timer()
        score(
            method,
            "mindist",
            common.spartan_mindist(repo, clf, W_te, W_tr),
            t_fit + t(),
            True,
        )
        t = common.timer()
        score(method, "l1", common.symbolic_l1(W_te, W_tr), t_fit + t(), False)

    # Compare against offline SPARTAN fitted on full train (batch) and on warm-up only (static).
    guarded("spartan_batch", "-", lambda: spartan("spartan_batch", X_tr))
    guarded("spartan_static", "-", lambda: spartan("spartan_static", stream[:warmup]))

    def their(method, metric, form, bound):
        t = common.timer()
        D = common.their_distances(repo, method, cfg, metric, X_tr, y_tr, X_te)
        score(method, form, D, t(), bound)

    for method, metric, form, bound in THEIRS:
        if others and common.takes_part(method, cfg):
            guarded(method, form, lambda: their(method, metric, form, bound))

    def sax_family(method):
        t = common.timer()
        if method == "psax":
            cut = psax_csax.psax_fit(X_tr, cfg["k"], cfg["alpha"], common.SEED)
        else:
            cut = psax_csax.csax_fit(X_tr, cfg["k"], common.SEED)
        W_tr, W_te = (
            psax_csax.letters(X_tr, cfg["k"], cut),
            psax_csax.letters(X_te, cfg["k"], cut),
        )
        t_fit = t()
        add(method, "-", "alphabet", len(cut) + 1)
        t = common.timer()
        score(
            method, "mindist", psax_csax.mindist(W_te, W_tr, cut, m), t_fit + t(), True
        )
        t = common.timer()
        score(method, "l1", common.symbolic_l1(W_te, W_tr), t_fit + t(), False)

    if others:
        guarded("psax", "-", lambda: sax_family("psax"))
    if cfg["first_w"]:
        guarded("csax", "-", lambda: sax_family("csax"))
    return rows


def main():
    """Parses CLI arguments and dispatches Task 1 across the selected UCR datasets and configurations."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(ap)
    ap.add_argument("--ucr-dir", **common.from_env("UCR_DIR"))
    args = ap.parse_args()
    names = common.ucr_names(args.ucr_dir, args.datasets)
    common.run_task(TASK, names, common.configs(args.profile), evaluate, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
