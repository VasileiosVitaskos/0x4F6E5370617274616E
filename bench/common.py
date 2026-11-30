"""Shared pieces of the benchmark tasks: configurations, datasets, the
authors' methods, metrics, the results file and the parallel runner.

Every task writes ONE kind of file, results.csv, one row per measured
number:

    task,dataset,config,method,form,metric,value,seconds,error

so a new method or dataset is new rows, never new columns. The plots read
these files; nothing is printed for a human to read.
"""

import os

# One BLAS thread per process, set before numpy loads: the datasets already
# run in parallel, and a fixed summation order gives the same numbers on
# every run
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import concurrent.futures
import csv
import importlib.util
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEED = 0


# --------------------------------------------------------------------------
# configurations
# --------------------------------------------------------------------------

# The settings the batch SPARTAN also has, and so the only ones swept: one
# axis at a time around the center, the axes of the SPARTAN paper's figures
CENTER = dict(k=8, alpha=4, lam=0.5)
SWEEP_ALPHA = (2, 4, 8, 16)
SWEEP_K = (2, 4, 8, 12, 16)
SWEEP_LAMBDA = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)

# Ours only, fixed a priori. The C's names, as onlinespartan passes them on
OURS_UCR = dict(
    step=0.24,
    basis_average=0.1,
    gs_period=5,
    angle_period=5,
    freeze_ahead=0.0,
    window_znorm=True,
)
# The angle that opens a type 2 epoch [degrees], and the few others the
# appendix shows. Only ours uses it
THETA = 35.0
SWEEP_THETA = (25.0, 30.0, 35.0, 45.0)


def config(tag, k, alpha, lam, theta=THETA):
    """One configuration: the tag the results carry, and the numbers.
    total_bits = k * log2(alpha), the budget every method gets  [bits]."""
    bits = k * int(round(np.log2(alpha)))
    return dict(tag=tag, k=k, alpha=alpha, total_bits=bits, lam=lam, theta=theta)


def configs(profile):
    """The configurations a profile runs. quick: the center alone. full: the
    center, then each axis with the others at the center: alpha, k, lambda
    (13 configurations with the center), and theta for the appendix."""
    k, a, lam = CENTER["k"], CENTER["alpha"], CENTER["lam"]
    out = [config("center", k, a, lam)]
    if profile == "quick":
        return out
    out += [config("alpha_%d" % v, k, v, lam) for v in SWEEP_ALPHA if v != a]
    out += [config("k_%d" % v, v, a, lam) for v in SWEEP_K if v != k]
    out += [config("lambda_%g" % v, k, a, v) for v in SWEEP_LAMBDA if v != lam]
    out += [config("theta_%g" % v, k, a, lam, v) for v in SWEEP_THETA if v != THETA]
    return out


def ucr_warmup(n_train, cap=512):
    """Warm-up and ring for a UCR stream: min(cap, n_train) series, so a
    small train is all warm-up; the ring holds at least 16."""
    w = min(cap, n_train)
    return w, max(16, w)


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------


def _load_file(path, name):
    """A Python file loaded as a module by its path, without importing the
    package around it."""
    if not os.path.exists(path):
        sys.exit("cannot find %s: pass --spartan-repo" % path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_THEIRS = {}


def theirs(repo):
    """The authors' code this benchmark uses, loaded once per process:
    SPARTAN (the class), dataset (create_numpy_dataset) and dist
    (euclidean_vectorized, spartan_pca_mindist)."""
    repo = os.path.expanduser(repo)
    if repo in _THEIRS:
        return _THEIRS[repo]
    sys.path.insert(0, repo)
    # dataset.py imports strtobool from distutils, gone in Python 3.12, and
    # never calls it on this path: a stand-in only when the module is missing
    if importlib.util.find_spec("distutils") is None:
        du, duu = types.ModuleType("distutils"), types.ModuleType("distutils.util")
        duu.strtobool = lambda v: str(v).lower() in ("y", "yes", "t", "true", "on", "1")
        du.util = duu
        sys.modules["distutils"], sys.modules["distutils.util"] = du, duu
    t = types.SimpleNamespace(
        SPARTAN=_load_file(
            os.path.join(repo, "TSB_Symbolic", "symbolic", "spartan", "spartan.py"),
            "their_spartan",
        ).SPARTAN,
        dataset=_load_file(
            os.path.join(repo, "benchmark", "util", "dataset.py"), "their_dataset"
        ),
        dist=_load_file(
            os.path.join(repo, "benchmark", "util", "distance_vectorized.py"),
            "their_dist",
        ),
    )
    _THEIRS[repo] = t
    return t


def ucr_names(ucr_dir, only=None):
    """The dataset folders of the archive, sorted; only: a subset by name."""
    names = sorted(
        d for d in os.listdir(ucr_dir) if os.path.isdir(os.path.join(ucr_dir, d))
    )
    return [n for n in names if n in only] if only else names


def load_ucr(ucr_dir, name, repo):
    """Train and test as their eval scripts prepare them: their loader (equal
    length, gaps filled), then every series z-normed by its own mean and
    spread, a zero spread replaced by 1.
    Returns (X_tr, y_tr, X_te, y_te), or None when the files are missing or
    gaps remain."""
    if not os.path.exists(os.path.join(ucr_dir, name, name + "_TRAIN.ts")):
        return None
    X_tr, y_tr, X_te, y_te = theirs(repo).dataset.create_numpy_dataset(
        name=name, path=ucr_dir
    )
    X_tr = np.asarray(X_tr, dtype=float)[:, 0, :]
    X_te = np.asarray(X_te, dtype=float)[:, 0, :]
    if np.isnan(X_tr).any() or np.isnan(X_te).any():
        return None

    def z(X):
        s = X.std(axis=1, keepdims=True)
        s[s == 0] = 1
        return (X - X.mean(axis=1, keepdims=True)) / s

    return z(X_tr), np.asarray(y_tr), z(X_te), np.asarray(y_te)


def ucr_stream(X_tr, y_tr, X_te, warmup, seed=SEED):
    """The order the online method sees a UCR dataset in: a warm-up drawn
    from train, every class in proportion, then all of train shuffled, then
    test. The warm-up series appear again in train: the warm-up only fits
    the first basis, and gets no words.
    Returns (stream (warmup + n_tr + n_te, m), X_tr, y_tr in stream order)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_tr))
    X_tr, y_tr = X_tr[perm], y_tr[perm]
    if warmup >= len(X_tr):
        X_warm = X_tr.copy()
    else:
        chosen = []
        for c in np.unique(y_tr):
            ix = np.flatnonzero(y_tr == c)
            take = max(1, int(round(warmup * len(ix) / len(y_tr))))
            chosen.extend(ix[:take])
        chosen = np.array(chosen[:warmup], dtype=int)
        if len(chosen) < warmup:
            rest = np.setdiff1d(np.arange(len(X_tr)), chosen)
            chosen = np.concatenate([chosen, rest[: warmup - len(chosen)]])
        rng.shuffle(chosen)
        X_warm = X_tr[chosen]
    return np.vstack([X_warm, X_tr, X_te]), X_tr, y_tr


# --------------------------------------------------------------------------
# the authors' methods
# --------------------------------------------------------------------------


def spartan_fit(repo, X, cfg):
    """Their SPARTAN fitted on X with the configuration's budget, as their
    eval scripts call it. Returns the fitted object."""
    sp = theirs(repo).SPARTAN(
        alphabet_size=cfg["alpha"],
        word_length=cfg["k"],
        window_size=0,
        binning_method="equi-depth",
        assignment_policy="DAA",
        bit_budget=cfg["total_bits"],
        lamda=cfg["lam"],
        pca_solver="full",
    )
    sp.fit(X)
    return sp


def spartan_words(sp, X):
    """The words of X under the fitted SPARTAN sp, (len(X), k) ints."""
    return sp.transform(X).astype(int)


def spartan_mindist(repo, sp, Wq, Wc, rows=100):
    """Their spartan_pca_mindist between words Wq and Wc of the fitted sp,
    in blocks of rows queries. (len(Wq), len(Wc))."""
    mdb = [np.asarray(b, dtype=float) for b in sp.mindist_breakpoints]
    f = theirs(repo).dist.spartan_pca_mindist
    return np.vstack([f(Wq[i : i + rows], Wc, mdb) for i in range(0, len(Wq), rows)])


def symbolic_l1(Wq, Wc, rows=100):
    """The symbolic L1 between two sets of words of ONE dictionary:
    sum_j |a_j - b_j| on the letters as integers, in blocks of rows queries.
    (len(Wq), len(Wc))."""
    out = np.empty((len(Wq), len(Wc)))
    for i in range(0, len(Wq), rows):
        out[i : i + rows] = np.abs(Wq[i : i + rows, None, :] - Wc[None, :, :]).sum(
            axis=2
        )
    return out


# Their symbolic classifiers (TSB_Symbolic/onennclassifier), by the method
# names our results carry: (module, class)
THEIR_CLASSIFIERS = {
    "sax": ("sax_classifier", "SAXDictionaryClassifier"),
    "sfa": ("sfa_classifier", "SFADictionaryClassifier"),
    "esax": ("esax_classifier", "ESAXDictionaryClassifier"),
    "1d-sax": ("oned_sax_classifier", "OneDSAXDictionaryClassifier"),
    "sax-dr": ("sax_dr_classifier", "SAXDRDictionaryClassifier"),
    "tfsax": ("tfsax_classifier", "TFSAXDictionaryClassifier"),
    "sax-vfd": ("sax_vfd_classifier", "SAXVFDDictionaryClassifier"),
}


def _train_only(vfd_class):
    """SAX-VFD choosing its features from train alone. Theirs
    (_opt_feat_vec) draws series from the TEST set, with an unseeded
    np.random; here the two sets it compares are two halves of train, drawn
    with SEED, and np.random is seeded the same way."""

    class TrainOnly(vfd_class):
        def _opt_feat_vec(self):
            train, test = self.train_data, self.test_data
            idx = np.random.default_rng(SEED).permutation(len(train))
            half = len(idx) // 2
            self.train_data, self.test_data = train[idx[:half]], train[idx[half:]]
            np.random.seed(SEED)
            feats = super()._opt_feat_vec()
            self.train_data, self.test_data = train, test
            return feats

    return TrainOnly


def their_distances(repo, method, cfg, metric, X_tr, y_tr, X_te):
    """Their classifier `method` fitted on train and asked about test, with
    the configuration's word length and alphabet, single pattern (the whole
    series, window_size 0). Returns the (n_te, n_tr) distance matrix it
    built under `metric`, one of the metric names their classifier knows
    ('sax_mindist', 'sfa_mindist', 'symbolic_l1', ...)."""
    theirs(repo)  # their repo on sys.path, for the package imports below
    module, name = THEIR_CLASSIFIERS[method]
    cls = getattr(
        importlib.import_module("TSB_Symbolic.onennclassifier." + module), name
    )
    if method == "sax-vfd":
        cls = _train_only(cls)
    clf = cls(
        word_length=cfg["k"], alphabet_size=cfg["alpha"], window_size=0, metric=metric
    )
    clf.fit(X_tr, y_tr)
    clf.predict(X_te)
    return np.asarray(clf.pred_dist_mat, dtype=float)


def euclidean(repo, Xq, Xc, rows=100):
    """Their euclidean_vectorized in blocks of rows queries."""
    f = theirs(repo).dist.euclidean_vectorized
    return np.vstack([f(Xq[i : i + rows], Xc) for i in range(0, len(Xq), rows)])


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def knn1(D, y_ref, y_query):
    """1-NN accuracy: each query (row of D) takes the label of its nearest
    reference (column). Ties go to the first column, as numpy's argmin."""
    return float(np.mean(y_ref[np.argmin(D, axis=1)] == y_query))


def violations(LB, ED, tol=1e-9):
    """Pairs where a lower bound exceeds the true distance (must be 0)."""
    return int(np.sum(LB > ED * (1.0 + tol) + tol))


# --------------------------------------------------------------------------
# the results file
# --------------------------------------------------------------------------

COLUMNS = (
    "task",
    "dataset",
    "config",
    "method",
    "form",
    "metric",
    "value",
    "seconds",
    "error",
)


def row(
    task, dataset, cfg, method="", form="", metric="", value="", seconds=0.0, error=""
):
    """One results row. cfg: a configuration dict or its tag."""
    tag = cfg["tag"] if isinstance(cfg, dict) else cfg
    return dict(
        task=task,
        dataset=dataset,
        config=tag,
        method=method,
        form=form,
        metric=metric,
        value=value,
        seconds=round(seconds, 4),
        error=error,
    )


def results_path(out_dir, shard):
    """results.csv, or results_<i>_of_<N>.csv for a shard, so that jobs on a
    cluster never write the same file."""
    i, n = shard
    name = "results.csv" if n == 1 else "results_%d_of_%d.csv" % (i, n)
    return os.path.join(out_dir, name)


def done_keys(path):
    """(task, dataset, config) already in a results file: a dataset is
    written whole or not at all, so these are finished."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["task"], r["dataset"], r["config"]) for r in csv.DictReader(f)}


def append_rows(path, rows):
    """Appends rows, the header first when the file is new."""
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# the runner
# --------------------------------------------------------------------------


def shard_of(text):
    """'i/N' as (i, N), 1 <= i <= N."""
    i, n = (int(v) for v in text.split("/"))
    if not 1 <= i <= n:
        raise ValueError("shard must be i/N with 1 <= i <= N, not %s" % text)
    return i, n


def from_env(name):
    """argparse keywords for a folder flag: the environment variable `name`
    as its default when it is set (export it once, e.g. in ~/.bashrc), and
    a required flag when it is not."""
    value = os.environ.get(name)
    return dict(
        default=os.path.expanduser(value) if value else None,
        required=not value,
        help="folder; default: $%s" % name,
    )


def add_common_args(ap):
    """The flags every task takes."""
    ap.add_argument("--spartan-repo", **from_env("SPARTAN_REPO"))
    ap.add_argument("--out", required=True, help="folder for results.csv")
    ap.add_argument("--profile", choices=("quick", "full"), default="quick")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument(
        "--shard",
        type=shard_of,
        default=(1, 1),
        help="i/N: this job runs every N-th dataset from the i-th",
    )


def _quiet():
    """A worker's prints go nowhere (their classifiers print shapes): the
    terminal keeps the one progress line."""
    sys.stdout = open(os.devnull, "w")


def run(task, jobs, worker, path, workers):
    """Runs worker(job) for every job in parallel and appends the rows each
    returns to path. A job is (dataset, ...); a worker that raises becomes a
    single error row, and the others go on. Prints one progress line.
    Returns the number of datasets that ended in an error."""
    errors, n = 0, len(jobs)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_quiet
    ) as ex:
        futs = {ex.submit(worker, j): j for j in jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            job = futs[fut]
            try:
                rows = fut.result()
            except Exception as exc:  # one dataset's failure is a row
                rows = [
                    row(
                        task, job[0], job[1], error="%s: %s" % (type(exc).__name__, exc)
                    )
                ]
            errors += any(r["error"] for r in rows)
            append_rows(path, rows)
            sys.stdout.write("\r%s  [%4d/%d] %-40s" % (task, i, n, job[0]))
            sys.stdout.flush()
    print("\rdone   %s   %d datasets, %d errors%s" % (path, n, errors, " " * 20))
    return errors


def run_task(task, names, cfgs, worker, args):
    """Every (dataset, configuration) of this shard that results.csv does not
    have yet, through worker((name, cfg, args)) in parallel."""
    os.makedirs(args.out, exist_ok=True)
    path = results_path(args.out, args.shard)
    i, n = args.shard
    done = done_keys(path)
    jobs = [
        (name, cfg, args)
        for cfg in cfgs
        for name in names[i - 1 :: n]
        if (task, name, cfg["tag"]) not in done
    ]
    return run(task, jobs, worker, path, args.workers)


def timer():
    """Seconds since the call, for the seconds column."""
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0
