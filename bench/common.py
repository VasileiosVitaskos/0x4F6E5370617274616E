"""Shared utilities for the benchmark suite.

Results are stored in long-format CSV (`results.csv`), where each new metric
or experimental condition adds rows rather than columns.
"""

import os

# Restrict BLAS/OpenMP/Numba to one thread per worker before importing numpy.
# Datasets are parallelized across processes, and single-threaded execution
# guarantees a fixed floating-point summation order for bit-for-bit reproducibility.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import concurrent.futures
import csv
import fcntl
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEED = 0  # Global RNG seed for deterministic dataset shuffling and sampling


# --- Benchmark Configurations ---

# A priori (alphabet_size, lambda) pairs for dynamic bit allocation (DAA).
# First four: smallest lambda in (1/(2R+1), 1/(2R-1)] with headroom R = 6 - log2(alpha)
# under the 6-bit symbol cap. Last two: settings from the SPARTAN paper (Sections 5.2, 5.4).
PAIRS = ((4, 0.125), (8, 0.17), (16, 0.25), (32, 0.4), (4, 0.5), (4, 0.2))

# (alphabet_size=64, lambda=0.4): at alpha=64 every symbol uses the full 6-bit cap,
# so DAA is uniform and lambda has no effect (0.4 is a placeholder).
UNIFORM_PAIR = (64, 0.4)

# Primary word length: divisible by 2, 3, and 4 so every SAX variant outputs exactly 12 symbols at alpha=4.
W_MAIN = 12

# Additional word lengths evaluated on methods that produce exactly w symbols (see TAKES_PART).
W_EXTRA = (4, 8)

# Fixed a priori hyperparameters for Online SPARTAN (matching the C library defaults).
OURS_UCR = dict(
    step=0.24,
    basis_average=0.1,
    gs_period=5,
    angle_period=5,
    freeze_ahead=0.0,
    window_znorm=True,
)

# Subspace-drift angle thresholds [degrees] evaluated in the main experiments (above Oja noise floor, <= 45 deg).
THETAS = (25.0, 35.0, 45.0)
# Single threshold [degrees] used for the offline-equivalent variant.
THETA = 35.0
# Extended threshold sweep [degrees] for the appendix sensitivity study.
APPENDIX_THETAS = (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0)


def config(w, alpha, lam, first_alpha, first_w):
    """Packs one experimental setting and flags when lambda-independent baselines should run."""
    return dict(
        tag="w%d_a%d_l%g" % (w, alpha, lam),
        k=w,
        alpha=alpha,
        total_bits=w * int(round(np.log2(alpha))),
        lam=lam,
        first_alpha=first_alpha,
        first_w=first_w,
    )


def configs(profile):
    """Builds the evaluation grid: 1 setting for a quick check, or all 19 settings for the full study."""
    if profile == "quick":
        return [config(W_MAIN, 4, 0.5, True, True)]
    grid = [(W_MAIN, a, lam) for a, lam in PAIRS + (UNIFORM_PAIR,)]
    grid += [(w, a, lam) for w in W_EXTRA for a, lam in PAIRS]
    out, seen_alpha, seen_w = [], set(), set()
    for w, a, lam in grid:
        out.append(config(w, a, lam, (w, a) not in seen_alpha, w not in seen_w))
        seen_alpha.add((w, a))
        seen_w.add(w)
    return out


# Eligibility rules ensuring equal symbol/bit budgets across baselines.
# Several baseline implementations round word_length when it is not divisible by their
# symbols-per-segment factor, or only define breakpoint/MINDIST tables for specific alphabets.
TAKES_PART = {
    "esax": lambda w, a: (
        w % 3 == 0 and a <= 10
    ),  # 3 symbols/segment; alphabet table covers 2..10 (esax.py:71)
    "1d-sax": lambda w, a: (
        w % 2 == 0 and a == 4
    ),  # 2 symbols/segment; slope alphabet fixed at 4 (oned_sax.py:44)
    "tfsax": lambda w, a: (
        w % 2 == 0 and a <= 6
    ),  # 2 symbols/segment; alphabet tables cover 2..6 (tfsax.py:75)
    "sax-dr": lambda w, a: (
        w % 2 == 0 and a == 4
    ),  # 2 symbols/segment; MINDIST table defined for alpha=4 (sax_dr.py:76)
    "sax-vfd": lambda w, a: (
        w % 4 == 0 and a == 4
    ),  # 4 features/interval; MINDIST table defined for alpha=4 (sax_vfd.py:86)
    "sfa": lambda w, a: w % 2 == 0,  # odd word lengths are rounded up (sfa_fast.py:254)
}


def takes_part(method, cfg):
    """Checks whether a baseline produces exactly cfg["k"] valid symbols at cfg["alpha"] for fair comparison."""
    rule = TAKES_PART.get(method)
    return rule is None or rule(cfg["k"], cfg["alpha"])


# Threshold below which a window's spread is treated as constant (matches ZNORM_FLAT in spartan.h).
ZNORM_FLAT = 1e-8


def znorm(W):
    """Z-normalizes each row identically to the C implementation (znorm_row), setting near-flat windows to zero."""
    mu = W.mean(axis=-1, keepdims=True)
    Z = W - mu
    sd = np.sqrt((Z * Z).mean(axis=-1, keepdims=True))
    return np.where(sd <= ZNORM_FLAT * (1.0 + np.abs(mu)), 0.0, Z / (sd + 1e-12))


def ucr_warmup(n_train, cap=512):
    """Computes the initial warm-up size and ring-buffer capacity for a UCR streaming run."""
    w = min(cap, n_train)
    return w, max(16, w)


# --- Datasets & Upstream Loader ---


def _load_file(path, name):
    """Loads a single Python file from the reference SPARTAN repository without importing its parent package."""
    if not os.path.exists(path):
        sys.exit("cannot find %s: pass --spartan-repo" % path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_THEIRS = {}


def theirs(repo):
    """Lazily loads and caches the reference SPARTAN dataset/distance utilities once per worker process."""
    repo = os.path.expanduser(repo)
    if repo in _THEIRS:
        return _THEIRS[repo]
    sys.path.insert(0, repo)
    # Provide a minimal distutils.util.strtobool shim on Python 3.12+ where distutils was removed.
    if importlib.util.find_spec("distutils") is None:
        du, duu = types.ModuleType("distutils"), types.ModuleType("distutils.util")
        duu.strtobool = lambda v: str(v).lower() in ("y", "yes", "t", "true", "on", "1")
        du.util = duu
        sys.modules["distutils"], sys.modules["distutils.util"] = du, duu
    t = types.SimpleNamespace(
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
    """Lists available UCR dataset directories in deterministic alphabetical order."""
    names = sorted(
        d for d in os.listdir(ucr_dir) if os.path.isdir(os.path.join(ucr_dir, d))
    )
    return [n for n in names if n in only] if only else names


def load_ucr(ucr_dir, name, repo):
    """Loads and per-series z-normalizes a UCR dataset following the reference evaluation protocol."""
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
        s[s == 0] = 1  # Keep constant series finite, matching the reference protocol
        return (X - X.mean(axis=1, keepdims=True)) / s

    return z(X_tr), np.asarray(y_tr), z(X_te), np.asarray(y_te)


def ucr_stream(X_tr, y_tr, X_te, warmup, seed=SEED):
    """Constructs a deterministic UCR stream with class-stratified warm-up followed by shuffled train and test."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_tr))
    X_tr, y_tr = X_tr[perm], y_tr[perm]
    if warmup >= len(X_tr):
        X_warm = X_tr.copy()
    else:
        cls, counts = np.unique(y_tr, return_counts=True)
        # Guarantee at least one sample per class when warm-up capacity permits.
        take = np.full(len(cls), int(warmup >= len(cls)))
        left = warmup - take.sum()
        # Allocate remaining warm-up slots proportionally via the largest-remainder method.
        quota = left * (counts - take) / (counts - take).sum()
        extra = np.floor(quota).astype(int)
        extra[np.argsort(-(quota - extra), kind="stable")[: left - extra.sum()]] += 1
        take += extra
        chosen = np.concatenate(
            [np.flatnonzero(y_tr == c)[:t] for c, t in zip(cls, take)]
        )
        rng.shuffle(chosen)
        X_warm = X_tr[chosen]
    # Warm-up series initialize the first basis without emitting words, then reappear in train.
    return np.vstack([X_warm, X_tr, X_te]), X_tr, y_tr


# --- Reference Baseline Methods ---


def their_config(repo, path, cfg):
    """Loads a reference JSON preset and overrides only alphabet size and word length for matched comparison."""
    with open(os.path.join(repo, "benchmark", "configs", path)) as f:
        kw = json.load(f)
    kw.update(alphabet_size=cfg["alpha"], word_length=cfg["k"])
    return kw


def spartan_fit(repo, X, cfg):
    """Fits the offline reference SPARTANClassifier using exact full SVD for deterministic PCA."""
    theirs(repo)
    cls = importlib.import_module(
        "TSB_Symbolic.onennclassifier.spartan_classifier"
    ).SPARTANClassifier
    kw = their_config(repo, "spartan_single_pattern.json", cfg)
    # Enforce exact SVD for reproducibility; DAA derives bit_budget = int(log2(alpha) * w) internally.
    kw.update(lamda=cfg["lam"], pca_solver="full")
    clf = cls(**kw)
    clf.fit(X)
    return clf


def spartan_words(clf, X):
    """Encodes time series into offline SPARTAN words using the training set's global mean and std."""
    return clf.spartan.transform((X - clf._mean) / clf._std).astype(int)


def spartan_mindist(repo, clf, Wq, Wc):
    """Computes the reference SPARTAN PCA lower-bound distance matrix in memory-bounded query blocks."""
    mdb = [np.asarray(b, dtype=float) for b in clf.spartan.mindist_breakpoints]
    f = theirs(repo).dist.spartan_pca_mindist
    rows = _rows_for(len(Wc), Wq.shape[1])
    return np.vstack([f(Wq[i : i + rows], Wc, mdb) for i in range(0, len(Wq), rows)])


def symbolic_l1(Wq, Wc, rows=100):
    """Computes pairwise L1 distance over symbol indices within a single dictionary in query blocks."""
    out = np.empty((len(Wq), len(Wc)))
    for i in range(0, len(Wq), rows):
        out[i : i + rows] = np.abs(Wq[i : i + rows, None, :] - Wc[None, :, :]).sum(
            axis=2
        )
    return out


# Mapping from our benchmark method names to reference (module_name, class_name) pairs.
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
    """Wraps SAX-VFD so feature selection runs deterministically on two halves of the training set only."""

    class TrainOnly(vfd_class):
        def _opt_feat_vec(self):
            if hasattr(self, "_feats"):  # Cache once across batched predict() calls
                return self._feats
            train, test = self.train_data, self.test_data
            idx = np.random.default_rng(SEED).permutation(len(train))
            half = len(idx) // 2
            self.train_data, self.test_data = train[idx[:half]], train[idx[half:]]
            np.random.seed(SEED)
            self._feats = super()._opt_feat_vec()
            self.train_data, self.test_data = train, test
            return self._feats

    return TrainOnly


# Reference JSON preset for each (method, metric) pair, matching Sections 5.1, 5.2, and 5.7 of the SPARTAN paper.
THEIR_CONFIGS = {
    ("sax", "symbolic_l1"): "sax_single_pattern.json",
    ("sax", "sax_mindist"): "ablation_dist/sax_mindist.json",
    ("sfa", "symbolic_l1"): "sfa_single_pattern.json",
    ("esax", "symbolic_l1"): "saxvariant_single_pattern_constrained.json",
    ("1d-sax", "symbolic_l1"): "saxvariant_single_pattern_constrained.json",
    ("tfsax", "symbolic_l1"): "saxvariant_single_pattern_constrained.json",
    ("sax-vfd", "symbolic_l1"): "saxvariant_single_pattern_constrained.json",
    ("sax-dr", "symbolic_l1"): "ablation_dist/sax_dr_symbolicl1.json",
}


def _rows_for(n_ref, w, budget=2**28):
    """Determines query batch size so intermediate (rows, n_ref, w) float64 tensors stay within budget."""
    return max(1, budget // (8 * max(1, n_ref) * max(1, w)))


def blocks(n, rows):
    """Partitions n queries into near-equal chunks of at most rows, avoiding single-row trailing batches."""
    parts = max(1, -(-n // rows))
    edges = np.arange(parts + 1) * n // parts
    return list(zip(edges[:-1], edges[1:]))


def their_distances(repo, method, cfg, metric, X_tr, y_tr, X_te):
    """Fits a reference baseline on training data and immediately evaluates test-to-train distances."""
    return their_model(repo, method, cfg, metric, X_tr, y_tr)(X_te)


def their_model(repo, method, cfg, metric, X_tr, y_tr):
    """Fits a reference baseline once under matched single-threaded, train-only evaluation settings."""
    if (method, metric) == ("sfa", "sfa_mindist"):
        return sfa_model(repo, cfg, X_tr)
    theirs(repo)
    module, name = THEIR_CLASSIFIERS[method]
    cls = getattr(
        importlib.import_module("TSB_Symbolic.onennclassifier." + module), name
    )
    if method == "sax-vfd":
        cls = _train_only(cls)
    kw = their_config(repo, THEIR_CONFIGS[method, metric], cfg)
    if method == "sfa":
        kw["n_jobs"] = 1  # Keep Numba single-threaded to match NUMBA_NUM_THREADS=1
    clf = cls(**kw)
    clf.fit(X_tr, y_tr)
    if method == "sax":
        clf.breakpoints = list(
            clf.breakpoints
        )  # Ensure list concatenation for alpha > 10
    rows = _rows_for(len(X_tr), cfg["k"])

    def dist(Xq):
        out = []
        for i0, i1 in blocks(len(Xq), rows):
            clf.predict(Xq[i0:i1])
            out.append(np.asarray(clf.pred_dist_mat, dtype=float))
        return np.vstack(out)

    return dist


def sfa_fit(repo, cfg, X_fit):
    """Fits reference SFAWhole on training series and preserves 2D output shapes across arbitrary batch sizes."""
    theirs(repo)
    SFAWhole = importlib.import_module("TSB_Symbolic.symbolic.sfa.sfa_whole").SFAWhole
    sfa = SFAWhole(word_length=cfg["k"], alphabet_size=cfg["alpha"])
    W_fit = np.asarray(sfa.fit_transform(X_fit, None)[0]).reshape(len(X_fit), -1)
    return (
        (lambda X: np.asarray(sfa.transform(X, None)[0]).reshape(len(X), -1)),
        W_fit,
        np.asarray(sfa.breakpoints, dtype=float),
    )


def sfa_model(repo, cfg, X_tr):
    """Builds the SFA MINDIST lower-bound evaluator following the reference TLB evaluation script (eval_tlb.py)."""
    words, W_tr, bp = sfa_fit(repo, cfg, X_tr)
    return lambda Xq: sfa_distance(words(Xq), W_tr, bp)


def sfa_distance(Wq, Wc, bp, rows=100):
    """Vectorized SFA MINDIST lower bound computing sqrt(2 * sum(gap^2)) over non-adjacent symbol bins."""
    pos = np.arange(Wq.shape[1])
    out = []
    for s in range(0, len(Wq), rows):
        a, b = Wq[s : s + rows, None, :], Wc[None, :, :]
        hi, lo = np.maximum(a, b), np.minimum(a, b)
        gap = np.where(
            np.abs(a - b) <= 1, 0.0, bp[pos, np.maximum(hi - 1, 0)] - bp[pos, lo]
        )
        out.append(np.sqrt(2.0 * np.sum(gap * gap, axis=2)))
    return np.vstack(out)


def euclidean(repo, Xq, Xc):
    """Computes exact Euclidean distances via the reference vectorized helper in memory-bounded query blocks."""
    f = theirs(repo).dist.euclidean_vectorized
    rows = _rows_for(len(Xc), Xq.shape[1])
    return np.vstack([f(Xq[i : i + rows], Xc) for i in range(0, len(Xq), rows)])


def their_knn(repo, X, metric, k):
    """Computes k-th nearest neighbor anomaly scores using the reference KNN detector (method='largest')."""
    theirs(repo)
    KNN = importlib.import_module("benchmark.anomaly_detection.knn").KNN
    return np.asarray(
        KNN(n_neighbors=k, method="largest", n_jobs=1, metric=metric)
        .fit(X)
        .decision_scores_,
        dtype=float,
    )


def their_anomaly_metrics(repo, score, label, window):
    """Evaluates anomaly scores using the reference VUS-ROC/VUS-PR (buffer 2*window) and sklearn AUCs."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    theirs(repo)
    bm = importlib.import_module("benchmark.anomaly_detection.evaluation.basic_metrics")
    vus_roc, vus_pr = bm.generate_curve(label, score, 2 * window)[6:8]
    return dict(
        vus_pr=float(vus_pr),
        vus_roc=float(vus_roc),
        auc_pr=float(average_precision_score(label, score)),
        auc_roc=float(roc_auc_score(label, score)),
    )


def their_anomaly_words(repo, method, cfg, X):
    """Encodes sliding windows into SAX or SFA words using the reference anomaly preset (sax_anomaly.json)."""
    theirs(repo)
    module, name = THEIR_CLASSIFIERS[method]
    cls = getattr(
        importlib.import_module("TSB_Symbolic.onennclassifier." + module), name
    )
    kw = their_config(repo, "sax_anomaly.json", cfg)
    if method == "sfa":
        kw["n_jobs"] = 1
    clf = cls(**kw).fit(X, np.zeros(len(X)))
    return np.asarray(
        clf.train_words_bps if method == "sax" else clf.train_word_indices
    )[:, 0, :].astype(np.int64)


# --- Evaluation Metrics ---


def knn1(D, y_ref, y_query):
    """Computes 1-NN classification accuracy from a distance matrix (ties resolve to the first training index)."""
    return float(np.mean(y_ref[np.argmin(D, axis=1)] == y_query))


def violations(LB, ED, tol=1e-9):
    """Verifies the lower-bounding property by counting pairs where LB exceeds true Euclidean distance beyond tolerance."""
    return int(np.sum(LB > ED * (1.0 + tol) + tol))


# --- Results I/O ---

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
    """Formats a single measurement or error record into the long-format results.csv schema."""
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
    """Selects the output CSV path so parallel cluster shards write to independent files without contention."""
    i, n = shard
    return os.path.join(
        out_dir, "results.csv" if n == 1 else "results_%d_of_%d.csv" % (i, n)
    )


def done_keys(path):
    """Reads completed (task, dataset, config) triples from an existing CSV to support resumable runs."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["task"], r["dataset"], r["config"]) for r in csv.DictReader(f)}


def append_rows(path, rows):
    """Appends all rows of a finished job in one flushed and fsynced write so crashes never leave partial jobs."""
    import io

    new = not os.path.exists(path)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    if new:
        w.writeheader()
    w.writerows(rows)
    with open(path, "a", newline="") as f:
        f.write(buf.getvalue())
        f.flush()
        os.fsync(f.fileno())


# --- Parallel Runner & Provenance ---


def shard_of(text):
    """Parses and validates a CLI shard specifier 'i/N' for distributing datasets across cluster jobs."""
    i, n = (int(v) for v in text.split("/"))
    if not 1 <= i <= n:
        raise ValueError("shard must be i/N with 1 <= i <= N, not %s" % text)
    return i, n


def from_env(name):
    """Builds argparse kwargs that fall back to an environment variable or require the CLI flag when unset."""
    value = os.environ.get(name)
    return dict(
        default=os.path.expanduser(value) if value else None,
        required=not value,
        help="folder; default: $%s" % name,
    )


def add_common_args(ap):
    """Registers the shared CLI flags (--spartan-repo, --out, --profile, --datasets, --workers, --shard)."""
    ap.add_argument("--spartan-repo", **from_env("SPARTAN_REPO"))
    ap.add_argument("--out", required=True, help="folder for results.csv")
    ap.add_argument("--profile", choices=("quick", "full"), default="quick")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument(
        "--shard",
        type=shard_of,
        default=(1, 1),
        help="i/N: every N-th dataset from the i-th",
    )


def _quiet():
    """Redirects worker stdout to /dev/null so verbose baseline logs do not disrupt the single-line progress bar."""
    sys.stdout = open(os.devnull, "w")


def run(task, jobs, worker, path, workers):
    """Executes benchmark jobs in parallel, recording results or caught exceptions to CSV as each finishes."""
    errors, n = 0, len(jobs)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_quiet
    ) as ex:
        futs = {ex.submit(worker, j): j for j in jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            job = futs[fut]
            try:
                rows = fut.result()
            except Exception as exc:
                rows = [
                    row(
                        task, job[0], job[1], error="%s: %s" % (type(exc).__name__, exc)
                    )
                ]
            errors += any(r["error"] for r in rows)
            append_rows(path, rows)
            sys.stdout.write("\r%s  [%4d/%d] %-40s" % (task, i, n, job[0]))
            sys.stdout.flush()
    print("\rdone   %s   %d jobs, %d with errors%s" % (path, n, errors, " " * 20))
    return errors


def _git(path):
    """Captures the exact git commit of a repository, appending a SHA-256 digest of any uncommitted tracked edits."""
    try:
        head = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        diff = subprocess.run(
            ["git", "-C", path, "diff", "HEAD"], capture_output=True, check=True
        ).stdout
        return head + (
            "+dirty:" + hashlib.sha256(diff).hexdigest()[:12] if diff else ""
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha(path):
    """Computes a short SHA-256 content fingerprint of a file to track exact compiled C library binaries."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "numba",
    "aeon",
    "tslearn",
    "textdistance",
    "ruptures",
    "kmedoids",
)


def provenance(args):
    """Snapshots the full software environment (git states, C library hashes, package versions) for reproducibility."""
    from importlib.metadata import PackageNotFoundError, version

    import onlinespartan as osp

    def ver(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None

    out = dict(
        ours=_git(ROOT),
        libs={k: _sha(v) for k, v in sorted(osp.LIBS.items()) if os.path.exists(v)},
        packages={p: ver(p) for p in PACKAGES},
    )
    if getattr(args, "spartan_repo", None):
        out["theirs"] = _git(os.path.expanduser(args.spartan_repo))
    return out


def guard_out(args):
    """Locks an output folder to a single code and binary version by writing and verifying provenance.json."""
    path = os.path.join(args.out, "provenance.json")
    now = provenance(args)
    if os.path.exists(path):
        with open(path) as f:
            then = json.load(f)
        if then != now:
            sys.exit(
                "%s holds results of other code:\n  then %s\n  now  %s\nrun into a new --out folder"
                % (args.out, then, now)
            )
    else:
        with open(path, "w") as f:
            json.dump(now, f, indent=1)


def _trim_partial(path):
    """Truncates any incomplete trailing line left by an interrupted run so resuming keeps the CSV valid."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def run_task(task, names, cfgs, worker, args):
    """Orchestrates a benchmark task: locks the output CSV, verifies provenance, skips completed jobs, and runs the shard."""
    os.makedirs(args.out, exist_ok=True)
    path = results_path(args.out, args.shard)
    lock = open(
        path + ".lock", "w"
    )  # Held until process exit to prevent concurrent runs from interleaving rows
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another run is writing %s" % path)
    guard_out(args)
    _trim_partial(path)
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
    """Starts a high-resolution monotonic stopwatch for timing individual benchmark stages."""
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0
