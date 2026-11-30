"""Online SPARTAN for Python: numpy in, numpy out.

The algorithm is the C library (csrc/), the very code the CLI runs; this
file only carries numbers across. Nothing about the algorithm is computed
here, so the CLI and Python cannot disagree.

    import onlinespartan as osp
    rep = osp.Encoder(window=128, components=8, total_bits=16).encode(x)
    rep.words, rep.window, rep.epoch_of, rep.epochs     # numpy and dicts
    D = rep.distance(test_rows, train_rows, "search", frames=x)
    D = rep.distance(test_rows, train_rows, "join")      # words only
    D = rep.query(live_windows)                          # raw, search
    rep.save("run/");  rep = osp.load("run/")           # the CLI's files

    with osp.Stream({"window": 128, "components": 8}) as s:   # one by one
        word, r, epoch = s.push(window)

The contract with the C is the SETTINGS TEXT, the format of a .cfg file:
Python never builds the C's Config struct, so that struct can change freely,
and the C's own parser applies the defaults and refuses a bad combination
with the same message the CLI gives.

Two libraries, the two designs of a re-basing:
    rebase="pca"   exact PCA on the ring (default)
    rebase="oja"   the STAGING_A design
In a checkout they are build/libspartan.so and build/libspartan_A.so (make
lib); after pip install they are the modules _onlinespartan_pca and
_onlinespartan_oja, installed next to this file.

encode runs the whole stream inside the C, in one call per epoch; Stream is
the same stream one window per call, for a caller that receives windows as
they come.
"""

import ctypes
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _library(built, installed):
    """build/<built> when make lib has run in this checkout, otherwise the
    library pip install put on the path as module <installed> (found, not
    imported: it is loaded with ctypes)."""
    path = os.path.join(HERE, "build", built)
    if os.path.exists(path):
        return path
    spec = importlib.util.find_spec(installed)
    return spec.origin if spec and spec.origin else path


LIBS = {
    "pca": _library("libspartan.so", "_onlinespartan_pca"),
    "oja": _library("libspartan_A.so", "_onlinespartan_oja"),
}

# C's int, whatever its size on this machine: words are int arrays in the C,
# and numpy's default integer is 64 bits, which the C would read as two ints
C_INT = np.dtype("i%d" % ctypes.sizeof(ctypes.c_int))

# Settings keys about files: the CLI's business, never passed from here
FILE_KEYS = ("input", "words", "out_dir", "pretty")


# --------------------------------------------------------------------------
# the two structs the C hands back, mirrored field for field
# (csrc/spartan_stream.h). Checked against the C's own sizeof at load time
# --------------------------------------------------------------------------


class _Epoch(ctypes.Structure):
    _fields_ = [
        ("number", ctypes.c_long),
        ("first_window", ctypes.c_long),
        ("type", ctypes.c_int),
        ("theta", ctypes.c_double),
        ("staleness", ctypes.c_double),
        ("score", ctypes.c_double),
    ]


class _Step(ctypes.Structure):
    _fields_ = [
        ("wrote_word", ctypes.c_int),
        ("opened_epoch", ctypes.c_int),
        ("epoch", _Epoch),
    ]


class _Stats(ctypes.Structure):
    _fields_ = [
        ("n_seen", ctypes.c_long),
        ("n_words", ctypes.c_long),
        ("n_epochs", ctypes.c_long),
        ("n_type1", ctypes.c_long),
        ("worst_dot_seen", ctypes.c_double),
        ("worst_len_seen", ctypes.c_double),
        ("worst_dot_avg", ctypes.c_double),
        ("worst_len_avg", ctypes.c_double),
        ("worst_noise", ctypes.c_double),
        ("worst_over", ctypes.c_double),
        ("worst_stale", ctypes.c_double),
        ("worst_late", ctypes.c_long),
        ("worst_rate", ctypes.c_double),
    ]


def _array(dtype):
    """argtype for a contiguous numpy array of dtype, passed as a pointer."""
    return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")


_loaded = {}


def _lib(rebase):
    """The library for one design, loaded once, every function declared.

    ctypes knows only names and addresses: the types below ARE the C
    signatures as far as Python is concerned. A wrong one gives garbage, not
    an error, which is why they are written here and nowhere else."""
    if rebase in _loaded:
        return _loaded[rebase]
    if ctypes.sizeof(ctypes.c_long) != 8:
        raise OSError("this binding assumes a 64-bit C long (Linux, macOS)")
    if rebase not in LIBS:
        raise ValueError("rebase must be one of %s, not %r" % (sorted(LIBS), rebase))
    path = LIBS[rebase]
    if not os.path.exists(path):
        raise OSError(
            "%s not found: run 'make lib' in the checkout, or 'pip install .'" % path
        )
    L = ctypes.CDLL(path)
    vp = ctypes.c_void_p
    L.spartan_stream_open.argtypes = [ctypes.c_char_p, vp]
    L.spartan_stream_open.restype = vp
    L.spartan_stream_free.argtypes = [vp]
    L.spartan_stream_free.restype = None
    L.spartan_stream_push.argtypes = [
        vp,
        _array(np.float64),
        _array(C_INT),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_Step),
    ]
    L.spartan_stream_push.restype = ctypes.c_int
    L.spartan_stream_settings.argtypes = [vp, ctypes.c_char_p, ctypes.c_long]
    L.spartan_stream_settings.restype = ctypes.c_long
    L.spartan_stream_dictionary.argtypes = [
        vp,
        _array(np.float64),
        _array(C_INT),
        _array(C_INT),
        _array(np.float64),
    ]
    L.spartan_stream_dictionary.restype = None
    L.spartan_stream_basis.argtypes = [vp, _array(np.float64)]
    L.spartan_stream_basis.restype = None
    L.spartan_stream_stats.argtypes = [vp, ctypes.POINTER(_Stats)]
    L.spartan_stream_stats.restype = None
    L.spartan_stream_attach.argtypes = [vp, _array(np.float64), ctypes.c_long]
    L.spartan_stream_attach.restype = ctypes.c_int
    L.spartan_stream_run.argtypes = [
        vp,
        _array(C_INT),
        _array(np.float64),
        _array(np.int64),
        ctypes.c_long,
        ctypes.POINTER(_Step),
        ctypes.POINTER(ctypes.c_int),
    ]
    L.spartan_stream_run.restype = ctypes.c_long
    L.spartan_distance_matrix.argtypes = (
        [ctypes.c_int] * 7
        + [_array(np.float64), _array(np.float64), _array(C_INT)]
        + [ctypes.c_long, vp, vp, vp, vp]
        + [ctypes.c_long, _array(C_INT), _array(C_INT), vp, vp]
        + [_array(np.float64)]
    )
    L.spartan_distance_matrix.restype = ctypes.c_int
    L.spartan_stream_sizeof.argtypes = [ctypes.c_int]
    L.spartan_stream_sizeof.restype = ctypes.c_long
    for which, py in ((0, _Step), (1, _Stats)):
        c_size = L.spartan_stream_sizeof(which)
        if c_size != ctypes.sizeof(py):
            raise RuntimeError(
                "%s is %d bytes in the C and %d here: csrc/spartan_stream.h "
                "and onlinespartan.py describe different structs"
                % (py.__name__, c_size, ctypes.sizeof(py))
            )
    _loaded[rebase] = L
    return L


def _epoch_dict(e):
    return dict(
        number=e.number,
        first_window=e.first_window,
        type=e.type,
        theta=e.theta,
        staleness=e.staleness,
        score=e.score,
    )


def settings_text(settings):
    """A dict of settings as the text of a settings file. A str is passed
    through. 'lamda' stands for 'lambda', which Python cannot use as a
    keyword; booleans become true/false, the spelling config.c accepts."""
    if isinstance(settings, str):
        return settings
    lines = []
    for k, v in settings.items():
        key = "lambda" if k == "lamda" else k
        if isinstance(v, bool):
            v = "true" if v else "false"
        lines.append("%s = %s" % (key, v))
    return "\n".join(lines) + "\n"


def parse_settings(text):
    """Settings text as a dict of strings, '#' comments dropped, plus the
    '# const NAME = value' lines as numbers (config_dump's format)."""
    out = {}
    for line in text.splitlines():
        if line.startswith("# const "):
            k, v = line[len("# const ") :].split("=", 1)
            v = v.strip()
            out[k.strip()] = int(v) if v.lstrip("-").isdigit() else float(v)
            continue
        body = line.split("#", 1)[0].strip()
        if body:
            k, v = body.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class Stream:
    """One run of the stream, window by window.

    settings   dict or settings text; anything not given is the C's default
    rebase     "pca" (default) or "oja", which library runs it
    """

    def __init__(self, settings="", rebase="pca"):
        self._L = _lib(rebase)
        self._s = None
        text = settings_text(settings)
        s = self._L.spartan_stream_open(text.encode(), None)
        if not s:
            raise ValueError(
                "the C refused these settings (its message is on stderr):\n" + text
            )
        self._s = s
        resolved = parse_settings(self.settings_text())
        self.k = int(resolved["components"])
        self.d = int(resolved["channels"])
        self.m = self.d * int(resolved["window"])
        self.max_alphabet = resolved["MAX_ALPHABET"]
        self._word = np.zeros(self.k, dtype=C_INT)
        self._r = ctypes.c_double(0.0)
        self._step = _Step()

    def settings_text(self):
        """The settings in force, every default resolved, as the CLI writes
        them to settings.cfg."""
        n = self._L.spartan_stream_settings(self._s, None, 0)
        buf = ctypes.create_string_buffer(n + 1)
        self._L.spartan_stream_settings(self._s, buf, n + 1)
        return buf.value.decode()

    def settings(self):
        """The settings in force as a dict, file keys left out."""
        return {
            k: v
            for k, v in parse_settings(self.settings_text()).items()
            if k not in FILE_KEYS
        }

    def push(self, window):
        """One window of d * window numbers. Returns (word, r, epoch): word
        is a copy of the k letters and r its residual, both None in the
        warm-up; epoch is a dict when this window opened one, else None."""
        x = np.ascontiguousarray(window, dtype=np.float64)
        if x.shape != (self.m,):
            raise ValueError(
                "a window is %d numbers here, got shape %s" % (self.m, x.shape)
            )
        if (
            self._L.spartan_stream_push(
                self._s, x, self._word, ctypes.byref(self._r), ctypes.byref(self._step)
            )
            != 0
        ):
            raise RuntimeError(
                "the C stopped on this window; the stream is unusable now"
            )
        st = self._step
        word = self._word.copy() if st.wrote_word else None
        r = self._r.value if st.wrote_word else None
        epoch = _epoch_dict(st.epoch) if st.opened_epoch else None
        return word, r, epoch

    def dictionary(self):
        """The current epoch's dictionary: ev (k,), bits (k,), alphabet (k,)
        and bkpt (k, MAX_ALPHABET), each row with alphabet - 1 cut points
        and the DBL_MAX wall after them."""
        ev = np.zeros(self.k)
        bits = np.zeros(self.k, dtype=C_INT)
        alphabet = np.zeros(self.k, dtype=C_INT)
        bkpt = np.zeros(self.k * self.max_alphabet)
        self._L.spartan_stream_dictionary(self._s, ev, bits, alphabet, bkpt)
        return dict(
            ev=ev,
            bits=bits,
            alphabet=alphabet,
            bkpt=bkpt.reshape(self.k, self.max_alphabet),
        )

    def basis(self):
        """The current epoch's basis, (k, m), one direction per row."""
        v = np.zeros(self.k * self.m)
        self._L.spartan_stream_basis(self._s, v)
        return v.reshape(self.k, self.m)

    def stats(self):
        """The run summary as a dict (angles in radians)."""
        st = _Stats()
        self._L.spartan_stream_stats(self._s, ctypes.byref(st))
        return {name: getattr(st, name) for name, _ in _Stats._fields_}

    def close(self):
        """Frees the C side. Safe to call twice; also done on garbage
        collection and at the end of a with block."""
        if self._s:
            self._L.spartan_stream_free(self._s)
            self._s = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


# --------------------------------------------------------------------------
# a whole series at once
# --------------------------------------------------------------------------


class Representation:
    """What a run wrote, in memory: the CLI's out_dir as numpy.

    words      (n, k) letters, one row per window that got a word
    r          (n,) each word's residual, sqrt(|z|^2 - |y|^2): the part of
               the window its word leaves out (words.csv's last column)
    window     (n,) the window each row belongs to, counted from 0 over every
               window, the warm-up included (words.csv's first column)
    epoch_of   (n,) the epoch that wrote each row
    epochs     list of dicts, one per epoch, in order: number, first_window,
               type (0 warm-up, 1 new split, 2 new directions), theta and
               staleness [radians], score, and the epoch's basis (k, m), ev,
               bits, alphabet and bkpt (k, MAX_ALPHABET)
    settings   the settings in force (dict of strings), every default
               resolved; settings_text the same as the C wrote it
    """

    def __init__(self, words, r, window, epochs, settings_text):
        self.words = words
        self.r = r
        self.window = window
        self.epochs = epochs
        self.settings_text = settings_text
        self.settings = {
            k: v for k, v in parse_settings(settings_text).items() if k not in FILE_KEYS
        }
        firsts = np.array([e["first_window"] for e in epochs])
        self.epoch_of = (
            np.searchsorted(firsts, window, side="right") - 1
            if len(epochs)
            else np.zeros(len(window), int)
        )

    def windows(self, rows, frames):
        """The raw windows of rows, cut from frames ((n,) or (n, channels),
        the array given to encode) exactly as the C cut them: the values are
        copied, nothing is computed. (len(rows), channels * window)."""
        x = np.asarray(frames, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        m_time = int(self.settings["window"])
        stride = int(self.settings["stride"])
        starts = self.window[np.asarray(rows)] * stride
        idx = starts[:, None] + np.arange(m_time)[None, :]
        # (rows, m_time, d) -> channel after channel, as stream_next unfolds
        return np.ascontiguousarray(x[idx].transpose(0, 2, 1).reshape(len(starts), -1))

    def distance(self, q, c, form="search", frames=None, metric="mindist"):
        """Distances between rows q and rows c of this run: a
        (len(q), len(c)) array. A pair written in one epoch is compared
        directly; a pair from two epochs lives in the older one, by form:

            "search"  the later row's window cut again there; no slack
            "box"     its box carried there, sin(theta) * r off, r the one
                      stored with its word: words and r
            "join"    the same, r from the word alone: words only

        search needs frames, the array given to encode, for the windows of
        the later rows; box and join work on the stored rows alone and
        ignore frames. box and join need z-normed windows (window_znorm
        on).

        metric: "mindist", the lower bound, or "l1", the symbolic L1
        (sum of |a_j - b_j| on the letters, no bound), search only."""
        forms = {"search": 0, "box": 1, "join": 2}
        if form not in forms:
            raise ValueError("form must be search, box or join, not %r" % form)
        if metric == "l1" and form != "search":
            raise ValueError(
                "l1 compares letters, which only search puts "
                "in one epoch: use form='search'"
            )
        if form != "search":
            frames = None
        elif frames is None:
            raise ValueError(
                "search needs the raw windows of the later "
                "rows: pass frames=, the array given to "
                "encode, or use form='box' or 'join'"
            )
        q, c = np.asarray(q), np.asarray(c)
        xq = self.windows(q, frames) if frames is not None else None
        xc = self.windows(c, frames) if frames is not None else None
        return self._matrix(
            forms[form],
            metric,
            form,
            self.words[q],
            self.epoch_of[q],
            self.r[q],
            xq,
            c,
            xc,
        )

    def query(self, windows, c=None, metric="mindist"):
        """Distances between live raw windows and stored rows c (all rows
        if None): a (len(windows), len(c)) array. windows is (nq, m)
        or (m,), m = channels * window, laid out as windows() gives them,
        not z-normed (the C does it as the stream did).

        A live window belongs to no epoch and is newer than all of them, so
        each pair lives in the candidate's epoch: the window is cut again
        there and compared, the search rule: MINDIST (no slack) or, with
        metric="l1", the symbolic L1. No frames of the stored rows needed."""
        x = np.ascontiguousarray(windows, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        m = int(self.settings["channels"]) * int(self.settings["window"])
        if x.ndim != 2 or x.shape[1] != m:
            raise ValueError("windows must be (nq, %d), not %s" % (m, x.shape))
        c = np.arange(len(self.words)) if c is None else np.asarray(c)
        return self._matrix(0, metric, "search", None, None, None, x, c, None)

    def _matrix(self, form_id, metric, form, wq, eq, rq, xq, c, xc):
        """One spartan_distance_matrix call. wq and eq None: live queries."""
        metrics = {"mindist": 0, "l1": 1}
        if metric not in metrics:
            raise ValueError("metric must be mindist or l1, not %r" % metric)
        bases, bkpts, alphas = self._tables()
        k = self.words.shape[1]
        d = int(self.settings["channels"])
        m_time = int(self.settings["window"])
        znorm = self.settings["window_znorm"] == "true"
        nq = len(xq) if wq is None else len(wq)
        # Kept in locals so the arrays live until the call returns
        wq = None if wq is None else np.ascontiguousarray(wq, dtype=C_INT)
        eq = None if eq is None else np.ascontiguousarray(eq, dtype=C_INT)
        rq = None if rq is None else np.ascontiguousarray(rq, dtype=np.float64)
        resc = np.ascontiguousarray(self.r[c], dtype=np.float64)
        out = np.zeros((nq, len(c)))
        # The distance code (spartan_query.c) is the same in both libraries,
        # whichever design wrote the words
        rc = _lib("pca").spartan_distance_matrix(
            form_id,
            metrics[metric],
            d,
            m_time,
            k,
            int(znorm),
            len(self.epochs),
            bases,
            bkpts,
            alphas,
            nq,
            None if wq is None else wq.ctypes.data,
            None if eq is None else eq.ctypes.data,
            None if rq is None else rq.ctypes.data,
            None if xq is None else xq.ctypes.data,
            len(c),
            np.ascontiguousarray(self.words[c], dtype=C_INT),
            np.ascontiguousarray(self.epoch_of[c], dtype=C_INT),
            resc.ctypes.data,
            None if xc is None else xc.ctypes.data,
            out.reshape(-1),
        )
        if rc == -2:
            raise ValueError(
                "%s bounds the residual by sqrt(m), which only "
                "z-normed windows have; this run has "
                "window_znorm = false: use form='search'" % form
            )
        if rc != 0:
            raise RuntimeError("spartan_distance_matrix returned %d" % rc)
        return out

    def _tables(self):
        """Every epoch's basis, cut points and alphabets as the flat arrays
        the C reads, built once."""
        if not hasattr(self, "_tab"):
            self._tab = (
                np.ascontiguousarray(
                    [e["basis"] for e in self.epochs], dtype=np.float64
                ).reshape(-1),
                np.ascontiguousarray(
                    [e["bkpt"] for e in self.epochs], dtype=np.float64
                ).reshape(-1),
                np.ascontiguousarray(
                    [e["alphabet"] for e in self.epochs], dtype=C_INT
                ).reshape(-1),
            )
        return self._tab

    def save(self, out_dir):
        """Writes the CLI's files into out_dir (created if missing): words.csv,
        epochs.csv, settings.cfg, dict_n.csv and basis_n.csv, formatted as
        main.c formats them, so the CLI's tools and load() read them."""
        os.makedirs(out_dir, exist_ok=True)
        k = self.words.shape[1]
        with open(os.path.join(out_dir, "words.csv"), "w") as f:
            f.write("window," + ",".join("sym%d" % j for j in range(k)) + ",r\n")
            for i, w, r in zip(self.window, self.words, self.r):
                f.write("%d,%s,%.17g\n" % (i, ",".join(str(int(v)) for v in w), r))
        with open(os.path.join(out_dir, "epochs.csv"), "w") as f:
            f.write("epoch,first_window,theta_cut_rad,staleness_rad,score,type\n")
            for e in self.epochs:
                f.write(
                    "%d,%d,%.9f,%.9f,%.6f,%d\n"
                    % (
                        e["number"],
                        e["first_window"],
                        e["theta"],
                        e["staleness"],
                        e["score"],
                        e["type"],
                    )
                )
                _write_dict(os.path.join(out_dir, "dict_%d.csv" % e["number"]), e)
                _write_basis(
                    os.path.join(out_dir, "basis_%d.csv" % e["number"]), e["basis"]
                )
        with open(os.path.join(out_dir, "settings.cfg"), "w") as f:
            f.write(self.settings_text)


def _write_dict(path, e):
    """main.c write_dictionary, line for line: unused slots empty, the
    DBL_MAX wall written as inf, every number %.17g."""
    max_a = e["bkpt"].shape[1]
    with open(path, "w") as f:
        f.write(
            "pos,alphabet,bits,ev" + "".join(",bkpt%d" % b for b in range(max_a)) + "\n"
        )
        for j in range(len(e["ev"])):
            a = int(e["alphabet"][j])
            row = "%d,%d,%d,%.17g" % (j, a, int(e["bits"][j]), e["ev"][j])
            for b in range(max_a):
                v = e["bkpt"][j, b]
                if b >= a:
                    row += ","
                elif v == DBL_MAX:
                    row += ",inf"
                else:
                    row += ",%.17g" % v
            f.write(row + "\n")


def _write_basis(path, v):
    """main.c write_basis, line for line."""
    k, m = v.shape
    with open(path, "w") as f:
        f.write("dir" + "".join(",v%d" % i for i in range(m)) + "\n")
        for j in range(k):
            f.write("%d" % j + "".join(",%.17g" % x for x in v[j]) + "\n")


DBL_MAX = np.finfo(np.float64).max


def load(out_dir):
    """A run the CLI (or save) wrote to out_dir, as a Representation. The
    way back from a device that ran the C on its own: its files, read here
    with nothing recomputed."""
    text = open(os.path.join(out_dir, "settings.cfg")).read()
    res = parse_settings(text)
    k = int(res["components"])
    max_a = res["MAX_ALPHABET"]
    with open(os.path.join(out_dir, "words.csv")) as f:
        next(f)
        rows = [line.split(",") for line in f if line.strip()]
    window = np.array([int(r[0]) for r in rows], dtype=np.int64)
    words = np.array(
        [[int(v) for v in r[1 : 1 + k]] for r in rows], dtype=C_INT
    ).reshape(-1, k)
    resid = np.array([float(r[1 + k]) for r in rows], dtype=np.float64)
    epochs = []
    with open(os.path.join(out_dir, "epochs.csv")) as f:
        next(f)
        for line in f:
            if not line.strip():
                continue
            n, first, theta, stale, score, typ = line.strip().split(",")
            e = dict(
                number=int(n),
                first_window=int(first),
                type=int(typ),
                theta=float(theta),
                staleness=float(stale),
                score=float(score),
            )
            e.update(_read_dict(os.path.join(out_dir, "dict_%s.csv" % n), k, max_a))
            with open(os.path.join(out_dir, "basis_%s.csv" % n)) as fb:
                next(fb)
                e["basis"] = np.array(
                    [[float(x) for x in l.split(",")[1:]] for l in fb if l.strip()]
                )
            epochs.append(e)
    return Representation(words, resid, window, epochs, text)


def _read_dict(path, k, max_a):
    ev = np.zeros(k)
    bits = np.zeros(k, dtype=C_INT)
    alphabet = np.zeros(k, dtype=C_INT)
    bkpt = np.zeros((k, max_a))
    with open(path) as f:
        next(f)
        for j, line in enumerate(l for l in f if l.strip()):
            c = line.rstrip("\n").split(",")
            alphabet[j], bits[j], ev[j] = int(c[1]), int(c[2]), float(c[3])
            for b in range(int(c[1])):
                bkpt[j, b] = DBL_MAX if c[4 + b] == "inf" else float(c[4 + b])
    return dict(ev=ev, bits=bits, alphabet=alphabet, bkpt=bkpt)


def encode(frames, settings="", rebase="pca"):
    """Runs the whole stream over frames inside the C and returns a
    Representation. frames is (n,) for one channel or (n, channels); the
    channels setting is taken from its shape. settings: dict or text, the C's
    default for anything not given."""
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("frames must be (n,) or (n, channels)")
    st = dict(settings) if not isinstance(settings, str) else None
    if st is None:
        text = settings + "\nchannels = %d\n" % x.shape[1]
    else:
        st["channels"] = x.shape[1]
        text = settings_text(st)
    # flat stays alive until the end: attach does not copy, the C reads it
    # in place
    flat = np.ascontiguousarray(x.reshape(-1))
    with Stream(text, rebase=rebase) as s:
        res = s.settings()
        m_time, stride = int(res["window"]), int(res["stride"])
        n_win = 0 if len(x) < m_time else 1 + (len(x) - m_time) // stride
        words = np.zeros((max(n_win, 1), s.k), dtype=C_INT)
        resid = np.zeros(max(n_win, 1))
        window = np.zeros(max(n_win, 1), dtype=np.int64)
        if s._L.spartan_stream_attach(s._s, flat, flat.size) != 0:
            raise ValueError("frames do not divide into %d channels" % x.shape[1])
        epochs, n, done = [], 0, ctypes.c_int(0)
        step = _Step()
        while not done.value:
            got = s._L.spartan_stream_run(
                s._s,
                words[n:],
                resid[n:],
                window[n:],
                len(window) - n,
                ctypes.byref(step),
                ctypes.byref(done),
            )
            if got < 0:
                raise RuntimeError("the C stopped inside the stream")
            n += got
            if step.opened_epoch:
                e = _epoch_dict(step.epoch)
                e.update(s.dictionary())
                e["basis"] = s.basis()
                epochs.append(e)
        text_out = s.settings_text()
    return Representation(words[:n], resid[:n], window[:n], epochs, text_out)


class Encoder:
    """The stream with its budget chosen on purpose.

    window, components and total_bits are required: a comparison is fair only
    at an equal bit budget, so no default stands in for it. Every other
    setting is a keyword with the C's default (lamda for lambda), and rebase
    picks the design: "pca" (default) or "oja".
    """

    def __init__(self, window, components, total_bits, rebase="pca", **settings):
        self.rebase = rebase
        self.settings = dict(
            window=window, components=components, total_bits=total_bits, **settings
        )

    def encode(self, frames):
        """frames (n,) or (n, channels): see encode()."""
        return encode(frames, self.settings, rebase=self.rebase)
