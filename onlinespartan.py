"""Online SPARTAN for Python: numpy in, numpy out.

The algorithm is the C library (csrc/), the very code the CLI runs; this
file only carries numbers across. Nothing about the algorithm is computed
here, so the CLI and Python cannot disagree.

    import onlinespartan as osp
    with osp.Stream({"window": 128, "components": 8, "total_bits": 16}) as s:
        for x in windows:                  # each x: d * window numbers
            word, epoch = s.push(x)

The contract with the C is the SETTINGS TEXT, the format of a .cfg file:
Python never builds the C's Config struct, so that struct can change freely,
and the C's own parser applies the defaults and refuses a bad combination
with the same message the CLI gives.

Two libraries, the two designs of a re-basing:
    rebase="pca"   build/libspartan.so     exact PCA on the ring (default)
    rebase="oja"   build/libspartan_A.so   the STAGING_A design

Low level for now: one window per call. The whole-stream call, for speed,
comes next.
"""

import ctypes
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIBS = {
    "pca": os.path.join(HERE, "build", "libspartan.so"),
    "oja": os.path.join(HERE, "build", "libspartan_A.so"),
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
    if rebase not in LIBS:
        raise ValueError("rebase must be one of %s, not %r" % (sorted(LIBS), rebase))
    path = LIBS[rebase]
    if not os.path.exists(path):
        raise OSError("%s not found: build it with 'make lib'" % path)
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
                "the C refused these settings (its message is " "on stderr):\n" + text
            )
        self._s = s
        resolved = parse_settings(self.settings_text())
        self.k = int(resolved["components"])
        self.d = int(resolved["channels"])
        self.m = self.d * int(resolved["window"])
        self.max_alphabet = resolved["MAX_ALPHABET"]
        self._word = np.zeros(self.k, dtype=C_INT)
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
        """One window of d * window numbers. Returns (word, epoch): word is
        a copy of the k letters, or None in the warm-up; epoch is a dict
        when this window opened one, else None."""
        x = np.ascontiguousarray(window, dtype=np.float64)
        if x.shape != (self.m,):
            raise ValueError(
                "a window is %d numbers here, got shape %s" % (self.m, x.shape)
            )
        if (
            self._L.spartan_stream_push(
                self._s, x, self._word, ctypes.byref(self._step)
            )
            != 0
        ):
            raise RuntimeError(
                "the C stopped on this window; the stream " "is unusable now"
            )
        st = self._step
        word = self._word.copy() if st.wrote_word else None
        epoch = None
        if st.opened_epoch:
            e = st.epoch
            epoch = dict(
                number=e.number,
                first_window=e.first_window,
                type=e.type,
                theta=e.theta,
                staleness=e.staleness,
                score=e.score,
            )
        return word, epoch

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
