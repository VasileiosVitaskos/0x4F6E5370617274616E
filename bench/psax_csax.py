"""Python port of pSAX and cSAX for distribution-agnostic symbolic baselines.

Adapted from the official MATLAB implementations (GPL v3) by:
    K. Bountrogiannis, G. Tzagkarakis, and P. Tsakalides,
    "Distribution Agnostic Symbolic Representations for Time Series
    Dimensionality Reduction and Online Anomaly Detection," IEEE TKDE, 2022.
    Repositories: github.com/kbountro/pSAX, github.com/kbountro/cSAX

Preserves MATLAB numerical conventions (n-1 std, 'hazen' percentiles,
round-half-away-from-zero) with seeded RNG for reproducibility, and sorts
cSAX cluster centers so learned cutlines remain ordered for MINDIST.
Licensed under GPL v3.
"""

import numpy as np

# Spread threshold below which a window is only mean-centered (matches timeseries2symbol.m).
NORM_THRESH = 0.001

# Compatibility alias for NumPy 2.x (which renamed np.trapz to np.trapezoid).
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _round(x):
    """Rounds half-away-from-zero to match MATLAB's round() rather than NumPy's round-to-even."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _std(x):
    """Computes sample standard deviation (ddof=1) to match MATLAB's std()."""
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _iqr(x):
    """Computes interquartile range using MATLAB's midpoint percentile rule ('hazen')."""
    q75, q25 = np.percentile(x, [75, 25], method="hazen")
    return float(q75 - q25)


def znorm(windows):
    """Z-normalizes each window independently (ddof=1), only centering windows below NORM_THRESH."""
    X = np.asarray(windows, dtype=float)
    mean = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, ddof=1, keepdims=True)
    flat = sd < NORM_THRESH
    return np.where(flat, X - mean, (X - mean) / np.where(flat, 1.0, sd))


def paa(windows, w):
    """Computes Piecewise Aggregate Approximation of each window, using exact fractional splits when w does not divide m."""
    X = np.asarray(windows, dtype=float)
    n, m = X.shape
    if m == w:
        return X.copy()
    if m % w == 0:
        return X.reshape(n, w, m // w).mean(axis=2)
    return np.repeat(X, w, axis=1).reshape(n, w, m).mean(axis=2)


def letters(windows, w, cutlines):
    """Maps raw windows to 0-based SAX symbol indices via per-window z-norm, PAA, and cutline binning."""
    P = paa(znorm(windows), w)
    return np.searchsorted(np.asarray(cutlines), P, side="right")


def mindist(Wq, Wc, cutlines, m):
    """Computes the exact SAX MINDIST lower bound for arbitrary learned cutlines in 100-query blocks."""
    cut = np.asarray(cutlines, dtype=float)
    a = len(cut) + 1
    gap = np.zeros((a, a))
    for r in range(a):
        for c in range(r + 2, a):
            gap[r, c] = gap[c, r] = cut[c - 1] - cut[r]
    g2 = gap**2
    w = Wq.shape[1]
    out = np.empty((len(Wq), len(Wc)))
    for i in range(0, len(Wq), 100):
        q = Wq[i : i + 100]
        out[i : i + 100] = g2[q[:, None, :], Wc[None, :, :]].sum(axis=2)
    return np.sqrt(m / w) * np.sqrt(out)


# --- pSAX ---


def _ksdensity_epanechnikov(y, npoints):
    """Evaluates MATLAB's Epanechnikov kernel density estimate on a uniform grid using O(n) prefix sums."""
    y = np.sort(np.asarray(y, dtype=float))
    n = len(y)
    sig = min(_std(y), _iqr(y) / 1.34)
    if sig <= 0:
        sig = float(y[-1] - y[0])
    u = sig * 2.3449 * n ** (-0.2) if sig > 0 else 1.0
    a = np.sqrt(5.0)
    x = np.linspace(y[0] - a * u, y[-1] + a * u, npoints)
    s0 = np.concatenate([[0.0], np.cumsum(np.ones(n))])
    s1 = np.concatenate([[0.0], np.cumsum(y)])
    s2 = np.concatenate([[0.0], np.cumsum(y * y)])
    lo = np.searchsorted(y, x - a * u, side="right")
    hi = np.searchsorted(y, x + a * u, side="left")
    cnt, sy, syy = s0[hi] - s0[lo], s1[hi] - s1[lo], s2[hi] - s2[lo]
    sq = cnt * x * x - 2.0 * x * sy + syy
    f = 0.75 / a * (cnt - 0.2 * sq / (u * u)) / (n * u)
    return np.maximum(f, 0.0), x


def _kmeanspp(X, k, rng):
    """Selects k initial 1D quantizer codewords using one seeded k-means++ pass matching MATLAB."""
    X = np.asarray(X, dtype=float)
    C = [X[int(_round(rng.random() * (len(X) - 1)))]]
    L = np.zeros(len(X), dtype=int)
    for _ in range(1, k):
        D = np.cumsum(np.abs(X - np.asarray(C)[L]))
        if D[-1] == 0:
            C += [X[0]] * (k - len(C))
            return np.asarray(C)
        C.append(X[int(np.argmax(rng.random() < D / D[-1]))])
        Ca = np.asarray(C)
        L = np.argmax(2.0 * np.outer(Ca, X) - (Ca * Ca)[:, None], axis=0)
    return np.asarray(C)


def _lloydmax(f, x, ncodewords, init):
    """Refines quantization cutlines via up to 100 Lloyd-Max iterations over a discrete PDF grid."""
    tol, tol2 = 1e-7, np.finfo(float).eps * (x[-1] - x[0])
    C = np.array(init, dtype=float)
    prev_C = np.zeros(ncodewords)
    nx = len(x)

    def nearest(v):
        j = int(np.clip(np.searchsorted(x, v), 1, nx - 1))
        return j - 1 if abs(v - x[j - 1]) <= abs(x[j] - v) else j

    b = (C[:-1] + C[1:]) / 2.0
    for _ in range(100):
        b = (C[:-1] + C[1:]) / 2.0
        for i in range(ncodewords):
            if i == 0:
                b1, b2 = 0, nearest(b[0])
                if b2 == b1:
                    b2 = b1 + 1
            elif i == ncodewords - 1:
                b1, b2 = nearest(b[i - 1]), nx - 1
                if b2 == b1:
                    b1 = b2 - 1
            else:
                b1, b2 = nearest(b[i - 1]), nearest(b[i])
                if b2 <= b1:
                    if b1 > 0:
                        b1 = b2 - 1
                    elif b2 < nx - 1:
                        b2 = b1 + 1
            b2 = min(nx - 1, b2)
            xs, fs = x[b1 : b2 + 1], f[b1 : b2 + 1]
            I1, I2 = _trapz(xs * fs, xs), _trapz(fs, xs)
            if I2 == 0 or not np.isfinite(I1 / I2):
                f = f + np.finfo(float).tiny
                f = f / _trapz(f, x)
                fs = f[b1 : b2 + 1]
                I1, I2 = _trapz(xs * fs, xs), _trapz(fs, xs)
            C[i] = I1 / I2
        move = np.mean(np.abs(prev_C - C))
        rel = move / np.mean(np.abs(C)) if move > tol2 else move
        prev_C = C.copy()
        if rel < tol and rel < tol2:
            break
    return b


def psax_fit(train_windows, w, alphabet, seed=0):
    """Learns pSAX cutlines from training windows via Epanechnikov KDE, seeded k-means++, and Lloyd-Max."""
    T = paa(znorm(train_windows), w).ravel(order="F")
    f, x = _ksdensity_epanechnikov(T, np.asarray(train_windows).size)
    rng = np.random.default_rng(seed)
    init = np.sort(_kmeanspp(T, alphabet, rng))
    return _lloydmax(f, x, alphabet, init)


# --- cSAX ---


def _gaussfun(x, d, bw):
    """Computes a Gaussian-kernel weighted mean over neighbors using a 1001-entry lookup table."""
    ns = 1000
    xs = np.linspace(0.0, bw * bw, ns + 1)
    kfun = np.exp(-xs / (2.0 * bw * bw))
    wgt = kfun[_round(d / (bw * bw) * ns).astype(int)]
    return float(np.sum(x * wgt) / np.sum(wgt))


def _meanshift(points, multi_factor, rng):
    """Finds 1D density modes via seeded Gaussian Mean-Shift clustering matching HGMeanShiftCluster.m."""
    P = np.asarray(points, dtype=float)
    n = len(P)
    sig = min(_std(P), _iqr(P) / 1.34)
    if sig == 0:
        sig = max(_std(P), _iqr(P) / 1.34)
    bw = multi_factor * sig * 0.9686 * n ** (-1.0 / 7) + np.finfo(float).eps * (
        sig == 0
    )
    radius = bw * bw
    stop = 1e-3 * radius
    centres, members = [], []
    visited = np.zeros(n, dtype=bool)
    init = np.arange(n)
    while len(init):
        start = init[int(np.ceil((len(init) - 1e-6) * rng.random())) - 1]
        mean = P[start]
        mine = []
        while True:
            sq = (mean - P) ** 2
            inside = np.flatnonzero(sq < radius)
            old = mean
            if len(inside):
                mean = _gaussfun(P[inside], sq[inside], bw)
                mine.extend(inside.tolist())
                visited[inside] = True
            if abs(mean - old) <= stop:
                merge = -1
                for c, cen in enumerate(centres):
                    if (mean - cen) ** 2 < radius / 2 and len(centres) >= 2:
                        merge = c
                        break
                if merge >= 0:
                    nc, no = len(mine), len(members[merge])
                    members[merge] = sorted(set(members[merge]) | set(mine))
                    # Matches HGMeanShiftCluster.m merge update weighting the last two means.
                    centres[merge] = mean * nc / (nc + no) + old * no / (nc + no)
                else:
                    centres.append(mean)
                    members.append(mine)
                break
        init = np.flatnonzero(~visited)
    return np.asarray(centres)


def csax_fit(train_windows, w, seed=0, multi_factor=4.0):
    """Learns data-driven cSAX cutlines halfway between sorted Mean-Shift centers, falling back to 3-letter SAX if 1 cluster."""
    T = paa(znorm(train_windows), w).ravel(order="F")
    rng = np.random.default_rng(seed)
    centres = _meanshift(T, multi_factor, rng)
    while len(centres) < 2 and multi_factor > 0.5:
        multi_factor /= 2.0
        centres = _meanshift(T, multi_factor, rng)
    if len(centres) > 1:
        c = np.sort(centres)
        return c[:-1] + np.diff(c) / 2.0
    from scipy.stats import norm

    return norm.ppf(np.arange(1, 3) / 3.0)
