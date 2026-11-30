"""pSAX and cSAX in Python: a port of the authors' MATLAB code.

    K. Bountrogiannis, G. Tzagkarakis and P. Tsakalides, "Distribution
    Agnostic Symbolic Representations for Time Series Dimensionality
    Reduction and Online Anomaly Detection", IEEE TKDE, 2022.
    MATLAB: github.com/kbountro/pSAX, github.com/kbountro/cSAX (GPL v3)

This file follows their pSAX_overlap.m and cSAX_overlap.m, and the helpers
they call, line by line: each window z-normed on its own, PAA, cut lines
learned from the training windows' PAA values, then SAX letters.

    pSAX  cut lines from a Lloyd-Max quantizer on a kernel density estimate
          (Epanechnikov kernel, their bandwidth rule), started by k-means++
    cSAX  cut lines halfway between Mean-Shift cluster centres; the number
          of letters is chosen by the data, not given

Where MATLAB and numpy differ by default, MATLAB's choice is kept: std with
n-1, prctile's midpoint rule (numpy 'hazen'), round half away from zero.
Their random draws (k-means++, Mean-Shift seeds) take a seeded generator.

One deviation, needed for the lower bound: cSAX's centres are sorted before
the cut lines are taken between neighbours. Their code takes them in the
order Mean-Shift found them, which can give cut lines out of order.

Being a port of GPL v3 code, this file is GPL v3.
"""

import numpy as np

NORM_THRESH = 0.001  # timeseries2symbol.m: below this spread, centre only

# MATLAB's trapz; numpy 2 renamed it trapezoid
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _round(x):
    """MATLAB round: half away from zero (numpy's goes to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _std(x):
    """MATLAB std: normalised by n - 1."""
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _iqr(x):
    """MATLAB iqr: prctile's midpoint rule, numpy method 'hazen'."""
    q75, q25 = np.percentile(x, [75, 25], method="hazen")
    return float(q75 - q25)


def znorm(windows):
    """Each window z-normed on its own as timeseries2symbol.m does: std with
    n - 1, and a window whose std is under NORM_THRESH only centred.
    (n, m) -> (n, m)."""
    X = np.asarray(windows, dtype=float)
    mean = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, ddof=1, keepdims=True)
    flat = sd < NORM_THRESH
    return np.where(flat, X - mean, (X - mean) / np.where(flat, 1.0, sd))


def paa(windows, w):
    """tsPAA.m on every row: the means of w equal pieces. When w does not
    divide m, every point is repeated w times first, so the pieces are
    exact fractions (Keogh's way). (n, m) -> (n, w)."""
    X = np.asarray(windows, dtype=float)
    n, m = X.shape
    if m == w:
        return X.copy()
    if m % w == 0:
        return X.reshape(n, w, m // w).mean(axis=2)
    return np.repeat(X, w, axis=1).reshape(n, w, m).mean(axis=2)


def letters(windows, w, cutlines):
    """SAX letters of windows with the given cut lines, as their
    map_to_string: the letter is the number of cut lines <= the PAA value
    (0-based). (n, m) -> (n, w) ints."""
    P = paa(znorm(windows), w)
    return np.searchsorted(np.asarray(cutlines), P, side="right")


def mindist(Wq, Wc, cutlines, m):
    """The SAX lower bound with these cut lines, for windows of m points
    and words of w letters: neighbouring letters are 0 apart, letters r < c
    further apart are cut[c-1] - cut[r] apart, and
        MINDIST = sqrt(m / w) * sqrt(sum_j gap_j^2)
    (len(Wq), len(Wc))."""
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


# --------------------------------------------------------------------------
# pSAX
# --------------------------------------------------------------------------


def _ksdensity_epanechnikov(y, npoints):
    """ksdensity(y, 'npoints', npoints, 'Kernel', 'epanechnikov') with their
    bandwidth (mvksdensity.m): sig = min(std, iqr / 1.34), then
        u = sig * 2.3449 * n^(-1/5)
    The grid spans [min - sqrt(5) u, max + sqrt(5) u]; the kernel has unit
    variance, K(z) = 0.75 (1 - z^2 / 5) / sqrt(5) for |z| < sqrt(5), and
        f(x) = (1 / (n u)) * sum_i K((x - y_i) / u)
    K is a quadratic in x, so f comes from prefix sums of 1, y, y^2 over the
    points within sqrt(5) u of each x. Returns (f, x)."""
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
    sq = cnt * x * x - 2.0 * x * sy + syy  # sum of (x - y_i)^2 in the window
    f = 0.75 / a * (cnt - 0.2 * sq / (u * u)) / (n * u)
    return np.maximum(f, 0.0), x


def _kmeanspp(X, k, rng):
    """kmeanspp.m on 1-D data: one pass of the k-means++ draws (their loop
    runs once). Returns the k centres, unsorted."""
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
    """lloydmax.m with initial codewords: up to 100 rounds of bounds halfway
    between codewords, then each codeword the centroid of f over its
    interval (trapezoids on the grid x). Returns the bounds b of the last
    round, as theirs does."""
    tol, tol2 = 1e-7, np.finfo(float).eps * (x[-1] - x[0])
    C = np.array(init, dtype=float)
    prev_C = np.zeros(ncodewords)
    nx = len(x)

    def nearest(v):
        # [~, i] = min(abs(v - x)) on a sorted grid, first index on a tie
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
    """pSAX cut lines (alphabet - 1 of them) from the training windows:
    PAA values of the z-normed windows, their density, Lloyd-Max started by
    k-means++. npoints = the number of raw training samples, as theirs."""
    T = paa(znorm(train_windows), w).ravel(order="F")
    f, x = _ksdensity_epanechnikov(T, np.asarray(train_windows).size)
    rng = np.random.default_rng(seed)
    init = np.sort(_kmeanspp(T, alphabet, rng))
    return _lloydmax(f, x, alphabet, init)


# --------------------------------------------------------------------------
# cSAX
# --------------------------------------------------------------------------


def _gaussfun(x, d, bw):
    """gaussfun.m: the weighted mean of x under a Gaussian kernel read from
    a table of 1001 ticks over [0, bw^2] (d: squared distances)."""
    ns = 1000
    xs = np.linspace(0.0, bw * bw, ns + 1)
    kfun = np.exp(-xs / (2.0 * bw * bw))
    wgt = kfun[_round(d / (bw * bw) * ns).astype(int)]
    return float(np.sum(x * wgt) / np.sum(wgt))


def _meanshift(points, multi_factor, rng):
    """HGMeanShiftCluster.m on 1-D data with the 'gaussian' kernel. Returns
    the cluster centres in the order found."""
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
                    # as theirs: the merged centre weighs this cluster's
                    # last two means, not the old centre
                    centres[merge] = mean * nc / (nc + no) + old * no / (nc + no)
                else:
                    centres.append(mean)
                    members.append(mine)
                break
        init = np.flatnonzero(~visited)
    return np.asarray(centres)


def csax_fit(train_windows, w, seed=0, multi_factor=4.0):
    """cSAX cut lines from the training windows: Mean-Shift on the PAA
    values (multi_factor 4, as their cSAX_overlap.m; halved while fewer
    than two clusters come out, down to 0.5), cut lines halfway between
    neighbouring centres. If Mean-Shift still finds one cluster, the SAX
    cut lines for 3 letters, as theirs."""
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
