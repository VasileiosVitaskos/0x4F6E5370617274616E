#!/usr/bin/env python3
"""Synthetic streams with a known basis: sum of J sines whose frequencies set the subspace, changed in four ways."""

import numpy as np

KINDS = ("stationary", "slow_drift", "abrupt", "recurring")
N = 600_000  # [points] 24000 windows at stride 25
NOISE = 0.1  # white noise std against sines of amplitude ~1
# periods [points] of the J = 4 sines: each set spans its own 8-dim subspace of a 100-point window (sine + cosine each)
PERIODS = dict(A=(64.0, 40.0, 27.0, 18.0), B=(55.0, 22.0, 15.0, 11.0), C=(80.0, 33.0, 12.0, 9.0))
SEGMENTS = dict(stationary="A", abrupt="ABC", recurring="ABAB")  # equal parts; slow_drift glides A -> B


def frequencies(kind, n):
    """(n, J) frequency of every sine at every point, and the change points [points]."""
    if kind == "slow_drift":
        a, b = 1.0 / np.array(PERIODS["A"]), 1.0 / np.array(PERIODS["B"])
        s = np.linspace(0.0, 1.0, n)[:, None]
        return (1 - s) * a + s * b, []
    sets = SEGMENTS[kind]
    edges = np.arange(len(sets) + 1) * n // len(sets)
    f = np.empty((n, len(PERIODS["A"])))
    for name, lo, hi in zip(sets, edges[:-1], edges[1:]):
        f[lo:hi] = 1.0 / np.array(PERIODS[name])
    return f, [int(e) for e in edges[1:-1]]


def make(kind, n=N, seed=0):
    """(x (n,), change points [points]); phase is the running sum of frequency, so a change never jumps the signal."""
    if kind not in KINDS:
        raise ValueError("kind must be one of %s" % (KINDS,))
    rng = np.random.default_rng(seed)
    f, changes = frequencies(kind, n)
    J = f.shape[1]
    phase = 2 * np.pi * np.cumsum(f, axis=0) + rng.uniform(0, 2 * np.pi, J)
    t = np.arange(n)[:, None]
    # amplitudes wander slowly (periods 3000-9000 points), so windows spread inside the subspace and PCA has variance to learn
    amp = 1.0 + 0.6 * np.sin(2 * np.pi * t / rng.uniform(3000, 9000, J) + rng.uniform(0, 2 * np.pi, J))
    x = (amp * np.sin(phase)).sum(axis=1) + NOISE * rng.standard_normal(n)
    return x, changes


def make_correlation(d=2, n=N // 2, change=True, seed=0):
    """(X (n, d), change points [points]): channel pairs share one source; at n/2 the first pair's second channel flips sign."""
    # each channel alone keeps its kind of signal, only the pair's relation turns; d = 2 keeps the joint subspace at k = 8 dims,
    # so without the flip no epoch opens (checked), more pairs would need more components
    if d < 2 or d % 2:
        raise ValueError("d must be even: channels come in pairs")
    rng = np.random.default_rng(seed)
    X = np.empty((n, d))
    for p in range(d // 2):
        src, _ = make("stationary", n, seed + 1 + p)  # one source per pair, its own phases and amplitudes
        sign = np.ones(n)
        if change and p == 0:
            sign[n // 2 :] = -1.0  # moving together, then opposite
        X[:, 2 * p] = src + NOISE * rng.standard_normal(n)
        X[:, 2 * p + 1] = sign * src + NOISE * rng.standard_normal(n)
    return X, [n // 2] if change else []
