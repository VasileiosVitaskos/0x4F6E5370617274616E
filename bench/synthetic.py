#!/usr/bin/env python3
"""Synthetic streaming benchmarks with controlled subspace drift.

Generates univariate and multivariate streams composed of J = 4 sinusoids
whose frequencies define a known 8-dimensional window subspace, allowing
controlled evaluation of epoch detection across stationary, gradual,
abrupt, recurring, and cross-channel correlation-shift regimes.
"""

import numpy as np

# Supported univariate drift regimes.
KINDS = ("stationary", "slow_drift", "abrupt", "recurring")

# Default stream length [points] (yields 24,000 windows at stride 25).
N = 600_000

# Additive white Gaussian noise std relative to unit-scale sinusoidal amplitudes.
NOISE = 0.1

# Periods [points] of the J = 4 sinusoids per regime; each set spans a distinct
# 8-dimensional subspace (sine + cosine per frequency) over a 100-point window.
PERIODS = dict(
    A=(64.0, 40.0, 27.0, 18.0),
    B=(55.0, 22.0, 15.0, 11.0),
    C=(80.0, 33.0, 12.0, 9.0),
)

# Equal-length regime schedules for piecewise-stationary streams (slow_drift interpolates A -> B).
SEGMENTS = dict(stationary="A", abrupt="ABC", recurring="ABAB")


def frequencies(kind, n):
    """Builds the per-point instantaneous frequency schedule and ground-truth change points for a drift regime."""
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
    """Generates a phase-continuous univariate synthetic stream with slowly varying amplitudes and additive noise."""
    if kind not in KINDS:
        raise ValueError("kind must be one of %s" % (KINDS,))
    rng = np.random.default_rng(seed)
    f, changes = frequencies(kind, n)
    J = f.shape[1]
    # Integrate instantaneous frequency so regime transitions remain phase-continuous.
    phase = 2 * np.pi * np.cumsum(f, axis=0) + rng.uniform(0, 2 * np.pi, J)
    t = np.arange(n)[:, None]
    # Slowly modulate amplitudes (periods 3,000-9,000 points) so windows span the full subspace variance.
    amp = 1.0 + 0.6 * np.sin(
        2 * np.pi * t / rng.uniform(3000, 9000, J) + rng.uniform(0, 2 * np.pi, J)
    )
    x = (amp * np.sin(phase)).sum(axis=1) + NOISE * rng.standard_normal(n)
    return x, changes


def make_correlation(d=2, n=N // 2, change=True, seed=0):
    """Generates a multivariate stream where paired channels share a stationary source and flip sign at the midpoint."""
    # Each channel's marginal distribution stays stationary; only the cross-channel correlation reverses.
    # With d = 2 the joint subspace remains 8-dimensional, so no epoch opens when change=False.
    if d < 2 or d % 2:
        raise ValueError("d must be even: channels come in pairs")
    rng = np.random.default_rng(seed)
    X = np.empty((n, d))
    for p in range(d // 2):
        src, _ = make("stationary", n, seed + 1 + p)
        sign = np.ones(n)
        if change and p == 0:
            sign[
                n // 2 :
            ] = -1.0  # Flip from positive to negative cross-channel correlation
        X[:, 2 * p] = src + NOISE * rng.standard_normal(n)
        X[:, 2 * p + 1] = sign * src + NOISE * rng.standard_normal(n)
    return X, [n // 2] if change else []
