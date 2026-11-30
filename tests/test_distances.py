#!/usr/bin/env python3
"""The C's lower bounds against the Python ones they replace, and against
the true distance.

For every golden case: the run through encode(), a sample of its rows, and
every bound between every pair of the sample, three ways (search, box, join).
Compared against tools/compare_stages.py online_distances, the code the
tasks used until now, whose same-epoch MINDIST is the authors' own
spartan_pca_mindist:

    max rel   the largest |C - Python| / max(1, Python) over all pairs. The
              two add the same numbers in a different order (numpy and BLAS
              against plain loops), so the last bits may differ: the test is
              that nothing differs beyond 1e-12
    near 0    pairs whose two epochs span (almost) the same subspace, a type 1
              and its predecessor: theta is ~0 and both sides compute its
              sine as sqrt(1 - cos^2), which turns a rounding of 1e-16 in the
              cosine into ~1e-8 in the sine, times r. Reported apart, with a
              limit of 1e-6 absolute: a wrong formula would be off by a cell,
              tenths at least
    live      rep.query on the sample's own raw windows, taken as live, against
              rep.distance(search) on the pairs where the query row is not
              older than the candidate: both cut the query window in the
              candidate's epoch, so they must agree to the last bit. The
              query is also run on the same windows plus noise, which belong
              to no epoch, and those bounds join the LB<=ED count
    l1        the symbolic L1 (metric="l1", search form) against numpy: the
              later window cut again in the older epoch, then sum |a - b|;
              and the live L1 against the stored L1, as for live. Integers,
              so they must agree exactly
    LB<=ED    pairs where a bound came out ABOVE the true distance between
              the two z-normed windows. A lower bound that is not one would
              be a wrong search answer, not a loose one. Must be 0

Raw-window runs (window_znorm = false) are checked on search only: box and
join must refuse them, and the test checks that they do.

    python3 tests/test_distances.py
    python3 tests/test_distances.py --spartan-repo ~/devvit/SPARTAN
"""

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import compare_stages as cs  # noqa: E402
import golden  # noqa: E402
from test_python_cli import REBASE, read_frames  # noqa: E402

import onlinespartan as osp  # noqa: E402

SAMPLE = 300
SEED = 0
TOL = 1e-12
NEAR_DEG = 1e-3  # two epochs closer than this [degrees] count as near 0
NEAR_TOL = 1e-6  # absolute, for those pairs only
EPS = 1e-12  # SPARTAN_EPS


class GapMindist:
    """Stand-in for the authors' spartan_pca_mindist when their checkout is
    not found: the same gap rule on their breakpoint layout (a leading -MAX
    and a trailing +MAX, so cell s is [mdb[s], mdb[s+1]])."""

    @staticmethod
    def spartan_pca_mindist(w1, w2, mdb):
        out = np.zeros((len(w1), len(w2)))
        with np.errstate(over="ignore", invalid="ignore"):
            for j, b in enumerate(mdb):
                lo1, hi1 = b[w1[:, j]], b[w1[:, j] + 1]
                lo2, hi2 = b[w2[:, j]], b[w2[:, j] + 1]
                g = np.maximum(
                    0.0,
                    np.maximum(
                        lo2[None, :] - hi1[:, None], lo1[:, None] - hi2[None, :]
                    ),
                )
                out += g * g
        return np.sqrt(out)


def znorm_like_c(X, d, m_time):
    """spartan.c znorm_row, channel by channel, in the same order of the same
    operations, so the windows are the C's to the last bit (numpy's mean
    and sum add in another order)."""
    out = np.array(X, dtype=np.float64)
    for row in out:
        for c in range(d):
            seg = row[c * m_time : (c + 1) * m_time]
            s = 0.0
            for v in seg:
                s += v
            mean = s / m_time
            var = 0.0
            for v in seg:
                dv = v - mean
                var += dv * dv
            inv = 1.0 / (math.sqrt(var / m_time) + EPS)
            for i in range(m_time):
                seg[i] = (seg[i] - mean) * inv
    return out


def python_eps(rep):
    """The run's epochs in the shape compare_stages reads them."""
    eps = []
    for e in rep.epochs:
        cuts = [
            [
                float("inf") if v == osp.DBL_MAX else float(v)
                for v in e["bkpt"][j, : int(a)]
            ]
            for j, a in enumerate(e["alphabet"])
        ]
        alpha = [int(a) for a in e["alphabet"]]
        eps.append(
            dict(
                basis=e["basis"],
                bkpt=cuts,
                alpha=alpha,
                mdb=cs.to_mindist_breakpoints(cuts, alpha),
            )
        )
    return eps


def l1_reference(rep, rows, x):
    """The symbolic L1 of every pair of rows, search form, in numpy: a pair
    lives in the older epoch, the later window (x, as the C saw it) cut
    again there with compare_stages.digitize, then sum |a - b|."""
    eps = python_eps(rep)
    e, W = rep.epoch_of[rows], rep.words[rows].astype(int)
    out = np.zeros((len(rows), len(rows)))
    for eo in np.unique(e):
        ic = np.flatnonzero(e == eo)
        for en in np.unique(e[e >= eo]):
            iq = np.flatnonzero(e == en)
            Wq = (
                W[iq]
                if en == eo
                else cs.digitize(
                    x[iq] @ eps[eo]["basis"].T, eps[eo]["bkpt"], eps[eo]["alpha"]
                )
            )
            d = np.abs(Wq[:, None, :] - W[ic][None, :, :]).sum(axis=2)
            out[np.ix_(iq, ic)] = d
            out[np.ix_(ic, iq)] = d.T
    return out


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--spartan-repo", default="~/devvit/SPARTAN")
    args = ap.parse_args()
    repo = os.path.expanduser(args.spartan_repo)
    found = any(
        os.path.exists(os.path.join(repo, *p))
        for p in (
            ("benchmark", "util", "distance_vectorized.py"),
            ("TSB_Symbolic", "util", "distance_vectorized.py"),
        )
    )
    dist = cs.load_their_distances(repo) if found else GapMindist()

    print(
        "distances, C against compare_stages   their mindist: %s"
        % (repo if found else "NOT FOUND, the gap rule stands in")
    )
    print()
    print(
        "%-28s %-5s %6s  %-9s %-11s %-11s %-21s %-9s %-9s %s"
        % (
            "case",
            "build",
            "pairs",
            "search",
            "box",
            "join",
            "near 0 (box, join)",
            "live",
            "l1",
            "LB<=ED",
        )
    )
    worst, worst_near, viol_total = 0.0, 0.0, 0
    for name, build, _, _, _ in golden.selected(args.cases):
        case_dir = os.path.join(golden.GOLD, golden.case_id(name, build))
        meta = json.load(open(os.path.join(case_dir, "case.json")))
        frames = read_frames(
            golden.input_path(meta["input"], create=False), meta["channels"]
        )
        rep = osp.encode(frames, dict(meta["extra"]), rebase=REBASE[meta["build"]])
        rng = np.random.default_rng(SEED)
        rows = np.sort(
            rng.choice(len(rep.words), size=min(SAMPLE, len(rep.words)), replace=False)
        )
        d = int(rep.settings["channels"])
        m_time = int(rep.settings["window"])
        znorm = rep.settings["window_znorm"] == "true"
        raw = rep.windows(rows, frames)
        x = znorm_like_c(raw, d, m_time) if znorm else raw
        with np.errstate(over="ignore", invalid="ignore"):
            p_search, p_box, p_join, apart, _ = cs.online_distances(
                dist,
                rep.window[rows],
                rep.words[rows],
                rep.epoch_of[rows],
                python_eps(rep),
                x,
                x,
                d * m_time,
                EPS,
            )
        ed = np.sqrt(
            np.maximum(
                (x * x).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2.0 * x @ x.T, 0.0
            )
        )
        near = (
            (apart >= 0.0)
            & (apart < NEAR_DEG)
            & (rep.epoch_of[rows][:, None] != rep.epoch_of[rows][None, :])
        )
        cells, viol, near_max = [], 0, []
        for form, ref in (("search", p_search), ("box", p_box), ("join", p_join)):
            if not znorm and form != "search":
                try:
                    rep.distance(rows, rows, form, frames=frames)
                    cells.append("NOT REFUSED")
                    worst = max(worst, 1.0)
                except ValueError:
                    cells.append("refused ok")
                continue
            D = rep.distance(rows, rows, form, frames=frames)
            far = ~near if form != "search" else np.ones_like(near)
            r = rel(D[far], ref[far])
            worst = max(worst, r)
            cells.append("%.1e" % r)
            if form != "search" and near.any():
                a = float(np.max(np.abs(D[near] - ref[near])))
                near_max.append(a)
                worst_near = max(worst_near, a)
            viol += int(np.sum(D > ed * (1.0 + 1e-9) + 1e-9))
        # Live: the same windows as queries, then the same windows plus noise
        e = rep.epoch_of[rows]
        not_older = e[:, None] >= e[None, :]
        D_live = rep.query(raw, rows)
        r = rel(
            D_live[not_older],
            rep.distance(rows, rows, "search", frames=frames)[not_older],
        )
        worst = max(worst, r)
        cells.append("%.1e" % r)
        # L1, search form, against numpy; live L1 against the stored L1
        D_l1 = rep.distance(rows, rows, "search", frames=frames, metric="l1")
        r = max(
            rel(D_l1, l1_reference(rep, rows, x)),
            rel(rep.query(raw, rows, metric="l1")[not_older], D_l1[not_older]),
        )
        worst = max(worst, r)
        cells.append("%.1e" % r)
        noisy = raw + rng.normal(0.0, 0.1 * raw.std(), raw.shape)
        xn = znorm_like_c(noisy, d, m_time) if znorm else noisy
        ed_n = np.sqrt(
            np.maximum(
                (xn * xn).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2.0 * xn @ x.T,
                0.0,
            )
        )
        viol += int(np.sum(rep.query(noisy, rows) > ed_n * (1.0 + 1e-9) + 1e-9))
        viol_total += viol
        near_cell = (
            "%d, max %.1e" % (int(near.sum()), max(near_max)) if near_max else "-"
        )
        print(
            "%-28s %-5s %6d  %-9s %-11s %-11s %-21s %-9s %-9s %d "
            "violations"
            % (
                name,
                build,
                len(rows) ** 2,
                *cells[:3],
                near_cell,
                cells[3],
                cells[4],
                viol,
            )
        )
    print()
    ok = worst <= TOL and worst_near <= NEAR_TOL and viol_total == 0
    print(
        "%s: largest difference %.1e (limit %.0e), near 0 %.1e (limit "
        "%.0e), %d violations"
        % ("PASS" if ok else "FAIL", worst, TOL, worst_near, NEAR_TOL, viol_total)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
