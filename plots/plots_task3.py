#!/usr/bin/env python3
"""Task 3 figures as paper-ready data: CSV laid out in Python plus PGFPlots .tex that only draws (layout code shared with task 1)."""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"),
)
import plots_task1 as p1  # noqa: E402

THETA = 35
ON = ("onspartan", "online_t%d" % THETA, "search", "ONSPARTAN")
STATIC = ("static", "spartan_static", "l1", "SPARTAN-static")
METHODS_3A = (
    ON,
    ("offspartan", "offline", "search", "OFFSPARTAN"),
    ("spartan", "spartan_batch", "l1", "SPARTAN"),
    STATIC,
    ("sax", "sax", "l1", "SAX"),
    ("sfa", "sfa", "l1", "SFA"),
    ("ed", "ed", "-", "ED"),
)
PAIRS_3A = tuple(
    (x, ON) for x in METHODS_3A if x[0] in ("static", "spartan", "sax", "sfa", "ed")
)  # y = ONSPARTAN
METHODS_3B = (
    ("per_channel", "per_channel", "search", "per channel"),
    ("shared", "shared", "search", "shared basis"),
)
SCORES = ("vus_pr", "vus_roc", "auc_pr", "auc_roc")
LENGTH_BINS = (0, 400, 2000, np.inf)  # [windows] the bins the old task 3 split by
ALARMS = (0.5, 1.0, 2.0)
PAD = 3  # [windows] shown on each side of an example event
N_EXAMPLES = 3


def retarget(tex):
    """Task 1's template with task 3's folder macro and per-series wording."""
    return (
        tex.replace(r"\taskoneout", r"\taskthreeout")
        .replace("plots/out/task1/", "plots/out/task3/")
        .replace("accuracy per dataset", "VUS-PR per series")
        .replace("datasets", "series")
    )


CD_TEX = retarget(p1.CD_TEX)
PAIR_TEX = retarget(p1.PAIR_TEX)
HEAD = (
    r"\providecommand{\taskthreeout}{}%% paper: \newcommand{\taskthreeout}{plots/out/task3/} once, before the first \input"
    + "\n"
)

LENGTH_TEX = (
    HEAD
    + r"""%% %(name)s: ONSPARTAN - SPARTAN-static VUS-PR per series against its windows, %(n)d series; bins: mean. Data: %(name)s*.csv
\begin{tikzpicture}
\begin{axis}[width=0.9\linewidth, height=0.45\linewidth, xmode=log, xmin=%(x0)g, xmax=%(x1)g, xlabel={windows per series},
  ylabel={VUS-PR: ONSPARTAN $-$ static}, grid=major, grid style={dashed, gray!30}, tick label style={font=\footnotesize},
  scaled y ticks=false, yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}]
  \addplot[only marks, mark=*, mark size=0.8pt, blue!60!black, fill opacity=0.4, draw opacity=0.4] table[col sep=comma, x=x, y=y] {\taskthreeout %(name)s.csv};
  \addplot[thick, black, mark=square*, mark size=2pt, nodes near coords, point meta=explicit symbolic,
    every node near coord/.style={font=\scriptsize, anchor=south, fill=white, fill opacity=0.8, text opacity=1, inner sep=1pt}] table[col sep=comma, x=x, y=mean, meta=text] {\taskthreeout %(name)s_bins.csv};
  \addplot[red!70!black, thick, domain=%(x0)g:%(x1)g, samples=2] {0};
\end{axis}
\end{tikzpicture}
"""
)

TABLE_TEX = (
    HEAD
    + r"""%% %(name)s: %(what)s. Data: %(name)s.csv
\begin{tabular}{%(cols)s}
\toprule
%(head)s \\
\midrule
%(body)s
\bottomrule
\end{tabular}
"""
)

EXAMPLE_TEX = (
    HEAD
    + r"""%% %(name)s: %(series)s, event at points %(a)d-%(b)d (shaded), caught by the shared basis and missed per channel at one alarm count at least.
%% needs \usepgfplotslibrary{groupplots}; channels min-max scaled inside the shown span. Data: %(name)s.csv
\begin{tikzpicture}
\begin{groupplot}[group style={group size=1 by %(panels)d, vertical sep=2pt, xticklabels at=edge bottom},
  width=0.95\linewidth, height=2.4cm, xmin=%(x0)d, xmax=%(x1)d, ymin=-0.05, ymax=1.05, ytick=\empty, scaled x ticks=false,
  tick label style={font=\footnotesize, /pgf/number format/1000 sep={}}, ylabel style={font=\footnotesize, rotate=-90, anchor=east}]
%(plots)s
\end{groupplot}
\end{tikzpicture}
"""
)


def read(paths):
    """Rows of task3a/task3b without errors, each with its group: (task, archive, stride)."""
    rows = []
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if (
                    r["task"] not in ("task3a", "task3b")
                    or r["error"]
                    or r["value"] == ""
                ):
                    continue
                stride = int(r["config"].rsplit("_s", 1)[1])
                archive = (
                    "adm"
                    if r["task"] == "task3b"
                    else ("uad" if "/" in r["dataset"] else "adu")
                )
                r["group"] = "%s_s%d" % (archive, stride)
                r["path"] = path
                rows.append(r)
    return rows


LABELS = dict(uad="TSB-UAD", adu="TSB-AD-U", adm="TSB-AD-M")


def label(group):
    archive, stride = group.split("_")
    return "%s %s" % (LABELS[archive], stride)


def table(rows, group, metric):
    """{(series, method, form): value} of one group and metric."""
    return {
        (r["dataset"], r["method"], r["form"]): float(r["value"])
        for r in rows
        if r["group"] == group and r["metric"] == metric
    }


def column(v, series, spec):
    return np.array([v.get((s, spec[1], spec[2]), np.nan) for s in series])


def seconds(rows, group, spec, series):
    s = {
        (r["dataset"]): float(r["seconds"])
        for r in rows
        if r["group"] == group
        and r["method"] == spec[1]
        and r["form"] == spec[2]
        and r["metric"] == "vus_pr"
    }
    return np.array([s.get(x, np.nan) for x in series])


def tex_table(out, name, what, head, body_rows):
    cols = "l" + "r" * (len(head) - 1)
    body = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in body_rows)
    return p1._tex(
        out,
        name + ".tex",
        TABLE_TEX
        % dict(name=name, what=what, cols=cols, head=" & ".join(head), body=body),
    )


def summary(rows, group, specs, series, out, name):
    """Mean of every score and of seconds per method, over series complete for every method."""
    vals = {
        sc: np.column_stack([column(table(rows, group, sc), series, s) for s in specs])
        for sc in SCORES
    }
    secs = np.column_stack([seconds(rows, group, s, series) for s in specs])
    keep = ~np.isnan(vals["vus_pr"]).any(axis=1)
    if (
        not keep.any()
    ):  # no series has every method (e.g. the flat ones, where SPARTAN-static fails)
        return []
    recs = []
    for j, s in enumerate(specs):
        rec = dict(method=s[3])
        rec.update({sc: "%.4f" % np.nanmean(vals[sc][keep, j]) for sc in SCORES})
        rec["seconds"] = "%.2f" % np.nanmean(secs[keep, j])
        recs.append(rec)
    head = ["method", "VUS-PR", "VUS-ROC", "AUC-PR", "AUC-ROC", "seconds"]
    return [
        p1._write(out, name + ".csv", recs),
        tex_table(
            out,
            name,
            "means over %d series complete for every method" % keep.sum(),
            head,
            [list(r.values()) for r in recs],
        ),
    ]


def length_gain(rows, group, series, out):
    """ONSPARTAN - static per series against its windows, and the bins' means."""
    v = table(rows, group, "vus_pr")
    nw = column(table(rows, group, "n_windows"), series, ("", "-", "-"))
    diff = column(v, series, ON) - column(v, series, STATIC)
    keep = ~(np.isnan(diff) | np.isnan(nw))
    if keep.sum() < 1:
        return []
    x, y = nw[keep], diff[keep]
    name = "length_%s" % group
    bins = []
    for lo, hi in zip(LENGTH_BINS[:-1], LENGTH_BINS[1:]):
        m = (x >= lo) & (x < hi)
        if m.any():
            bins.append(
                dict(
                    x="%.1f" % np.exp(np.log(x[m]).mean()),
                    mean="%.5f" % y[m].mean(),
                    wins="%.3f" % np.mean(y[m] > 0),
                    n=int(m.sum()),
                    text="%d of %d" % (np.sum(y[m] > 0), m.sum()),
                )
            )  # no comma: pgfplots reads no quoted fields
    return [
        p1._write(
            out, name + ".csv", [dict(x="%d" % a, y="%.6f" % b) for a, b in zip(x, y)]
        ),
        p1._write(out, name + "_bins.csv", bins),
        p1._tex(
            out,
            name + ".tex",
            LENGTH_TEX % dict(name=name, n=len(x), x0=x.min() / 1.5, x1=x.max() * 1.5),
        ),
    ]


def thetas(rows, group, series, out):
    """VUS-PR, W/T/L against static and mean epochs for every theta that ran."""
    v = table(rows, group, "vus_pr")
    t1, t2 = table(rows, group, "epochs_t1"), table(rows, group, "epochs_t2")
    st = column(v, series, STATIC)
    found = sorted(
        {
            int(r["method"][len("online_t") :])
            for r in rows
            if r["group"] == group and r["method"].startswith("online_t")
        }
    )
    cols = {t: column(v, series, ("", "online_t%d" % t, "search", "")) for t in found}
    keep = (
        ~np.isnan(st) & ~np.isnan(np.column_stack(list(cols.values()))).any(axis=1)
        if found
        else None
    )
    if not found or keep.sum() < 1:
        return []
    recs = []
    for t in found:
        y, x = cols[t][keep], st[keep]
        recs.append(
            dict(
                theta=t,
                vus_pr="%.4f" % y.mean(),
                win=int((y > x).sum()),
                tie=int((y == x).sum()),
                loss=int((y < x).sum()),
                epochs_t1="%.1f"
                % np.nanmean(column(t1, series, ("", "online_t%d" % t, "-", ""))[keep]),
                epochs_t2="%.1f"
                % np.nanmean(column(t2, series, ("", "online_t%d" % t, "-", ""))[keep]),
            )
        )
    name = "theta_%s" % group
    head = [r"$\theta$", "VUS-PR", "W", "T", "L", "type 1", "type 2"]
    return [
        p1._write(out, name + ".csv", recs),
        tex_table(
            out,
            name,
            "ONSPARTAN per theta against SPARTAN-static over %d series" % keep.sum(),
            head,
            [list(r.values()) for r in recs],
        ),
    ]


def votes(rows, out):
    """One vote per series and alarm count: the method that caught more of its events; exact sign test on the non-tied series."""
    recs = []
    for q in ALARMS:
        cell = defaultdict(lambda: defaultdict(int))  # series -> b, c
        for r in rows:
            if (
                r["group"].startswith("adm")
                and r["method"] == "-"
                and r["form"] == "k%g" % q
                and r["metric"] in ("b", "c")
            ):
                cell[r["dataset"]][r["metric"]] += int(float(r["value"]))
        if not cell:
            continue
        sh = sum(
            v["b"] > v["c"] for v in cell.values()
        )  # b: events caught only by the shared basis
        pc = sum(v["c"] > v["b"] for v in cell.values())  # c: only per channel
        p = binomtest(sh, sh + pc, 0.5).pvalue if sh + pc else 1.0
        recs.append(
            dict(
                alarms="%gk" % q,
                shared=sh,
                ties=len(cell) - sh - pc,
                per_channel=pc,
                series=len(cell),
                sign_p="%.3g" % p,
            )
        )
    if not recs:
        return []
    head = ["alarms", "shared", "ties", "per channel", "series", "sign test $p$"]
    return [
        p1._write(out, "votes.csv", recs),
        tex_table(
            out,
            "votes",
            "series won by each method (more of their events caught by it alone), exact sign test on the non-tied series",
            head,
            [list(r.values()) for r in recs],
        ),
    ]


def examples(rows, tsb_dir, out):
    """Up to N_EXAMPLES events (one per series) caught by the shared basis and missed per channel at one alarm count at least."""
    import task3b_multivariate as t3b

    pick = []
    for path in sorted({r["path"] for r in rows if r["group"].startswith("adm")}):
        folder = os.path.join(os.path.dirname(path), "events")
        if not os.path.isdir(folder):
            continue
        for series in sorted(os.listdir(folder)):
            with open(os.path.join(folder, series)) as f:
                evs = [
                    e
                    for e in csv.DictReader(f)
                    if any(
                        e["shared_k%g" % q] == "1" and e["per_channel_k%g" % q] == "0"
                        for q in ALARMS
                    )
                ]
            if evs:
                stride = int(
                    next(r["config"] for r in rows if r["dataset"] == series).rsplit(
                        "_s", 1
                    )[1]
                )
                pick.append((series, int(evs[0]["start"]), int(evs[0]["end"]), stride))
    files = []
    for i, (series, a, b, stride) in enumerate(pick[:N_EXAMPLES]):
        X, lab = t3b.load_series(os.path.join(tsb_dir, series))
        p = t3b.prepared(X, stride)
        score = {
            m: t3b.t3.point_scores(fn(p)[0], p["starts"], len(X))
            for m, fn in t3b.METHODS
        }
        x0, x1 = max(0, a - PAD * t3b.WINDOW), min(len(X), b + PAD * t3b.WINDOW)
        seg = X[x0:x1]
        span = seg.max(axis=0) - seg.min(axis=0)
        scaled = (seg - seg.min(axis=0)) / np.where(span > 0, span, 1)
        recs = []
        for j, t in enumerate(range(x0, x1)):
            rec = dict(
                t=t,
                label=int(lab[t]),
                shared="%.5f" % score["shared"][t],
                per_channel="%.5f" % score["per_channel"][t],
            )
            rec.update({"c%d" % c: "%.5f" % scaled[j, c] for c in range(X.shape[1])})
            recs.append(rec)
        name = "example_%d" % (i + 1)
        src = r"{\taskthreeout %s.csv}" % name
        shade = (
            r"  \addplot[const plot, fill=red!12, draw=none, forget plot] table[col sep=comma, x=t, y=label] %s \closedcycle;"
            % src
        )
        plots = []
        for c in range(X.shape[1]):
            plots += [
                r"\nextgroupplot[ylabel={$x_{%d}$}]" % (c + 1),
                shade,
                r"  \addplot[thin, black] table[col sep=comma, x=t, y=c%d] %s;"
                % (c, src),
            ]
        plots += [
            r"\nextgroupplot[ylabel={score}, xlabel={point}, legend style={font=\footnotesize, at={(0.01,0.97)}, anchor=north west}]",
            shade,
            r"  \addplot[thick, blue!70!black] table[col sep=comma, x=t, y=shared] %s; \addlegendentry{shared basis}"
            % src,
            r"  \addplot[thick, orange!80!black, dashed] table[col sep=comma, x=t, y=per_channel] %s; \addlegendentry{per channel}"
            % src,
        ]
        files += [
            p1._write(out, name + ".csv", recs),
            p1._tex(
                out,
                name + ".tex",
                EXAMPLE_TEX
                % dict(
                    name=name,
                    series=series.replace("_", r"\_"),
                    a=a,
                    b=b,
                    panels=X.shape[1] + 1,
                    x0=x0,
                    x1=x1 - 1,
                    plots="\n".join(plots),
                ),
            ),
        ]
    return files, len(pick[:N_EXAMPLES])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="results.csv of task 3a / 3b runs, or their shards",
    )
    ap.add_argument(
        "--tsb-dir",
        default=os.environ.get("TSB_AD_M"),
        help="TSB-AD-M folder for the 3b examples; default: $TSB_AD_M",
    )
    args = ap.parse_args()
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "out", "task3"
    )  # plots/out/task3/
    os.makedirs(out, exist_ok=True)
    rows = read(args.results)
    groups = sorted({r["group"] for r in rows}, key=lambda g: (g.startswith("adm"), g))
    print("plots  task3  %d files" % len(args.results))
    files, counts = [], dict(cd=0, pair=0, length=0, table=0, example=0)
    for g in groups:
        series = sorted({r["dataset"] for r in rows if r["group"] == g})
        v = table(rows, g, "vus_pr")
        if g.startswith("adm"):
            n_ev = sum(
                int(float(r["value"]))
                for r in rows
                if r["group"] == g and r["metric"] == "events"
            )
            print("  3b  %-14s %5d series, %d events" % (label(g), len(series), n_ev))
            x_spec, y_spec = METHODS_3B
            made, _ = p1.pairwise(
                column(v, series, x_spec),
                column(v, series, y_spec),
                x_spec,
                (y_spec[0] + "_" + g,) + y_spec[1:],
                out,
                PAIR_TEX,
            )
            files += made
            counts["pair"] += bool(made)
            made = summary(rows, g, METHODS_3B, series, out, "summary_" + g)
            files += made
            counts["table"] += bool(made)
            continue
        print("  3a  %-14s %5d series" % (label(g), len(series)))
        made = p1.cd_layout(
            METHODS_3A,
            np.column_stack([column(v, series, s) for s in METHODS_3A]),
            "cd_" + g,
            out,
            CD_TEX,
        )
        files += made
        counts["cd"] += bool(made)
        for x_spec, y_spec in PAIRS_3A:
            made, _ = p1.pairwise(
                column(v, series, x_spec),
                column(v, series, y_spec),
                x_spec,
                (y_spec[0] + "_" + g,) + y_spec[1:],
                out,
                PAIR_TEX,
            )
            files += made
            counts["pair"] += bool(made)
        made = length_gain(rows, g, series, out)
        files += made
        counts["length"] += bool(made)
        for made in (
            summary(rows, g, METHODS_3A, series, out, "summary_" + g),
            thetas(rows, g, series, out),
        ):
            files += made
            counts["table"] += bool(made)
    made = votes(rows, out)
    files += made
    counts["table"] += bool(made)
    if any(g.startswith("adm") for g in groups):
        if args.tsb_dir:
            made, counts["example"] = examples(rows, args.tsb_dir, out)
            files += made
        else:
            print("  no --tsb-dir: 3b examples skipped")
    n_tex = sum(f.endswith(".tex") for f in files)
    print(
        "wrote  %s/  %d files  (%d CD, %d pairwise, %d length, %d tables, %d examples, %d tex)"
        % (
            out,
            len(files),
            counts["cd"],
            counts["pair"],
            counts["length"],
            counts["table"],
            counts["example"],
            n_tex,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
