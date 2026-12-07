#!/usr/bin/env python3
"""Task 4 figures as paper-ready data: CSV laid out in Python plus PGFPlots .tex that only draws (layout code shared with task 1)."""

import argparse
import csv
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"),
)
import plots_task1 as p1  # noqa: E402
import synthetic  # noqa: E402

MAIN = "w8_a4_l0.5"
ON = ("onspartan", "online_t35", "search", "ONSPARTAN")
BOX = ("box", "online_t35", "box", "ONSPARTAN box")
JOIN = ("join", "online_t35", "join", "ONSPARTAN join")
METHODS = (
    ON,
    ("offspartan", "offline", "search", "OFFSPARTAN"),
    ("spartan", "spartan_batch", "mindist", "SPARTAN"),
    ("static", "spartan_static", "mindist", "SPARTAN-static"),
    ("sax", "sax", "mindist", "SAX"),
    ("sfa", "sfa", "mindist", "SFA"),
)
PAIRS = (
    (METHODS[2], ON),
    (METHODS[4], ON),
    (METHODS[5], ON),
    (BOX, ON),
    (JOIN, ON),
)  # y = ONSPARTAN search
DRIFT = (
    ("static", "static", "mindist", "SPARTAN-static"),
    ("batch", "batch_rebuilt", "mindist", "batch rebuilt"),
    ("on_search", "online_t35", "search", "ONSPARTAN"),
    ("on_box", "online_t35", "box", "ONSPARTAN box"),
    ("on_join", "online_t35", "join", "ONSPARTAN join"),
)
N_EXAMPLES = 2
STRIDE = 25  # [points] part drift, task4_indexing.STRIDE


def retarget(tex):
    return (
        tex.replace(r"\taskoneout", r"\taskfourout")
        .replace("plots/out/task1/", "plots/out/task4/")
        .replace("accuracy per dataset", "%(what)s per dataset")
    )


CD_TEX = retarget(p1.CD_TEX)
PAIR_TEX = retarget(p1.PAIR_TEX)
HEAD = (
    r"\providecommand{\taskfourout}{}%% paper: \newcommand{\taskfourout}{plots/out/task4/} once, before the first \input"
    + "\n"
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

WCURVE_TEX = (
    HEAD
    + r"""%% tlb_w: mean TLB over datasets against word length, one panel per alphabet. needs \usepgfplotslibrary{groupplots}. Data: tlb_w_a<alpha>.csv
\begin{tikzpicture}
\begin{groupplot}[group style={group size=%(cols)d by %(rows)d, horizontal sep=1.4cm, vertical sep=1.8cm}, width=0.48\linewidth, height=4.5cm,
  xlabel={word length $w$}, ylabel={mean TLB}, ymin=0, ymax=1, grid=major, grid style={dashed, gray!30}, tick label style={font=\footnotesize},
  title style={font=\footnotesize}, cycle list name=exotic, legend style={font=\scriptsize, legend columns=-1, at={(%(lx)s,1.3)}, anchor=south}]
%(panels)s
\end{groupplot}
\end{tikzpicture}
"""
)

BAR_TEX = (
    HEAD
    + r"""%% %(name)s: mean fraction of the train set pruned per query (1 - read), exact 1-NN. Data: %(name)s.csv
\begin{tikzpicture}
\begin{axis}[xbar, width=0.8\linewidth, height=0.5\linewidth, xmin=0, xmax=1, xlabel={fraction pruned},
  symbolic y coords={%(labels)s}, ytick=data, y dir=reverse, nodes near coords, nodes near coords style={font=\footnotesize},
  every node near coord/.append style={/pgf/number format/fixed, /pgf/number format/precision=2}, tick label style={font=\footnotesize}]
  \addplot[fill=blue!40] table[col sep=comma, x=pruned, y=label] {\taskfourout %(name)s.csv};
\end{axis}
\end{tikzpicture}
"""
)

TIME_TEX = (
    HEAD
    + r"""%% %(name)s: %(series)s, TLB at every checkpoint (top) and cumulative cost (bottom)%(changes_note)s.
%% needs \usepgfplotslibrary{groupplots}. Data: %(name)s.csv
\begin{tikzpicture}
\begin{groupplot}[group style={group size=1 by 2, vertical sep=4pt, xticklabels at=edge bottom},
  width=0.95\linewidth, height=4cm, xmin=%(x0)d, xmax=%(x1)d, grid=major, grid style={dashed, gray!30},
  scaled x ticks=false, tick label style={font=\footnotesize, /pgf/number format/1000 sep={}}, legend style={font=\scriptsize}]
\nextgroupplot[ylabel={TLB}, ymin=0, legend columns=3, legend style={at={(0.5,1.03)}, anchor=south}]
%(changes)s
  \addplot[thick, gray, mark=*, mark size=1pt] table[col sep=comma, x=window, y=static] {\taskfourout %(name)s.csv}; \addlegendentry{SPARTAN-static}
  \addplot[thick, orange!80!black, mark=square*, mark size=1pt] table[col sep=comma, x=window, y=batch] {\taskfourout %(name)s.csv}; \addlegendentry{batch rebuilt}
  \addplot[thick, blue!70!black, mark=triangle*, mark size=1.5pt] table[col sep=comma, x=window, y=on_search] {\taskfourout %(name)s.csv}; \addlegendentry{ONSPARTAN}
  \addplot[thin, blue!50, dashed] table[col sep=comma, x=window, y=on_box] {\taskfourout %(name)s.csv}; \addlegendentry{ONSPARTAN box}
  \addplot[thin, blue!50, dotted] table[col sep=comma, x=window, y=on_join] {\taskfourout %(name)s.csv}; \addlegendentry{ONSPARTAN join}
\nextgroupplot[ylabel={cost [s]}, xlabel={window}, ymin=0]
%(changes)s
  \addplot[thick, orange!80!black, mark=square*, mark size=1pt] table[col sep=comma, x=window, y=cost_batch] {\taskfourout %(name)s.csv};
  \addplot[thick, blue!70!black, mark=triangle*, mark size=1.5pt] table[col sep=comma, x=window, y=cost_on] {\taskfourout %(name)s.csv};
\end{groupplot}
\end{tikzpicture}
"""
)


def read(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [
                r
                for r in csv.DictReader(f)
                if r["task"] == "task4" and not r["error"] and r["value"] != ""
            ]
    return rows


def column(v, keys, spec):
    return np.array([v.get((k, spec[1], spec[2]), np.nan) for k in keys])


def tex_table(out, name, what, head, recs):
    body = "\n".join(" & ".join(str(c) for c in r.values()) + r" \\" for r in recs)
    return [
        p1._write(out, name + ".csv", recs),
        p1._tex(
            out,
            name + ".tex",
            TABLE_TEX
            % dict(
                name=name,
                what=what,
                cols="l" + "r" * (len(head) - 1),
                head=" & ".join(head),
                body=body,
            ),
        ),
    ]


def ucr(rows, out, counts):
    """Parts A and B: CD and pairwise of TLB, TLB against w per alphabet, pruning, and the correctness table."""
    files = []
    ucr_rows = [
        r
        for r in rows
        if not re.search(r"_t\d+$", r["metric"])
        and not r["config"].endswith("_s%d" % STRIDE)
    ]
    by = defaultdict(dict)  # (config, metric) -> {(dataset, method, form): value}
    for r in ucr_rows:
        by[r["config"], r["metric"]][r["dataset"], r["method"], r["form"]] = float(
            r["value"]
        )
    datasets = sorted({r["dataset"] for r in ucr_rows})
    tlb, read = by[MAIN, "tlb"], by[MAIN, "read_frac"]
    if tlb:
        made = p1.cd_layout(
            METHODS,
            np.column_stack([column(tlb, datasets, s) for s in METHODS]),
            "cd_tlb",
            out,
            CD_TEX.replace("%(what)s", "TLB"),
        )
        files += made
        counts["cd"] += bool(made)
        for x_spec, y_spec in PAIRS:
            made, _ = p1.pairwise(
                column(tlb, datasets, x_spec),
                column(tlb, datasets, y_spec),
                x_spec,
                (y_spec[0] + "_tlb",) + y_spec[1:],
                out,
                PAIR_TEX.replace("%(what)s", "TLB"),
            )
            files += made
            counts["pair"] += bool(made)
    if read:
        pruned = {k: 1.0 - v for k, v in read.items()}
        specs = METHODS + (BOX, JOIN)
        recs = [
            dict(label=s[3], pruned="%.4f" % np.nanmean(column(pruned, datasets, s)))
            for s in specs
            if not np.all(np.isnan(column(pruned, datasets, s)))
        ]
        files += [
            p1._write(out, "pruned.csv", recs),
            p1._tex(
                out,
                "pruned.tex",
                BAR_TEX
                % dict(name="pruned", labels=",".join(r["label"] for r in recs)),
            ),
        ]
        counts["bar"] += 1
    # TLB against w, one panel per alphabet, every configuration that ran
    tags = sorted({c for c, m in by if m == "tlb"})
    panels = []
    for alpha in sorted({int(re.match(r"w\d+_a(\d+)_", t).group(1)) for t in tags}):
        recs, plots = [], []
        ws = sorted(
            {
                int(re.match(r"w(\d+)_", t).group(1))
                for t in tags
                if "_a%d_" % alpha in t
            }
        )
        for w in ws:
            v = by["w%d_a%d_l0.5" % (w, alpha), "tlb"]
            rec = dict(w=w)
            for s in METHODS:
                col = column(v, datasets, s)
                rec[s[0]] = (
                    "%.4f" % np.nanmean(col) if not np.all(np.isnan(col)) else "nan"
                )
            recs.append(rec)
        if len(ws) < 2:
            continue
        name = "tlb_w_a%d" % alpha
        plots.append(r"\nextgroupplot[title={$\alpha=%d$}]" % alpha)
        for s in METHODS:  # the legend once, in the first panel
            plots.append(
                r"  \addplot+[thick, unbounded coords=jump] table[col sep=comma, x=w, y=%s] {\taskfourout %s.csv};%s"
                % (s[0], name, r" \addlegendentry{%s}" % s[3] if not panels else "")
            )
        files.append(p1._write(out, name + ".csv", recs))
        panels.append("\n".join(plots))
    if panels:
        cols = min(2, len(panels))
        files.append(
            p1._tex(
                out,
                "tlb_w.tex",
                WCURVE_TEX
                % dict(
                    cols=cols,
                    rows=(len(panels) + 1) // 2,
                    lx="1.1" if cols == 2 else "0.5",
                    panels="\n".join(panels),
                ),
            )
        )
        counts["curve"] += 1
    # correctness: over every configuration and dataset, both must be 0
    total = defaultdict(lambda: [0, 0, 0])
    for r in ucr_rows:
        if r["metric"] in ("wrong_answers", "violations"):
            label = next(
                (
                    s[3]
                    for s in METHODS + (BOX, JOIN)
                    if (s[1], s[2]) == (r["method"], r["form"])
                ),
                None,
            )
            if label:
                total[label][0 if r["metric"] == "wrong_answers" else 1] += int(
                    float(r["value"])
                )
                total[label][2] += r["metric"] == "wrong_answers"
    if total:
        recs = [
            dict(method=k, runs=v[2], wrong_answers=v[0], violations=v[1])
            for k, v in total.items()
        ]
        files += tex_table(
            out,
            "correctness",
            "exact 1-NN: wrong answers and bound violations over every dataset and configuration",
            ["method", "runs", "wrong answers", "violations"],
            recs,
        )
        counts["table"] += 1
    return files, len(datasets), len(tags)


def drift_series(rows):
    """{series: {(key, checkpoint): value}} with window, TLB per method and cost per method."""
    out = defaultdict(dict)
    for r in rows:
        m = re.match(r"(window|tlb|cost)_t(\d+)$", r["metric"])
        if not m:
            continue
        what, c = m.group(1), int(m.group(2))
        s = out[r["dataset"]]
        if what == "window":
            s["window", c] = float(r["value"])
        elif what == "cost":
            s["cost_" + ("batch" if r["method"] == "batch_rebuilt" else "on"), c] = (
                float(r["seconds"])
            )
        else:
            key = next(
                (d[0] for d in DRIFT if (d[1], d[2]) == (r["method"], r["form"])), None
            )
            if key:
                s[key, c] = float(r["value"])
    return out


def time_figure(out, name, series, s):
    cps = sorted({c for k, c in s if k == "window"})
    recs = [
        dict(
            window=int(s["window", c]),
            **{
                k: "%.5f" % s.get((k, c), np.nan)
                for k in [d[0] for d in DRIFT] + ["cost_batch", "cost_on"]
            },
        )
        for c in cps
    ]
    changes = []
    if series.startswith("synthetic/"):
        changes = [
            cp // STRIDE
            for cp in synthetic.frequencies(series.split("/", 1)[1], synthetic.N)[1]
        ]
    lines = "\n".join(
        r"  \draw[red!60, dashed] ({axis cs:%d,0}|-{rel axis cs:0,0}) -- ({axis cs:%d,0}|-{rel axis cs:0,1});"
        % (c, c)
        for c in changes
    )
    note = ", known changes dashed" if changes else ""
    return [
        p1._write(out, name + ".csv", recs),
        p1._tex(
            out,
            name + ".tex",
            TIME_TEX
            % dict(
                name=name,
                series=series.replace("_", r"\_"),
                x0=recs[0]["window"],
                x1=recs[-1]["window"],
                changes=lines,
                changes_note=note,
            ),
        ),
    ]


def drift(rows, out, counts):
    """Part C: one figure per synthetic stream, the real streams summed up, and the two with the largest static drop."""
    files = []
    data = drift_series(rows)
    synth = sorted(k for k in data if k.startswith("synthetic/"))
    real = sorted(k for k in data if not k.startswith("synthetic/"))
    for k in synth:
        files += time_figure(out, "time_" + k.split("/", 1)[1], k, data[k])
        counts["time"] += 1
    if real:
        means = {
            k: {
                d[0]: np.nanmean([v for (key, _), v in data[k].items() if key == d[0]])
                for d in DRIFT
            }
            for k in real
        }
        recs = []
        for d in DRIFT:
            col = np.array([means[k][d[0]] for k in real])
            rec = dict(method=d[3], mean_tlb="%.4f" % np.nanmean(col))
            for ref in ("static", "batch"):
                if d[0] in ("static", "batch"):
                    rec["vs_" + ref] = "-"
                    continue
                other = np.array([means[k][ref] for k in real])
                rec["vs_" + ref] = "%d/%d/%d" % (
                    (col > other).sum(),
                    (col == other).sum(),
                    (col < other).sum(),
                )
            recs.append(rec)
        files += tex_table(
            out,
            "drift_real",
            "mean TLB over the checkpoints, then over %d real streams; W/T/L per stream"
            % len(real),
            ["method", "mean TLB", "W/T/L vs static", "W/T/L vs batch rebuilt"],
            recs,
        )
        counts["table"] += 1
        drop = []
        for k in real:
            cps = sorted(c for key, c in data[k] if key == "static")
            if len(cps) > 1:
                drop.append((data[k]["static", cps[0]] - data[k]["static", cps[-1]], k))
        for i, (_, k) in enumerate(sorted(drop, reverse=True)[:N_EXAMPLES]):
            files += time_figure(out, "time_real_%d" % (i + 1), k, data[k])
            counts["time"] += 1
    return files, len(synth), len(real)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="results.csv of task 4 runs (part ucr and/or drift), or their shards",
    )
    args = ap.parse_args()
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "out", "task4"
    )  # plots/out/task4/
    os.makedirs(out, exist_ok=True)
    rows = read(args.results)
    counts = defaultdict(int)
    print("plots  task4  %d files" % len(args.results))
    files, n_ds, n_cfg = ucr(rows, out, counts)
    if n_ds:
        print("  ucr    %4d datasets, %d configs" % (n_ds, n_cfg))
    made, n_syn, n_real = drift(rows, out, counts)
    files += made
    if n_syn or n_real:
        print("  drift  %4d real streams, %d synthetic" % (n_real, n_syn))
    print(
        "wrote  %s/  %d files  (%d CD, %d pairwise, %d curves, %d bars, %d over time, %d tables, %d tex)"
        % (
            out,
            len(files),
            counts["cd"],
            counts["pair"],
            counts["curve"],
            counts["bar"],
            counts["time"],
            counts["table"],
            sum(f.endswith(".tex") for f in files),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
