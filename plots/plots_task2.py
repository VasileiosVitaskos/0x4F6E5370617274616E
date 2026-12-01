#!/usr/bin/env python3
"""Task 2 figures as paper-ready data: CSV laid out in Python plus PGFPlots .tex that only draws (layout code shared with task 1)."""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plots_task1 as p1  # noqa: E402

TASK = "task2"
MAIN = dict(
    w=12, alpha=4, lam=0.2, theta=35
)  # the authors' clustering pair (5.4) at w 12
ALGOS = (("pam", "k-medoids"), ("hc", "complete linkage"))
SCORES = (("ri", "RI"), ("ari", "ARI"), ("nmi", "NMI"))
RANKED = "ari"  # CDs and pairwise rank by ARI: chance level is 0, so datasets with many clusters do not inflate it

T = "online_t%d" % MAIN["theta"]
ONSPARTAN = ("onspartan", T, "search", "ONSPARTAN")
CD_L1 = tuple(
    s for s in p1.CD_L1 if s[0] != "saxvfd"
)  # SAX-VFD needs a train/test pair: not in task 2
CD_MINDIST = p1.CD_MINDIST
PAIRS = p1.PAIRS
# batch methods see every series: bars; ONSPARTAN and the rest: points, to see whether they reach the bars
BARS = (
    ("spartan", "spartan_batch", "mindist", "SPARTAN"),
    ("sfa", "sfa", "mindist", "SFA"),
    ("psax", "psax", "mindist", "pSAX"),
    ("csax", "csax", "mindist", "cSAX"),
    ("kmeans", "-", "-", "k-means (raw)"),
)
POINTS = (
    ONSPARTAN,
    ("spartan_static", "spartan_static", "mindist", "SPARTAN-static"),
    ("sax", "sax", "mindist", "SAX"),
    ("esax", "esax", "l1", "ESAX"),
    ("onedsax", "1d-sax", "l1", "1d-SAX"),
    ("tfsax", "tfsax", "l1", "TFSAX"),
    ("saxdr", "sax-dr", "l1", "SAX-DR"),
)
MARKS = ("*", "square*", "triangle*", "diamond*", "pentagon*", "o", "x")


def retarget(tex):
    """Task 1's template with task 2's folder macro."""
    return tex.replace(r"\taskoneout", r"\tasktwoout").replace(
        "plots/out/task1/", "plots/out/task2/"
    )


CD_TEX = retarget(p1.CD_TEX)

PAIR_TEX = r"""\providecommand{\tasktwoout}{}%% paper: \newcommand{\tasktwoout}{plots/out/task2/} once, before the first \input
%% %(name)s: ARI per dataset, %(n)d datasets; above the diagonal %(yl)s is better. Data: %(name)s.csv
\begin{tikzpicture}
\begin{axis}[width=0.46\linewidth, axis equal image, xmin=LO, xmax=1, ymin=LO, ymax=1,
  xlabel={%(xl)s}, ylabel={%(yl)s}, tick label style={font=\footnotesize},
  grid=major, grid style={dashed, gray!30}]
  \fill[green!50!black, opacity=0.08] (axis cs:LO,LO) -- (axis cs:LO,1) -- (axis cs:1,1) -- cycle;
  \draw[red!70!black, thick] (axis cs:LO,LO) -- (axis cs:1,1);
  \addplot[only marks, mark=*, mark size=1.1pt, blue!60!black, fill opacity=0.7] table[col sep=comma, x=x, y=y] {\tasktwoout %(name)s.csv};
  \node[anchor=south east, font=\footnotesize, fill=white, draw=gray!50, align=left] at (rel axis cs:0.98,0.02)
    {Win %(win)d \quad Tie %(tie)d \quad Loss %(loss)d\\ Wilcoxon %(p)s};
\end{axis}
\end{tikzpicture}
"""

BARS_TEX = r"""\providecommand{\tasktwoout}{}%% paper: \newcommand{\tasktwoout}{plots/out/task2/} once, before the first \input
%% %(name)s: mean over %(n)d datasets complete for every method, %(algo)s; bars see all series, marks do not. Data: %(name)s.csv
\begin{tikzpicture}
\begin{axis}[width=0.9\linewidth, height=0.5\linewidth, ybar, bar width=9pt, ymin=0, ymax=1,
  symbolic x coords={RI,ARI,NMI}, xtick=data, enlarge x limits=0.25, ylabel={mean score (%(algo)s)},
  grid=major, grid style={dashed, gray!30}, legend cell align=left,
  legend style={font=\footnotesize, at={(0.5,1.03)}, anchor=south, legend columns=4}]
%(bars)s
%(legend)s
\end{axis}
\begin{axis}[width=0.9\linewidth, height=0.5\linewidth, ymin=0, ymax=1,
  symbolic x coords={RI,ARI,NMI}, enlarge x limits=0.25, axis lines=none]
%(points)s
\end{axis}
\end{tikzpicture}
"""


def bars(values, datasets, algo, label, out):
    """Writes bars_<algo>.csv (score, one column per method) and .tex over datasets complete for every method."""
    specs = BARS + POINTS
    w, a, lam = MAIN["w"], MAIN["alpha"], MAIN["lam"]
    cols = {
        s[0]: [
            p1.values(values[sc + "_" + algo], datasets, s, w, a, lam)
            for sc, _ in SCORES
        ]
        for s in specs
    }
    stack = np.column_stack([v for s in specs for v in cols[s[0]]])
    keep = ~np.isnan(stack).any(axis=1)
    if keep.sum() < 1:
        return []
    rows = []
    for i, (_, text) in enumerate(SCORES):
        row = dict(score=text)
        row.update({s[0]: "%.6f" % cols[s[0]][i][keep].mean() for s in specs})
        rows.append(row)
    name = "bars_" + algo
    plot = r"  \addplot%s table[col sep=comma, x=score, y=%s] {\tasktwoout %s.csv};"
    bar_lines = "\n".join(
        (plot % ("", s[0], name)) + r" \addlegendentry{%s}" % s[3] for s in BARS
    )
    # the marks live in the second axis (no ybar shift); their legend entries are borrowed into the first
    shift = lambda i: (
        (i - (len(POINTS) - 1) / 2.0) * 5
    )  # [pt] spread so equal values stay visible
    style = lambda i: (
        "only marks, mark=%s, mark size=2.2pt, black, xshift=%.1fpt"
        % (MARKS[i], shift(i))
    )
    legend = "\n".join(
        r"  \addlegendimage{only marks, mark=%s, black} \addlegendentry{%s}"
        % (MARKS[i], s[3])
        for i, s in enumerate(POINTS)
    )
    points = "\n".join(
        plot % ("[%s]" % style(i), s[0], name) for i, s in enumerate(POINTS)
    )
    return [
        p1._write(out, name + ".csv", rows),
        p1._tex(
            out,
            name + ".tex",
            BARS_TEX
            % dict(
                name=name,
                n=int(keep.sum()),
                algo=label,
                bars=bar_lines,
                legend=legend,
                points=points,
            ),
        ),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="results.csv of task 2, or every results_i_of_N.csv",
    )
    args = ap.parse_args()
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "out", TASK
    )  # plots/out/task2/
    os.makedirs(out, exist_ok=True)
    values, datasets, configs = {}, set(), set()
    for algo, _ in ALGOS:
        for sc, _ in SCORES:
            v, d, c = p1.load(args.results, TASK, sc + "_" + algo)
            values[sc + "_" + algo] = v
            datasets |= set(d)
            configs |= c
    for (
        sc,
        _,
    ) in (
        SCORES
    ):  # k-means on raw data: one value per dataset, shown beside both algorithms
        v, d, c = p1.load(args.results, TASK, sc + "_kmeans")
        for algo, _ in ALGOS:
            values[sc + "_" + algo].update(v)
    datasets = sorted(datasets)
    src = args.results[0] if len(args.results) == 1 else "%d files" % len(args.results)
    print(
        "plots  %s  %s  (%d datasets, %d configs)"
        % (TASK, src, len(datasets), len(configs))
    )
    w, a, lam = MAIN["w"], MAIN["alpha"], MAIN["lam"]
    files, skipped, counts = [], [], dict(cd=0, pair=0, bars=0)
    for algo, label in ALGOS:
        ranked = values[RANKED + "_" + algo]
        for group, specs in (("l1", CD_L1), ("mindist", CD_MINDIST)):
            name = "cd_%s_%s" % (group, algo)
            table = np.column_stack(
                [p1.values(ranked, datasets, s, w, a, lam) for s in specs]
            )
            made = p1.cd_layout(specs, table, name, out, CD_TEX)
            files += made
            counts["cd"] += bool(made)
            if not made:
                skipped.append(name)
        summary = []
        for x_spec, y_spec in PAIRS:
            xs, ys = (
                p1.values(ranked, datasets, x_spec, w, a, lam),
                p1.values(ranked, datasets, y_spec, w, a, lam),
            )
            both = np.concatenate([xs, ys])
            lo = (
                min(0.0, np.floor(np.nanmin(both) * 10) / 10)
                if np.isfinite(both).any()
                else 0.0
            )
            y_named = (y_spec[0] + "_" + algo,) + y_spec[
                1:
            ]  # key names the files only: pair_<x>_vs_<y>_<algo>
            made, row = p1.pairwise(
                xs, ys, x_spec, y_named, out, PAIR_TEX.replace("LO", "%g" % lo)
            )
            files += made
            counts["pair"] += bool(made)
            if row:
                summary.append(row)
            else:
                skipped.append("pair_%s_vs_%s_%s" % (x_spec[0], y_spec[0], algo))
        if summary:
            files.append(p1._write(out, "pairs_summary_%s.csv" % algo, summary))
        made = bars(values, datasets, algo, label, out)
        files += made
        counts["bars"] += bool(made)
        if not made:
            skipped.append("bars_" + algo)
    n_tex = sum(f.endswith(".tex") for f in files)
    print(
        "wrote  %s/  %d files  (%d CD, %d pairwise, %d bars, %d tex)"
        % (out, len(files), counts["cd"], counts["pair"], counts["bars"], n_tex)
    )
    if skipped:
        print(
            "skipped  %s: no dataset has every method of the figure"
            % ", ".join(skipped)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
