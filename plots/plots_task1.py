#!/usr/bin/env python3
"""Task 1 figures as paper-ready data: CSV laid out in Python (no overlaps by construction) plus PGFPlots .tex that only draws."""

import argparse
import csv
import os
import sys

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

TASK = "task1"
ALPHA_TEST = 0.05
MAIN = dict(
    w=12, alpha=4, lam=0.5, theta=35
)  # the main comparison: authors' classification pair at w 12
CURVE_PAIRS = (
    (4, 0.125),
    (8, 0.17),
    (16, 0.25),
    (32, 0.4),
    (64, 0.4),
)  # acc vs bits: the a-priori pairs at w 12
LAMBDA_METHODS = (
    "online",
    "offline",
    "spartan_batch",
    "spartan_static",
)  # results depend on lambda; the rest only on (w, alpha)

T = "online_t%d" % MAIN["theta"]
# (key, method, form, label): key names files/columns, label is what the paper prints
# ONSPARTAN = online; OFFSPARTAN = same DAA and dictionary, PCA once on all of train, basis never renewed
CD_L1 = (
    ("onspartan", T, "l1", "ONSPARTAN"),
    ("offspartan", "offline", "l1", "OFFSPARTAN"),
    ("spartan", "spartan_batch", "l1", "SPARTAN"),
    ("sax", "sax", "l1", "SAX"),
    ("sfa", "sfa", "l1", "SFA"),
    ("esax", "esax", "l1", "ESAX"),
    ("onedsax", "1d-sax", "l1", "1d-SAX"),
    ("saxdr", "sax-dr", "l1", "SAX-DR"),
    ("tfsax", "tfsax", "l1", "TFSAX"),
    ("saxvfd", "sax-vfd", "l1", "SAX-VFD"),
    ("psax", "psax", "l1", "pSAX"),
    ("csax", "csax", "l1", "cSAX"),
)
CD_MINDIST = (
    ("onspartan_search", T, "search", "ONSPARTAN-search"),
    ("onspartan_box", T, "box", "ONSPARTAN-box"),
    ("onspartan_join", T, "join", "ONSPARTAN-join"),
    ("offspartan", "offline", "search", "OFFSPARTAN"),
    ("spartan", "spartan_batch", "mindist", "SPARTAN"),
    ("spartan_static", "spartan_static", "mindist", "SPARTAN-static"),
    ("sax", "sax", "mindist", "SAX"),
    ("sfa", "sfa", "mindist", "SFA"),
    ("psax", "psax", "mindist", "pSAX"),
    ("csax", "csax", "mindist", "cSAX"),
)
ONSPARTAN = ("onspartan", T, "search", "ONSPARTAN")
PAIRS = (  # (x, y): y on the vertical axis, "win" means y better
    (("spartan", "spartan_batch", "mindist", "SPARTAN"), ONSPARTAN),
    (("sax", "sax", "mindist", "SAX"), ONSPARTAN),
    (("sfa", "sfa", "mindist", "SFA"), ONSPARTAN),
    (("offspartan", "offline", "search", "OFFSPARTAN"), ONSPARTAN),
    (("static", "spartan_static", "mindist", "SPARTAN-static"), ONSPARTAN),
)
CURVE = (
    ONSPARTAN,
    ("spartan", "spartan_batch", "mindist", "SPARTAN"),
    ("sax", "sax", "mindist", "SAX"),
    ("sfa", "sfa", "mindist", "SFA"),
    ("psax", "psax", "mindist", "pSAX"),
)


# --- reading results.csv ---


def parse_tag(tag):
    """'w12_a4_l0.5' -> (12, 4, 0.5)."""
    w, a, lam = tag.split("_")
    return int(w[1:]), int(a[1:]), float(lam[1:])


def lambda_free(method):
    return not any(method == m or method.startswith(m + "_t") for m in LAMBDA_METHODS)


def load(paths, task=TASK, metric="acc"):
    """{(dataset, w, alpha, lam|None, method, form): value of metric} over all files (cluster shards); lam None where it has no effect."""
    acc, datasets, configs = {}, set(), set()
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if (
                    r["task"] != task
                    or r["metric"] != metric
                    or r["error"]
                    or r["value"] == ""
                ):
                    continue
                w, a, lam = parse_tag(r["config"])
                datasets.add(r["dataset"])
                configs.add(r["config"])
                key_lam = None if lambda_free(r["method"]) else lam
                key_a = (
                    0 if r["method"] == "csax" else a
                )  # cSAX picks its own alphabet: one value per w
                acc[(r["dataset"], w, key_a, key_lam, r["method"], r["form"])] = float(
                    r["value"]
                )
    return acc, sorted(datasets), configs


def values(acc, datasets, spec, w, alpha, lam):
    """Accuracy of one (method, form) at a configuration, per dataset; nan where missing."""
    _, method, form, _ = spec
    a = 0 if method == "csax" else alpha
    l = None if lambda_free(method) else lam
    return np.array([acc.get((d, w, a, l, method, form), np.nan) for d in datasets])


def complete(table):
    """Rows (datasets) where every column has a value, as the authors' scripts keep them."""
    return table[~np.isnan(table).any(axis=1)]


# --- critical difference diagram ---


def nemenyi_cd(k, n):
    """Demšar's critical difference: q_alpha(k) * sqrt(k (k+1) / (6 n)), q from the studentized range / sqrt(2)."""
    q = studentized_range.ppf(1 - ALPHA_TEST, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6.0 * n))


def cliques(ranks, cd):
    """Maximal runs of rank-sorted methods whose spread is below cd (no significant difference), as (lo, hi) ranks."""
    r = np.sort(ranks)
    runs = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(
            a <= i and j <= b for a, b in runs
        ):  # drop runs inside an earlier one
            runs.append((i, j))
    return [(r[i], r[j]) for i, j in runs]


def cd_layout(specs, table, name, out, tex=None):
    """Writes <name>.csv (labels), <name>_leaders.csv, <name>_cliques.csv and <name>.tex. Returns files written."""
    data = complete(table)
    n, k = data.shape
    if n < 2:
        return []
    ranks = rankdata(-data, axis=1).mean(
        axis=0
    )  # rank 1 = best accuracy; ties share the average rank
    cd = nemenyi_cd(k, n)
    p = friedmanchisquare(*data.T).pvalue
    bars = cliques(ranks, cd)
    # clique bars stacked in rows under the axis, a new row only where bars would overlap
    rows_end, bar_rows = [], []
    for lo, hi in bars:
        row = next((i for i, end in enumerate(rows_end) if lo > end + 0.1), None)
        if row is None:
            row = len(rows_end)
            rows_end.append(hi)
        else:
            rows_end[row] = hi
        bar_rows.append(row)
    bar_gap = 0.28  # between clique rows  [y units; 1 unit = 0.5 cm]
    first = (
        0.3 + bar_gap * max(1, len(rows_end)) + 0.3
    )  # first label row, below the last clique row
    step = 0.8  # between label rows: one line of \small text plus air
    order = np.argsort(ranks)
    right = order[: (k + 1) // 2]  # better half to the right (axis reversed, as theirs)
    left = order[(k + 1) // 2 :][
        ::-1
    ]  # worse half to the left, worst on top, so leaders never cross
    edge_r, edge_l = 0.6, k + 0.4  # where the leaders end  [rank units]
    labels, leaders = [], []
    for side, idx, edge in (("right", right, edge_r), ("left", left, edge_l)):
        for row, i in enumerate(idx):
            y = first + step * row
            # xr / xl: the label's x on its own side, nan on the other, so each addplot draws one side only
            labels.append(
                dict(
                    key=specs[i][0],
                    text="%s (%.2f)" % (specs[i][3], ranks[i]),
                    rank="%.4f" % ranks[i],
                    xr=edge if side == "right" else "nan",
                    xl=edge if side == "left" else "nan",
                    y="%.3f" % y,
                )
            )
            leaders += [
                dict(x=ranks[i], y=0, dx=0, dy=y),
                dict(x=ranks[i], y=y, dx=edge - ranks[i], dy=0),
            ]
    clq = [
        dict(x=lo - 0.03, y=0.3 + bar_gap * r, dx=hi - lo + 0.06, dy=0)
        for (lo, hi), r in zip(bars, bar_rows)
    ]
    files = [
        _write(out, name + ".csv", labels),
        _write(out, name + "_leaders.csv", leaders),
        _write(out, name + "_cliques.csv", clq),
    ]
    ymax = first + step * (max(len(left), len(right)) - 1) + 0.3
    # the labels of each side stacked in a vbox, so TeX measures the widest and the axis takes what is left
    side = {
        s: "".join(r"\hbox{%s}" % l["text"] for l in labels if l["x" + s[0]] != "nan")
        for s in ("left", "right")
    }
    files.append(
        _tex(
            out,
            name + ".tex",
            (tex or CD_TEX)
            % dict(
                name=name,
                k=k,
                n=n,
                cd=cd,
                p=p,
                ymax=ymax,
                xmin=0.5,
                xmax=k + 0.5,
                cdx0=1,
                cdx1=1 + cd,
                **side,
            ),
        )
    )
    return files


CD_TEX = r"""\providecommand{\taskoneout}{}%% paper: \newcommand{\taskoneout}{plots/out/task1/} once, before the first \input
%% %(name)s: critical difference diagram, Friedman p = %(p).2g, Nemenyi CD = %(cd).3f at alpha 0.05, %(n)d datasets
%% \input{} it inside a figure; needs \usepackage{pgfplots} and \pgfplotsset{compat=1.18}. Data: %(name)s*.csv
\begingroup\setbox0\vbox{\small %(left)s}\setbox2\vbox{\small %(right)s}%%
\pgfmathsetlengthmacro\cdaxis{\linewidth-\wd0-\wd2-2em}%% axis = line width minus the widest label on each side
\begin{tikzpicture}
\begin{axis}[width=\cdaxis, scale only axis, y=0.5cm, hide axis, clip=false,
  x dir=reverse, y dir=reverse, xmin=%(xmin)g, xmax=%(xmax)g, ymin=-0.9, ymax=%(ymax).3f]
  \draw[thick] (axis cs:1,0) -- (axis cs:%(k)d,0);
  \pgfplotsinvokeforeach{1,...,%(k)d}{\draw (axis cs:#1,0) -- (axis cs:#1,-0.12) node[above, font=\footnotesize] {#1};}
  \draw[thick] (axis cs:%(cdx0)g,-0.65) -- node[above, font=\footnotesize] {CD} (axis cs:%(cdx1).4f,-0.65);
  \draw (axis cs:%(cdx0)g,-0.72) -- (axis cs:%(cdx0)g,-0.58) (axis cs:%(cdx1).4f,-0.72) -- (axis cs:%(cdx1).4f,-0.58);
  \addplot[quiver={u=\thisrow{dx}, v=\thisrow{dy}}, -, thin, gray] table[col sep=comma, x=x, y=y] {\taskoneout %(name)s_leaders.csv};
  \addplot[quiver={u=\thisrow{dx}, v=\thisrow{dy}}, -, line width=2pt] table[col sep=comma, x=x, y=y] {\taskoneout %(name)s_cliques.csv};
  \addplot[only marks, mark=none, nodes near coords, point meta=explicit symbolic, unbounded coords=discard,
    every node near coord/.style={anchor=west, font=\small}] table[col sep=comma, x=xr, y=y, meta=text] {\taskoneout %(name)s.csv};
  \addplot[only marks, mark=none, nodes near coords, point meta=explicit symbolic, unbounded coords=discard,
    every node near coord/.style={anchor=east, font=\small}] table[col sep=comma, x=xl, y=y, meta=text] {\taskoneout %(name)s.csv};
\end{axis}
\end{tikzpicture}\endgroup
"""


# --- pairwise scatter ---


def pairwise(xs, ys, x_spec, y_spec, out, tex=None):
    """Writes pair_<x>_vs_<y>.csv and .tex; returns (files, summary row)."""
    keep = ~(np.isnan(xs) | np.isnan(ys))
    x, y = xs[keep], ys[keep]
    name = "pair_%s_vs_%s" % (x_spec[0], y_spec[0])
    if len(x) < 1:
        return [], None
    win, tie, loss = int(np.sum(y > x)), int(np.sum(y == x)), int(np.sum(y < x))
    p = (
        wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
    )  # ties are dropped (zero_method 'wilcox')
    files = [
        _write(
            out, name + ".csv", [dict(x="%.6f" % a, y="%.6f" % b) for a, b in zip(x, y)]
        )
    ]
    files.append(
        _tex(
            out,
            name + ".tex",
            (tex or PAIR_TEX)
            % dict(
                name=name,
                xl=x_spec[3],
                yl=y_spec[3],
                win=win,
                tie=tie,
                loss=loss,
                p=_p(p),
                n=len(x),
            ),
        )
    )
    return files, dict(
        x=x_spec[3],
        y=y_spec[3],
        win=win,
        tie=tie,
        loss=loss,
        wilcoxon_p="%.3g" % p,
        n=len(x),
    )


def _p(p):
    return "$p<0.001$" if p < 0.001 else "$p=%.3f$" % p


PAIR_TEX = r"""\providecommand{\taskoneout}{}%% paper: \newcommand{\taskoneout}{plots/out/task1/} once, before the first \input
%% %(name)s: accuracy per dataset, %(n)d datasets; above the diagonal %(yl)s is better. Data: %(name)s.csv
\begin{tikzpicture}
\begin{axis}[width=0.46\linewidth, axis equal image, xmin=0, xmax=1, ymin=0, ymax=1,
  xtick={0,0.2,...,1}, ytick={0,0.2,...,1}, xlabel={%(xl)s}, ylabel={%(yl)s}, tick label style={font=\footnotesize},
  grid=major, grid style={dashed, gray!30}]
  \fill[green!50!black, opacity=0.08] (axis cs:0,0) -- (axis cs:0,1) -- (axis cs:1,1) -- cycle;
  \draw[red!70!black, thick] (axis cs:0,0) -- (axis cs:1,1);
  \addplot[only marks, mark=*, mark size=1.1pt, blue!60!black, fill opacity=0.7] table[col sep=comma, x=x, y=y] {\taskoneout %(name)s.csv};
  \node[anchor=south east, font=\footnotesize, fill=white, draw=gray!50, align=left] at (rel axis cs:0.98,0.02)
    {Win %(win)d \quad Tie %(tie)d \quad Loss %(loss)d\\ Wilcoxon %(p)s};
\end{axis}
\end{tikzpicture}
"""


# --- accuracy against bits ---


def curve(acc, datasets, out):
    """Writes acc_vs_bits.csv (bits, one column per method) and .tex, over the datasets complete at every point."""
    w = MAIN["w"]
    cols = {
        s[0]: [values(acc, datasets, s, w, a, lam) for a, lam in CURVE_PAIRS]
        for s in CURVE
    }
    stack = np.column_stack([v for s in CURVE for v in cols[s[0]]])
    keep = ~np.isnan(stack).any(axis=1)
    if keep.sum() < 1:
        return []
    rows = []
    for i, (a, lam) in enumerate(CURVE_PAIRS):
        row = dict(bits=w * int(np.log2(a)))
        row.update({s[0]: "%.6f" % cols[s[0]][i][keep].mean() for s in CURVE})
        rows.append(row)
    plots = "\n".join(
        r"  \addplot table[col sep=comma, x=bits, y=%s] {\taskoneout acc_vs_bits.csv}; \addlegendentry{%s}"
        % (s[0], s[3])
        for s in CURVE
    )
    ticks = ",".join(str(r["bits"]) for r in rows)
    return [
        _write(out, "acc_vs_bits.csv", rows),
        _tex(
            out,
            "acc_vs_bits.tex",
            CURVE_TEX % dict(n=int(keep.sum()), w=w, plots=plots, ticks=ticks),
        ),
    ]


CURVE_TEX = r"""\providecommand{\taskoneout}{}%% paper: \newcommand{\taskoneout}{plots/out/task1/} once, before the first \input
%% acc_vs_bits: mean accuracy over %(n)d datasets complete at every point, w = %(w)d. Data: acc_vs_bits.csv
\begin{tikzpicture}
\begin{axis}[width=0.9\linewidth, height=0.5\linewidth, xlabel={bits per word}, ylabel={mean accuracy},
  xtick={%(ticks)s}, grid=major, grid style={dashed, gray!30}, legend cell align=left,
  legend style={font=\footnotesize, at={(0.5,1.03)}, anchor=south, legend columns=-1, /tikz/every even column/.append style={column sep=6pt}}, cycle list name=exotic, every axis plot/.append style={thick, mark size=2pt}]
%(plots)s
\end{axis}
\end{tikzpicture}
"""


# --- output ---


def _write(out, name, rows):
    path = os.path.join(out, name)
    with open(path, "w", newline="") as f:
        cols = list(rows[0]) if rows else ["x", "y", "dx", "dy"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def _tex(out, name, text):
    path = os.path.join(out, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="results.csv of task 1, or every results_i_of_N.csv",
    )
    args = ap.parse_args()
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "out", TASK
    )  # plots/out/task1/
    os.makedirs(out, exist_ok=True)
    acc, datasets, configs = load(args.results)
    src = args.results[0] if len(args.results) == 1 else "%d files" % len(args.results)
    print(
        "plots  %s  %s  (%d datasets, %d configs)"
        % (TASK, src, len(datasets), len(configs))
    )
    w, a, lam = MAIN["w"], MAIN["alpha"], MAIN["lam"]
    files, skipped, counts = [], [], dict(cd=0, pair=0, curve=0)
    for name, specs in (("cd_l1", CD_L1), ("cd_mindist", CD_MINDIST)):
        table = np.column_stack([values(acc, datasets, s, w, a, lam) for s in specs])
        made = cd_layout(specs, table, name, out)
        files += made
        counts["cd"] += bool(made)
        if not made:
            skipped.append(name)
    summary = []
    for x_spec, y_spec in PAIRS:
        made, row = pairwise(
            values(acc, datasets, x_spec, w, a, lam),
            values(acc, datasets, y_spec, w, a, lam),
            x_spec,
            y_spec,
            out,
        )
        files += made
        counts["pair"] += bool(made)
        if row:
            summary.append(row)
        else:
            skipped.append("pair_%s_vs_%s" % (x_spec[0], y_spec[0]))
    if summary:
        files.append(_write(out, "pairs_summary.csv", summary))
    made = curve(acc, datasets, out)
    files += made
    counts["curve"] += bool(made)
    if not made:
        skipped.append("acc_vs_bits")
    n_tex = sum(f.endswith(".tex") for f in files)
    print(
        "wrote  %s/  %d files  (%d CD, %d pairwise, %d acc-vs-bits, %d tex)"
        % (out, len(files), counts["cd"], counts["pair"], counts["curve"], n_tex)
    )
    if skipped:
        print(
            "skipped  %s: no dataset has every method of the figure"
            % ", ".join(skipped)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
