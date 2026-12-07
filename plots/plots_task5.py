#!/usr/bin/env python3
"""Task 5 figures as paper-ready data: CSV laid out in Python plus PGFPlots .tex that only draws."""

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

ON = "online_t35"
STRIDE = 25  # [points] task5_streaming.STRIDE
THETA = 35  # [deg]
W = 8  # components, task5_streaming.W; angle<W> is the largest principal angle
HEAD = (
    r"\providecommand{\taskfiveout}{}%% paper: \newcommand{\taskfiveout}{plots/out/task5/} once, before the first \input"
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

GRID_TEX = (
    HEAD
    + r"""%% %(name)s: %(what)s, one panel per synthetic stream, known changes dashed. needs \usepgfplotslibrary{groupplots}. Data: %(name)s_<stream>.csv
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 2, horizontal sep=1.4cm, vertical sep=2cm},
  width=0.48\linewidth, height=4cm, grid=major, grid style={dashed, gray!30}, scaled x ticks=false, %(axis)s,
  tick label style={font=\footnotesize, /pgf/number format/1000 sep={}}, title style={font=\footnotesize}, legend style={font=\scriptsize, legend columns=-1, at={(1.1,1.35)}, anchor=south}]
%(panels)s
\end{groupplot}
\end{tikzpicture}
"""
)

CHANNELS_TEX = (
    HEAD
    + r"""%% channels: time per window and C state against channels, default build and STAGING_A. needs \usepgfplotslibrary{groupplots}. Data: channels.csv
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, width=0.48\linewidth, height=4.5cm, xlabel={channels $d$},
  xtick={1,2,4,8}, grid=major, grid style={dashed, gray!30}, tick label style={font=\footnotesize}, legend style={font=\scriptsize, legend columns=-1, at={(1.15,1.05)}, anchor=south}]
\nextgroupplot[ylabel={time per window [$\mu$s]}]
  \addplot[thick, orange!80!black, mark=square*] table[col sep=comma, x=d, y=us_pca] {\taskfiveout channels.csv}; \addlegendentry{default}
  \addplot[thick, blue!70!black, mark=triangle*] table[col sep=comma, x=d, y=us_oja] {\taskfiveout channels.csv}; \addlegendentry{STAGING\_A}
\nextgroupplot[ylabel={C state [KiB]}]
  \addplot[thick, orange!80!black, mark=square*] table[col sep=comma, x=d, y=kib_pca] {\taskfiveout channels.csv};
  \addplot[thick, blue!70!black, mark=triangle*] table[col sep=comma, x=d, y=kib_oja] {\taskfiveout channels.csv};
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
                if r["task"] == "task5" and not r["error"] and r["value"] != ""
            ]
    return rows


def by_series(rows):
    """{series: {(method, metric): row}}."""
    out = defaultdict(dict)
    for r in rows:
        out[r["dataset"]][r["method"], r["metric"]] = r
    return out


def value(s, method, metric, col="value"):
    r = s.get((method, metric))
    return float(r[col]) if r else np.nan


def series_points(s, method, metric):
    cps = sorted(
        int(m.group(1))
        for (mt, met) in s
        for m in [re.match(r"window_t(\d+)$", met)]
        if m
    )
    return [
        (value(s, "-", "window_t%02d" % c), value(s, method, "%s_t%02d" % (metric, c)))
        for c in cps
    ]


def angles(s, method):
    """[(window, median, largest)] of the W principal angles at every checkpoint [deg]."""
    per = [series_points(s, method, "angle%d_deg" % i) for i in range(1, W + 1)]
    return [
        (pts[0][0], np.median([a for _, a in pts]), max(a for _, a in pts))
        for pts in zip(*per)
    ]


def tex_table(out, name, what, head, recs, units=None):
    body = "\n".join(" & ".join(str(c) for c in r.values()) + r" \\" for r in recs)
    head = " & ".join(head) + (
        " \\\\\n" + " & ".join(units) if units else ""
    )  # optional second header row with the units
    return [
        p1._write(out, name + ".csv", recs),
        p1._tex(
            out,
            name + ".tex",
            TABLE_TEX
            % dict(
                name=name,
                what=what,
                cols="l" + "r" * (len(recs[0]) - 1),
                head=head,
                body=body,
            ),
        ),
    ]


def changes_of(kind):
    return [c // STRIDE for c in synthetic.frequencies(kind, synthetic.N)[1]]


def grid(out, name, what, axis, data, lines):
    """One 2x2 groupplot over the synthetic streams; lines: (column, style, legend)."""
    files, panels = [], []
    for i, kind in enumerate(synthetic.KINDS):
        if kind not in data:
            continue
        recs = data[kind]
        files.append(p1._write(out, "%s_%s.csv" % (name, kind), recs))
        src = r"{\taskfiveout %s_%s.csv}" % (name, kind)
        panel = [r"\nextgroupplot[title={%s}]" % kind.replace("_", " ")]
        panel += [
            r"  \draw[red!60, dashed] ({axis cs:%d,0}|-{rel axis cs:0,0}) -- ({axis cs:%d,0}|-{rel axis cs:0,1});"
            % (c, c)
            for c in changes_of(kind)
        ]
        for col, style, legend in lines:
            panel.append(
                r"  \addplot[%s] table[col sep=comma, x=window, y=%s] %s;"
                % (style, col, src)
                + (r" \addlegendentry{%s}" % legend if i == 0 and legend else "")
            )
        panels.append("\n".join(panel))
    if panels:
        files.append(
            p1._tex(
                out,
                name + ".tex",
                GRID_TEX
                % dict(name=name, what=what, axis=axis, panels="\n".join(panels)),
            )
        )
    return files


def uni(rows, out, counts):
    files = []
    data = by_series(
        [r for r in rows if not r["dataset"].startswith(("correlation/", "channels/"))]
    )
    synth = {
        k.split("/", 1)[1]: s for k, s in data.items() if k.startswith("synthetic/")
    }
    real = {k: s for k, s in data.items() if not k.startswith("synthetic/")}
    mem, ang = {}, {}
    for kind, s in synth.items():
        b, d, a = (
            series_points(s, m, "bytes") for m in ("batch", ON + "_pca", ON + "_oja")
        )
        mem[kind] = [
            dict(
                window=int(w),
                batch="%.0f" % (x / 1024),
                default="%.1f" % (y / 1024),
                staging_a="%.1f" % (z / 1024),
            )
            for (w, x), (_, y), (_, z) in zip(b, d, a)
        ]
        ang[kind] = [
            dict(
                window=int(w),
                online_med="%.2f" % om,
                online_max="%.2f" % ox,
                static_med="%.2f" % sm,
                static_max="%.2f" % sx,
            )
            for (w, om, ox), (_, sm, sx) in zip(angles(s, ON), angles(s, "static"))
        ]
    made = grid(
        out,
        "memory",
        "bytes held against stream length [KiB]",
        "ymode=log, ylabel={memory [KiB]}, xlabel={window}",
        mem,
        [
            ("batch", "thick, orange!80!black", "batch (all windows)"),
            ("default", "thick, blue!70!black", "ONSPARTAN default"),
            ("staging_a", "thick, blue!40, dashed", "ONSPARTAN STAGING\\_A"),
        ],
    )
    made += grid(
        out,
        "tracking",
        "principal angles between the basis that writes and the exact PCA of the last ring of windows, median solid, largest dashed [deg]",
        "ymin=0, ymax=90, ylabel={angle [deg]}, xlabel={window}",
        ang,
        [
            ("online_med", "thick, blue!70!black", "ONSPARTAN median"),
            ("online_max", "thick, blue!70!black, dashed", "ONSPARTAN largest"),
            ("static_med", "thick, gray", "static median"),
            ("static_max", "thick, gray, dashed", "static largest"),
        ],
    )
    files += made
    counts["grid"] += sum(f.endswith(".tex") for f in made)
    recs = []
    groups = [(k, {"synthetic/" + k: synth[k]}) for k in synthetic.KINDS if k in synth]
    if real:
        groups.append(("real (%d, mean)" % len(real), real))
    for label, ss in groups:
        col = lambda m, met, c="value": np.nanmean(
            [value(s, m, met, c) for s in ss.values()]
        )  # noqa: E731
        last = lambda m: np.nanmean(
            [series_points(s, m, "bytes")[-1][1] for s in ss.values()]
        )  # noqa: E731
        epochs = col(ON, "epochs_t1") + col(ON, "epochs_t2")
        recs.append(
            dict(
                stream=label.replace("_", " "),
                epochs="%.1f" % epochs if len(ss) > 1 else "%d" % epochs,
                ours_s="%.2f" % col(ON, "seconds_per_window", "seconds"),
                batch_all_s="%.2f" % col("batch_all", "rebuild_seconds"),
                batch_ring_s="%.2f" % col("batch_ring", "rebuild_seconds"),
                final_mib="%.2f / %.1f"
                % (last(ON + "_pca") / 2**20, last("batch") / 2**20),
                angle_deg="%.1f / %.1f"
                % tuple(
                    np.nanmean(
                        [
                            np.mean([a[1:] for a in angles(s, ON)], axis=0)
                            for s in ss.values()
                        ],
                        axis=0,
                    )
                ),
                noise_deg="%.1f" % col(ON, "noise_deg"),
            )
        )
    if recs:
        # the C state is the same on every stream (it depends on the build only), so it is in channels.tex, not here
        files += tex_table(
            out,
            "cost",
            "our whole stream against the batch's fits alone at the moments we open epochs (a lower bound: it also re-encodes and writes words); memory at the end",
            [
                "stream",
                "epochs",
                "ours",
                "fits, all",
                "fits, ring",
                "memory",
                "angle",
                "noise",
            ],
            recs,
            [
                "",
                "",
                "[s]",
                "[s]",
                "[s]",
                "ours/batch [MiB]",
                "med./max [deg]",
                "[deg]",
            ],
        )
        counts["table"] += 1
    return files, len(synth), len(real)


def multi(rows, out, counts):
    files = []
    data = by_series(
        [r for r in rows if r["dataset"].startswith(("correlation/", "channels/"))]
    )
    recs = []
    for what in ("change", "none"):
        s = data.get("correlation/" + what)
        if not s:
            continue
        recs.append(
            dict(
                stream="relation flips" if what == "change" else "no change (control)",
                shared=int(value(s, "shared", "epochs_t2")),
                per_channel=int(value(s, "per_channel", "epochs_t2")),
                delay=(
                    "%d" % value(s, "shared", "delay_windows")
                    if what == "change"
                    else "-"
                ),
                settled=(
                    "%d" % value(s, "shared", "settled_windows")
                    if what == "change"
                    else "-"
                ),
            )
        )
    if recs:
        files += tex_table(
            out,
            "correlation",
            "type 2 epochs; delay and settling in windows after the flip",
            [
                "stream",
                "shared basis",
                "per channel",
                "first epoch after",
                "last epoch after",
            ],
            recs,
        )
        counts["table"] += 1
    ch = []
    for d in sorted(int(k.split("/d")[1]) for k in data if k.startswith("channels/")):
        s = data["channels/d%d" % d]
        ch.append(
            dict(
                d=d,
                us_pca="%.2f" % (1e6 * value(s, "pca", "seconds_per_window")),
                us_oja="%.2f" % (1e6 * value(s, "oja", "seconds_per_window")),
                kib_pca="%.1f" % (value(s, "pca", "state_bytes") / 1024),
                kib_oja="%.1f" % (value(s, "oja", "state_bytes") / 1024),
            )
        )
    if ch:
        files += [
            p1._write(out, "channels.csv", ch),
            p1._tex(out, "channels.tex", CHANNELS_TEX),
        ]
        counts["channels"] += 1
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="results.csv of task 5 runs (part uni and/or multi), or their shards",
    )
    args = ap.parse_args()
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "out", "task5"
    )  # plots/out/task5/
    os.makedirs(out, exist_ok=True)
    rows = read(args.results)
    counts = defaultdict(int)
    print("plots  task5  %d files" % len(args.results))
    files, n_syn, n_real = uni(rows, out, counts)
    if n_syn or n_real:
        print("  uni    %d real streams, %d synthetic" % (n_real, n_syn))
    made = multi(rows, out, counts)
    if made:
        print("  multi  correlation and channels")
    files += made
    print(
        "wrote  %s/  %d files  (%d grids, %d tables, %d channel figures, %d tex)"
        % (
            out,
            len(files),
            counts["grid"],
            counts["table"],
            counts["channels"],
            sum(f.endswith(".tex") for f in files),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
