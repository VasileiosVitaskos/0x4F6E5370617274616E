"""One LaTeX document with every figure and table in plots/out, laid out as in a two-column VLDB paper, to check them by eye.

    python plots/preview.py
    latexmk -pdf -pvc -cd plots/out/preview.tex     # compiles, opens the PDF, recompiles on every change

The page has the paper's text block (506pt, columns of 241pt) and its frame drawn, so anything that sticks out shows; a figure wider than the page also says by how much, in red.
For now every figure goes across the page, with a title; the final size is decided for the paper.
"""

import glob
import os
import re

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")  # plots/out/
TASKS = ("one", "two", "three", "four", "five")
NAMES = dict(
    onspartan="ONSPARTAN",
    offspartan="OFFSPARTAN",
    spartan="SPARTAN",
    static="SPARTAN-static",
    sax="SAX",
    sfa="SFA",
    ed="ED",
    box="ONSPARTAN box",
    join="ONSPARTAN join",
    per_channel="per channel",
    shared="shared basis",
)
ARCHIVE = dict(uad="TSB-UAD", adu="TSB-AD-U", adm="TSB-AD-M")
ALGO = dict(hc="hierarchical", pam="k-medoids")
DIST = dict(l1="L1 between words", mindist="lower bounds")
STREAM = dict(
    stationary="stationary",
    slow_drift="slow drift",
    abrupt="abrupt",
    recurring="recurring",
)
RULES = (  # (task, file name pattern, title); groups of the pattern fill the title through the tables above
    (
        1,
        r"cd_(l1|mindist)",
        lambda m: "Classification: critical difference of mean ranks, %s" % DIST[m[1]],
    ),
    (
        1,
        r"acc_vs_bits",
        lambda m: "Classification: mean accuracy against bits per word",
    ),
    (
        1,
        r"pair_(\w+)_vs_(\w+)",
        lambda m: "Classification: accuracy per dataset, %s against %s"
        % (NAMES[m[1]], NAMES[m[2]]),
    ),
    (
        2,
        r"cd_(l1|mindist)_(hc|pam)",
        lambda m: "Clustering (%s): critical difference of ARI ranks, %s"
        % (ALGO[m[2]], DIST[m[1]]),
    ),
    (
        2,
        r"bars_(hc|pam)",
        lambda m: "Clustering (%s): mean RI, ARI and NMI per method" % ALGO[m[1]],
    ),
    (
        2,
        r"pair_(\w+)_vs_(\w+)_(hc|pam)",
        lambda m: "Clustering (%s): ARI per dataset, %s against %s"
        % (ALGO[m[3]], NAMES[m[1]], NAMES[m[2]]),
    ),
    (
        3,
        r"cd_(\w+)_s(\d+)",
        lambda m: "Anomalies, %s stride %s: critical difference of VUS-PR ranks"
        % (ARCHIVE[m[1]], m[2]),
    ),
    (
        3,
        r"example_(\d+)",
        lambda m: "Multivariate anomalies, example %s: an event the shared basis catches and per channel misses"
        % m[1],
    ),
    (
        3,
        r"length_(\w+)_s(\d+)",
        lambda m: "Anomalies, %s stride %s: VUS-PR gain over SPARTAN-static against series length"
        % (ARCHIVE[m[1]], m[2]),
    ),
    (
        3,
        r"pair_per_channel_vs_shared_(\w+)_s(\d+)",
        lambda m: "Multivariate anomalies, %s: VUS-PR per series, per channel against shared basis"
        % ARCHIVE[m[1]],
    ),
    (
        3,
        r"pair_(\w+)_vs_(\w+)_(\w+)_s(\d+)",
        lambda m: "Anomalies, %s stride %s: VUS-PR per series, %s against %s"
        % (ARCHIVE[m[3]], m[4], NAMES[m[1]], NAMES[m[2]]),
    ),
    (
        3,
        r"summary_(\w+)_s(\d+)",
        lambda m: "Anomalies, %s stride %s: mean scores per method"
        % (ARCHIVE[m[1]], m[2]),
    ),
    (
        3,
        r"theta_(\w+)_s(\d+)",
        lambda m: "Anomalies, %s stride %s: the effect of the angle threshold"
        % (ARCHIVE[m[1]], m[2]),
    ),
    (
        3,
        r"votes",
        lambda m: "Multivariate anomalies: series won by each basis, sign test",
    ),
    (4, r"cd_tlb", lambda m: "Indexing: critical difference of TLB ranks"),
    (
        4,
        r"correctness",
        lambda m: "Indexing: exact 1-NN, wrong answers and lower-bound violations",
    ),
    (4, r"drift_real", lambda m: "Indexing over time, real streams: mean TLB and wins"),
    (
        4,
        r"pair_(\w+)_vs_(\w+)_tlb",
        lambda m: "Indexing: TLB per dataset, %s against %s"
        % (NAMES[m[1]], NAMES[m[2]]),
    ),
    (4, r"pruned", lambda m: "Indexing: fraction of the train set pruned per query"),
    (
        4,
        r"time_real_(\d+)",
        lambda m: "Indexing over time: TLB and cost, real stream %s" % m[1],
    ),
    (
        4,
        r"time_(\w+)",
        lambda m: "Indexing over time: TLB and cost, %s synthetic stream"
        % STREAM.get(m[1], m[1]),
    ),
    (
        4,
        r"tlb_w",
        lambda m: "Indexing: mean TLB against word length, one panel per alphabet",
    ),
    (5, r"cost", lambda m: "Streaming: time, memory and tracking per stream"),
    (5, r"memory", lambda m: "Streaming: memory over time"),
    (
        5,
        r"tracking",
        lambda m: "Streaming: principal angles to the exact PCA of the last ring of windows",
    ),
    (
        5,
        r"channels",
        lambda m: "Streaming: time per window and C state against channels",
    ),
    (
        5,
        r"correlation",
        lambda m: "Streaming: a change in correlation only, epochs per basis",
    ),
)


def title(task, base):
    """The figure's title for the paper reader, from its file name; the file name itself when no rule fits."""
    for t, pattern, make in RULES:
        m = re.fullmatch(pattern, base)
        if t == task and m:
            try:
                text = make(m)
                part = (
                    ("b" if "Multivariate" in text or "TSB-AD-M" in text else "a")
                    if task == 3
                    else ""
                )
                return "Task %d%s. %s" % (task, part, text)
            except KeyError:
                break
    return "Task %d. %s" % (task, base.replace("_", " "))


HEAD = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[letterpaper,textwidth=506pt,textheight=9.25in,columnsep=24pt,showframe]{geometry}
\usepackage{pgfplots,booktabs,amsmath,caption,xcolor}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
% \fit{file}: the figure, and in red how much wider than its column or page it came out
\newsavebox\figbox
\newcommand{\fit}[1]{\sbox\figbox{\input{#1}}\usebox\figbox
  \ifdim\wd\figbox>\linewidth\par{\color{red}\bfseries too wide by \the\dimexpr\wd\figbox-\linewidth\relax}\fi}
MACROS
\begin{document}
"""


def entry(path, task):
    rel = os.path.relpath(path, OUT)
    cap = r"\textbf{%s}\\ {\scriptsize\texttt{\detokenize{%s}}}" % (
        title(task, os.path.basename(path)[:-4]),
        rel,
    )
    return (
        "\\begin{figure*}[p]\\centering\n\\fit{%s}\n\\caption*{%s}\n\\end{figure*}\n"
        % (rel, cap)
    )


def main():
    macros, entries, counts = [], [], []
    for i, word in enumerate(TASKS, 1):
        macros.append(r"\newcommand{\task%sout}{task%d/}" % (word, i))
        files = sorted(glob.glob(os.path.join(OUT, "task%d" % i, "*.tex")))
        if files:
            counts.append("task%d %d" % (i, len(files)))
        entries += [entry(p, i) for p in files]
    entries = [
        e + ("\\clearpage\n" if n % 4 == 3 else "") for n, e in enumerate(entries)
    ]  # flush every 4: LaTeX holds at most 18 floats
    with open(os.path.join(OUT, "preview.tex"), "w") as f:
        f.write(HEAD.replace("MACROS", "\n".join(macros)))
        f.write("".join(entries))
        f.write("\\end{document}\n")
    print(
        "wrote  plots/out/preview.tex  (%s; every one across the page, with its title)"
        % (", ".join(counts) or "no figures yet")
    )
    print("view   latexmk -pdf -pvc -cd plots/out/preview.tex")


if __name__ == "__main__":
    main()
