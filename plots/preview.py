import glob
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")  # plots/out/
TASKS = ("one", "two", "three", "four", "five")
WIDE = (
    "cd_",
    "memory",
    "tracking",
    "cost",
)  # names that start with these go across both columns (figure*)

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


def entry(path, wide):
    name = r"\texttt{\detokenize{%s}}" % os.path.relpath(path, OUT)
    body = r"\fit{%s}" % os.path.relpath(path, OUT)
    if wide:
        return (
            "\\begin{figure*}[t]\\centering\n%s\n\\caption*{%s}\n\\end{figure*}\n\\clearpage\n"
            % (body, name)
        )
    return (
        "\\par\\noindent\\begin{minipage}{\\columnwidth}\\centering\n%s\n\\par\\smallskip{\\small %s}\n\\end{minipage}\\par\\bigskip\n"
        % (body, name)
    )


def main():
    macros, wide, narrow, counts = [], [], [], []
    for i, word in enumerate(TASKS, 1):
        macros.append(r"\newcommand{\task%sout}{task%d/}" % (word, i))
        files = sorted(glob.glob(os.path.join(OUT, "task%d" % i, "*.tex")))
        if files:
            counts.append("task%d %d" % (i, len(files)))
        for f in files:
            (wide if os.path.basename(f).startswith(WIDE) else narrow).append(f)
    with open(os.path.join(OUT, "preview.tex"), "w") as f:
        f.write(HEAD.replace("MACROS", "\n".join(macros)))
        f.write(
            "".join(entry(p, True) for p in wide)
            + "".join(entry(p, False) for p in narrow)
        )
        f.write("\\end{document}\n")
    print(
        "wrote  plots/out/preview.tex  (%s; %d across both columns)"
        % (", ".join(counts) or "no figures yet", len(wide))
    )
    print("view   latexmk -pdf -pvc -cd plots/out/preview.tex")


if __name__ == "__main__":
    main()
