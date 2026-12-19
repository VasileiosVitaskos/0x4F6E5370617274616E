<h1 align="center">Online SPARTAN</h1>

<p align="center">
  <em>A symbolic representation for unbounded time-series streams, whose distance<br>
  stays a valid lower bound while the subspace underneath it moves.</em>
</p>

<p align="center">
  <img alt="language"   src="https://img.shields.io/badge/language-C11-39FF14?style=flat-square&labelColor=0D1117&logo=c&logoColor=39FF14">
  <img alt="compiler"   src="https://img.shields.io/badge/gcc-13.4-39FF14?style=flat-square&labelColor=0D1117&logo=gnu&logoColor=39FF14">
  <img alt="build"      src="https://img.shields.io/badge/build-make-39FF14?style=flat-square&labelColor=0D1117">
  <img alt="tests"      src="https://img.shields.io/badge/tests-unit%20%7C%20golden%20%7C%20re--derivation-39FF14?style=flat-square&labelColor=0D1117">
  <img alt="sanitizers" src="https://img.shields.io/badge/asan%20%7C%20ubsan-clean-39FF14?style=flat-square&labelColor=0D1117">
  <img alt="status"     src="https://img.shields.io/badge/status-research%20prototype-39FF14?style=flat-square&labelColor=0D1117">
</p>


## Overview

SPARTAN [1] is a data-adaptive symbolic approximation for time series. A series
is projected onto its principal components, and each coordinate is quantised
with an alphabet whose size depends on the variance of the corresponding
direction. The method assumes a static collection: the principal components and
the dictionary are computed once, over all available data.

This repository contains Online SPARTAN, a symbolic representation for
unbounded time-series streams. The representation is maintained as windows
arrive, without revisiting past data, and the distance between symbolic words
remains a lower bound of the Euclidean distance when the underlying subspace is
updated.

The scope of the library is the representation itself: the encoding of windows
into words, the dictionaries, and the distances between words. Similarity
search, classification, clustering and anomaly detection are not part of the
method; the evaluation applies established downstream algorithms to the words
and uses their accuracy as a measure of representation quality.

## Requirements

- A C11 compiler (`gcc` or `clang`; tested with `gcc 13.4`) and GNU `make`. The
  C library has no external dependencies and links only against `libm`.
- A Linux or POSIX environment.
- Python 3.9 or later with `numpy` for the Python package.
- For the evaluation only: `scipy`, `scikit-learn`, `pandas` and `kmedoids`, and
  a copy of the reference SPARTAN implementation [2] with its own dependencies.

## Installation

```bash
make lib          # build/libspartan.so and build/libspartan_A.so
pip install -e .  # the onlinespartan Python package
```

The library is built in two variants. The default variant is the method
described above; the `STAGING_A` variant retains an earlier re-basing design
and is kept for comparison. In Python the variant is selected with
`rebase="pca"` (default) or `rebase="oja"`.

## Usage

```python
import numpy as np
import onlinespartan as osp

x = np.sin(np.arange(200000) / 7.0)
rep = osp.Encoder(window=100, components=8, total_bits=32).encode(x)

rep.words                                                    # one word per window
d = rep.distance(np.arange(5), np.arange(5, 10), frames=x)   # lower bounds between words
```

`osp.Stream` provides the same encoding one window at a time. All settings and
their default values are defined in the C library (`csrc/config.c` and
`config_default_mv` in `csrc/spartan.c`); `Stream.settings()` returns the
values resolved for a run.

## Example notebook

`notebooks/OnspartanLibPresentation.ipynb` encodes a synthetic stream whose
frequencies change halfway, and shows the epochs that open and the words of
each epoch.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VasileiosVitaskos/0x4F6E5370617274616E/blob/lib/notebooks/OnspartanLibPresentation.ipynb)

## Testing

```bash
make golden-check
```

Every file written by a set of fixed runs, for both variants and for the debug
and optimised builds, is compared byte for byte against `tests/golden`.

## Evaluation

The evaluation consists of the following tasks:

| Script | Task |
| :- | :- |
| `bench/task1_classification.py` | 1-NN classification on the UCR archive [3] |
| `bench/task2_clustering.py` | Clustering on the UCR archive |
| `bench/task3a_anomaly.py` | Univariate anomaly detection on TSB-UAD [4] and TSB-AD-U [5] |
| `bench/task3b_multivariate.py` | Multivariate anomaly detection on TSB-AD-M [5] |
| `bench/task4_indexing.py` | Tightness of the lower bound and pruning in exact similarity search |
| `bench/task5_streaming.py` | Memory, latency and multivariate scaling of the stream |

The baselines are taken from the reference SPARTAN implementation [2], with
the exception of pSAX and cSAX [6], which are ported to Python in
`bench/psax_csax.py`. The datasets are not part of the repository. The scripts
in `bench/run/` run all tasks in a reduced local configuration and in a full
configuration, and `bench/run/Instructions.md` describes the complete
procedure. The scripts in `plots/` produce the figures and tables from the
outputs of the tasks.

## Repository layout

```text
csrc/             C library and command-line driver
onlinespartan/    Python package (ctypes binding to the C library)
notebooks/        example notebook
bench/            evaluation tasks and baseline ports
bench/run/        scripts that run the tasks
plots/            figures and tables from the evaluation outputs
tests/            golden regression files and synthetic test streams
```

## Acknowledgements

This work builds on SPARTAN and on its reference implementation [2]. We thank
Fan Yang for the reference implementation and for his assistance with the
experimental evaluation.

## References

[1] F. Yang and J. Paparrizos. SPARTAN: Data-Adaptive Symbolic Time-Series
Approximation. In Proceedings of the 2025 ACM SIGMOD International Conference on
Management of Data, 2025. https://dl.acm.org/doi/10.1145/3725357

[2] SPARTAN reference implementation. https://github.com/TheDatumOrg/SPARTAN

[3] H. A. Dau, A. Bagnall, K. Kamgar, C.-C. M. Yeh, Y. Zhu, S. Gharghabi,
C. A. Ratanamahatana and E. Keogh. The UCR Time Series Archive. IEEE/CAA Journal
of Automatica Sinica, 6(6):1293-1305, 2019.

[4] J. Paparrizos, Y. Kang, P. Boniol, R. S. Tsay, T. Palpanas and
M. J. Franklin. TSB-UAD: An End-to-End Benchmark Suite for Univariate
Time-Series Anomaly Detection. Proceedings of the VLDB Endowment,
15(8):1697-1711, 2022.

[5] Q. Liu and J. Paparrizos. The Elephant in the Room: Towards A Reliable
Time-Series Anomaly Detection Benchmark. In Advances in Neural Information
Processing Systems (NeurIPS), 2024.

[6] K. Bountrogiannis, G. Tzagkarakis and P. Tsakalides. Distribution Agnostic
Symbolic Representations for Time Series Dimensionality Reduction and Online
Anomaly Detection. IEEE Transactions on Knowledge and Data Engineering, 2022.
