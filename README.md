<h1 align="center">Online SPARTAN</h1>

<p align="center">
  <em>A symbolic representation for unbounded time-series streams, whose distance<br>
  stays a valid lower bound while the subspace underneath it moves.</em>
</p>

<p align="center">
  <img alt="language"     src="https://img.shields.io/badge/language-C11-33FF66?style=flat-square&labelColor=0A1F0D&logo=c&logoColor=33FF66">
  <img alt="compiler"     src="https://img.shields.io/badge/gcc-13.4-33FF66?style=flat-square&labelColor=0A1F0D&logo=gnu&logoColor=33FF66">
  <img alt="python"       src="https://img.shields.io/badge/python-3.9%2B%20%7C%20numpy-33FF66?style=flat-square&labelColor=0A1F0D&logo=python&logoColor=33FF66">
  <img alt="dependencies" src="https://img.shields.io/badge/C%20core%20deps-libm%20only-33FF66?style=flat-square&labelColor=0A1F0D">
  <img alt="variants"     src="https://img.shields.io/badge/variants-default%20%7C%20STAGING__A-33FF66?style=flat-square&labelColor=0A1F0D">
  <img alt="sanitizers"   src="https://img.shields.io/badge/asan%20%7C%20ubsan-clean-33FF66?style=flat-square&labelColor=0A1F0D">
</p>

SPARTAN turns a time series into a short word by projecting it onto its principal
components and quantising each coordinate, spending more alphabet on the directions
that carry more variance. It assumes a corpus: one pass over everything, one PCA, one
dictionary.

A stream has no corpus. It arrives one window at a time, it never ends, and the
directions that mattered an hour ago may not matter now. Online SPARTAN keeps the
representation current without revisiting the stream, and keeps the lower bound
intact across every change it makes.

## The method

The stream is cut into windows of fixed length. Each window is optionally
z-normalised and treated as one point in the space of windows.

**Epochs.** The representation is organised in epochs. An epoch fixes a basis
of `components` principal directions and a dictionary: the number of bits of
each position and the cut points that map a coordinate to a symbol. Within an
epoch every window is projected onto the basis and each coordinate is
quantised with the dictionary, so all words of an epoch are directly
comparable. Each word is stored with its epoch and with the norm of the part of
the window that the basis does not represent.

**Warm-up.** The first `warmup` windows produce no words. They give epoch 0: its
basis is the exact PCA of these windows, the bit budget `total_bits` is split
across the positions according to the variance of each direction (as in
SPARTAN, with `lambda` pulling towards an even split), and the cut points are
quantiles of the projected warm-up windows.

**Tracking.** After the warm-up, every window updates an online estimate of the
principal subspace (Oja's rule on the window centred by a running mean,
smoothed over time and re-orthonormalised periodically). The words are always
written with the basis of the current epoch, not with the moving estimate. The
estimate is only used to measure how far the data has moved: the largest
principal angle between the estimate and the epoch basis.

**New epochs.** A new epoch opens in two cases.

- Type 1: the variance of the directions has changed enough that a different
  bit split would describe the recent windows better. This is checked once
  every `ring_window` windows. The basis is kept and
  only the split and the cut points are rebuilt, from the windows of a ring
  buffer of the last `ring_window` windows.
- Type 2: the largest principal angle exceeds `theta_threshold_deg`. The new
  basis is the exact PCA of the windows in the ring buffer, and the dictionary
  is rebuilt from their projections.

Opening an epoch costs memory proportional to the ring buffer only; earlier
windows are never revisited, and earlier words are never rewritten.

**Distances across epochs.** Two words of the same epoch are compared with the
MINDIST of SPARTAN. Two words of different epochs are compared in the older of
the two epochs, in one of three forms: `search` cuts the later window again
with the basis and dictionary of the older epoch; `box` carries the region of
the later word into the older epoch through the map between the two bases and
adds the stored norm of the part outside the basis; `join` bounds that part
from the words alone. `box` and `join` require z-normalised windows. In every form the result is a lower bound of the Euclidean
distance between the two windows.

**Scope.** The library provides the representation itself: the encoding of
windows into words, the dictionaries, and the distances between words.
Similarity search, classification, clustering and anomaly detection are not
part of the method; the evaluation applies established downstream algorithms
to the words and uses their accuracy as a measure of representation quality.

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
