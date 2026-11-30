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

SPARTAN turns a time series into a short word by projecting it onto its principal
components and quantising each coordinate, spending more alphabet on the directions
that carry more variance. It assumes a corpus: one pass over everything, one PCA, one
dictionary.

A stream has no corpus. It arrives one window at a time, it never ends, and the
directions that mattered an hour ago may not matter now. Online SPARTAN keeps the
representation current without revisiting the stream, and keeps the lower bound
intact across every change it makes.

---

## Requirements

- **C compiler:** `gcc` or `clang` (tested on `gcc 13.4`), plus GNU `make`. The C core has zero external dependencies and links only `libm`.
- **Platform:** Linux / POSIX.
- **Python environment (for evaluation scripts only):** Python 3.8+ with `numpy`, `scipy`, `scikit-learn`, `numba`, `pandas`, `matplotlib`, and `kmedoids`, alongside a local checkout of the reference SPARTAN repository.

---


