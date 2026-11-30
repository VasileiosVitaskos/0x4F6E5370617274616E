#!/usr/bin/env python3
"""Golden regression for the C: everything a run writes, before and after.

The refactor that turns main.c into a library must not change a single
number. This records what the CURRENT C writes on a fixed set of cases and
later checks that the refactored C writes exactly the same, byte for byte.

    python3 tests/golden.py record            the photograph, done ONCE
    python3 tests/golden.py check             after every change
    python3 tests/golden.py check --cases tsb_drift raw_levels
    python3 tests/golden.py check --release   the -O2 builds, same golden

What is compared, per case:
    words.csv, epochs.csv, settings.cfg, every dict_n.csv and basis_n.csv,
    and stderr.txt: the whole log the C printed, minus the 'time' line,
    which changes every run. The log carries every angle reading, every cut
    and every re-basing, so a change in the dynamics shows up there even if
    no word moved.

Why byte for byte: the refactor only moves code, it does not reorder a
single floating-point operation, so with the same compiler and the same
flags every %.17g must come out identical. A difference in the 17th digit
means something was changed, not rounded.

Both record and check run each case in the SAME scratch folder
(tests/golden/_run/<case>): the C writes its own out_dir and words paths into
settings.cfg and the log, so a different folder would differ for nothing.

Inputs: the tsb streams are read where make_tsb.py put them and only their
sha256 is stored; the generated inputs are written once, at record time, into
tests/golden/data/ and reused, so a newer numpy can never change them. A
changed input is reported as such, never as a difference of the C.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GOLD = os.path.join(HERE, "golden")
RUN = os.path.join(GOLD, "_run")
DATA = os.path.join(GOLD, "data")

BINS = {
    "B": os.path.join(ROOT, "build", "spartan_toy_dbg"),
    "A": os.path.join(ROOT, "build", "spartan_A_dbg"),
}
# The optimised builds, for check --release: the debug and the -O2 builds
# must write the same numbers, or the library (-O2) and the golden (debug)
# could never agree
RELEASE_BINS = {
    "B": os.path.join(ROOT, "build", "spartan_toy"),
    "A": os.path.join(ROOT, "build", "spartan_A"),
}

# Settings of the generated cases. Test settings, not algorithm defaults: they
# are chosen so that each case opens epochs, which is what a case must do to
# protect the epoch code at all (see the t1/t2 column)
RAW_CFG = dict(
    window=100,
    stride=10,
    components=16,
    total_bits=64,
    ring_window=256,
    warmup=256,
    window_znorm="false",
)
MV3_CFG = dict(window=64, components=8, total_bits=16, ring_window=256, warmup=256)

# name, build, input, channels, extra settings. "gen:<what>" is an input this
# script generates; anything else is a path relative to the repo root
CASES = [
    ("tsb_clean", "B", "tests/tsb/data/tsb_clean.frames", 1, {}),
    ("tsb_noisy", "B", "tests/tsb/data/tsb_noisy.frames", 1, {}),
    ("tsb_drift", "B", "tests/tsb/data/tsb_drift.frames", 1, {}),
    ("tsb_drift", "A", "tests/tsb/data/tsb_drift.frames", 1, {}),
    ("tsb_drift_strong", "B", "tests/tsb/data/tsb_drift_strong.frames", 1, {}),
    ("tsb_drift_strong", "A", "tests/tsb/data/tsb_drift_strong.frames", 1, {}),
    (
        "tsb_drift_strong_ahead0.5",
        "A",
        "tests/tsb/data/tsb_drift_strong.frames",
        1,
        dict(freeze_ahead=0.5),
    ),
    ("stride_half", "B", "tests/tsb/data/tsb_drift.frames", 1, dict(stride=128)),
    ("raw_levels", "B", "gen:raw_levels", 1, RAW_CFG),
    ("raw_levels", "A", "gen:raw_levels", 1, RAW_CFG),
    ("mv3_channels", "B", "gen:mv3", 3, MV3_CFG),
]


# --------------------------------------------------------------------------
# generated inputs
# --------------------------------------------------------------------------


def gen_raw_levels():
    """One channel, raw scale: a random walk on a sine, a level shift at a
    third and an amplitude jump at two thirds (the shape check_affine.py
    uses). Exercises the window_znorm = false path: Oja's causal RMS scale
    and its cap (main.c, the block under 'Raw windows only')."""
    n = 30000
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=n)) * 0.1 + np.sin(np.arange(n) / 7.0)
    x[n // 3 :] += 4.0
    x[2 * n // 3 :] *= 2.5
    return x.reshape(-1, 1)


def gen_mv3():
    """Three channels. For the first half channel 1 follows channel 0, for
    the second half it moves against it, and channel 2 is independent
    throughout: each channel alone looks the same before and after, only the
    relation changes. Exercises the per-channel z-norm and the Mode-1
    unfolding (stream.c, stream_next)."""
    n = 40000
    rng = np.random.default_rng(1)
    t = np.arange(n)
    a = np.sin(2 * np.pi * t / 32.0) + 0.3 * rng.normal(size=n)
    sign = np.where(t < n // 2, 1.0, -1.0)
    b = sign * np.sin(2 * np.pi * t / 32.0) + 0.3 * rng.normal(size=n)
    c = np.sin(2 * np.pi * t / 50.0 + 1.0) + 0.3 * rng.normal(size=n)
    return np.column_stack([a, b, c])


GENERATORS = {"raw_levels": gen_raw_levels, "mv3": gen_mv3}


def write_frames(path, frames):
    """One frame per line. Six decimals: the C parses exactly this text, so
    the run is reproducible whatever digits are kept, and the file stays
    small enough to commit."""
    with open(path, "w") as f:
        for row in frames:
            f.write(" ".join("%.6f" % v for v in row) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# one case
# --------------------------------------------------------------------------


def case_id(name, build):
    return "%s__%s" % (name, build)


def input_path(spec, create):
    """Absolute path of a case's input. A generated input is written only by
    record (create=True) and only if it is not there yet."""
    if not spec.startswith("gen:"):
        return os.path.join(ROOT, spec)
    what = spec[len("gen:") :]
    path = os.path.join(DATA, what + ".frames")
    if create and not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        write_frames(path, GENERATORS[what]())
    return path


def run_case(name, build, inp, channels, extra):
    """Runs the C on one case in its scratch folder. Returns (folder, the
    C's log) or raises with the C's own last lines. The C runs from the repo
    root with paths relative to it, so the settings and the log it writes
    are the same on every machine."""
    run_dir = os.path.join(RUN, case_id(name, build))
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    cfg = os.path.join(run_dir, "run.cfg")
    rel = lambda path: os.path.relpath(path, ROOT)
    with open(cfg, "w") as f:
        f.write("input = %s\n" % rel(inp))
        f.write("channels = %d\n" % channels)
        for k, v in extra.items():
            f.write("%s = %s\n" % (k, v))
        f.write("out_dir = %s\n" % rel(run_dir))
        f.write("words = %s\n" % rel(os.path.join(run_dir, "words.csv")))
    p = subprocess.run(
        [BINS[build], rel(cfg)], capture_output=True, text=True, cwd=ROOT
    )
    if p.returncode != 0:
        tail = "\n".join(p.stderr.strip().splitlines()[-5:])
        raise RuntimeError("C exit %d:\n%s" % (p.returncode, tail))
    # The whole log minus the one line that is a clock, not a result
    log = [l for l in p.stderr.splitlines(keepends=True) if not l.startswith("time ")]
    with open(os.path.join(run_dir, "stderr.txt"), "w") as f:
        f.writelines(log)
    os.remove(cfg)
    return run_dir, p.stderr


def counts(log):
    """windows seen, type 1 and type 2 epochs, from the C's summary lines
    (main.c, the 'windows  =' and 'epochs   =' lines)."""
    w = re.search(r"^windows\s*=\s*(\d+) seen", log, re.M)
    e = re.search(r"^epochs\s*=.*?(\d+) type 1.*?(\d+) type 2", log, re.M)
    return (
        int(w.group(1)) if w else -1,
        int(e.group(1)) if e else -1,
        int(e.group(2)) if e else -1,
    )


def first_difference(a_path, b_path):
    """Where two text files first differ, as one readable line: the line
    number, and for a CSV the column name and the two values."""
    with open(a_path) as fa, open(b_path) as fb:
        la, lb = fa.read().splitlines(), fb.read().splitlines()
    head = la[0].split(",") if la else []
    for i in range(max(len(la), len(lb))):
        a = la[i] if i < len(la) else "<missing>"
        b = lb[i] if i < len(lb) else "<missing>"
        if a == b:
            continue
        name = os.path.basename(a_path)
        ca, cb = a.split(","), b.split(",")
        if name.endswith(".csv") and len(ca) == len(cb) == len(head):
            j = next(j for j in range(len(ca)) if ca[j] != cb[j])
            return "%s line %d: %s %s vs %s" % (name, i + 1, head[j], ca[j], cb[j])
        return "%s line %d: %r vs %r" % (name, i + 1, a[:50], b[:50])
    return None


def compare(gold_dir, run_dir):
    """None if every file is identical, else the first difference."""
    keep = lambda d: sorted(f for f in os.listdir(d) if f != "case.json")
    g, r = keep(gold_dir), keep(run_dir)
    if g != r:
        only_g = sorted(set(g) - set(r))
        only_r = sorted(set(r) - set(g))
        return "files differ: only in golden %s, only in new run %s" % (only_g, only_r)
    for f in g:
        a, b = os.path.join(gold_dir, f), os.path.join(run_dir, f)
        with open(a, "rb") as fa, open(b, "rb") as fb:
            if fa.read() != fb.read():
                return first_difference(a, b)
    return None


# --------------------------------------------------------------------------
# the two commands
# --------------------------------------------------------------------------


def selected(names):
    if not names:
        return CASES
    out = [c for c in CASES if c[0] in names]
    unknown = set(names) - {c[0] for c in CASES}
    if unknown:
        sys.exit("unknown case(s): %s" % ", ".join(sorted(unknown)))
    return out


def check_bins(cases):
    for b in sorted({c[1] for c in cases}):
        if not os.path.exists(BINS[b]):
            sys.exit(
                "missing %s: build it first (make debug A-debug, or "
                "make all A for --release)" % BINS[b]
            )


def header(cmd):
    print(
        "golden %s -> %s   builds: %s (B), %s (A)"
        % (
            cmd,
            os.path.relpath(GOLD, ROOT),
            os.path.relpath(BINS["B"], ROOT),
            os.path.relpath(BINS["A"], ROOT),
        )
    )
    print()


def record(args):
    cases = selected(args.cases)
    check_bins(cases)
    for name, build, _, _, _ in cases:
        d = os.path.join(GOLD, case_id(name, build))
        if os.path.exists(d) and not args.force:
            sys.exit(
                "%s already exists. The golden is the photograph of the "
                "C BEFORE the change; overwrite it only on purpose, "
                "with --force" % os.path.relpath(d, ROOT)
            )
    header("record")
    print(
        "%-28s %-5s %9s %14s %7s"
        % ("case", "build", "windows", "epochs t1/t2", "files")
    )
    n_files = 0
    for name, build, spec, channels, extra in cases:
        inp = input_path(spec, create=True)
        if not os.path.exists(inp):
            sys.exit(
                "missing input %s (make data writes the tsb streams)"
                % os.path.relpath(inp, ROOT)
            )
        run_dir, log = run_case(name, build, inp, channels, extra)
        dst = os.path.join(GOLD, case_id(name, build))
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(run_dir, dst)
        with open(os.path.join(dst, "case.json"), "w") as f:
            json.dump(
                dict(
                    name=name,
                    build=build,
                    input=spec,
                    input_sha256=sha256(inp),
                    channels=channels,
                    extra=extra,
                ),
                f,
                indent=1,
            )
        win, t1, t2 = counts(log)
        files = len(os.listdir(dst)) - 1
        n_files += files
        print("%-28s %-5s %9d %8d / %-3d %7d" % (name, build, win, t1, t2, files))
    print()
    print("recorded %d cases, %d files" % (len(cases), n_files))
    return 0


def check(args):
    cases = selected(args.cases)
    check_bins(cases)
    header("check")
    print("%-28s %-5s %s" % ("case", "build", "result"))
    same = bad = 0
    for name, build, spec, channels, extra in cases:
        gold_dir = os.path.join(GOLD, case_id(name, build))
        meta_path = os.path.join(gold_dir, "case.json")
        if not os.path.exists(meta_path):
            print("%-28s %-5s NOT RECORDED  run record first" % (name, build))
            bad += 1
            continue
        meta = json.load(open(meta_path))
        inp = input_path(spec, create=False)
        if not os.path.exists(inp) or sha256(inp) != meta["input_sha256"]:
            print(
                "%-28s %-5s INPUT CHANGED  %s is not the file the golden "
                "was recorded on" % (name, build, os.path.relpath(inp, ROOT))
            )
            bad += 1
            continue
        try:
            run_dir, _ = run_case(name, build, inp, channels, extra)
        except RuntimeError as exc:
            print("%-28s %-5s C FAILED  %s" % (name, build, str(exc).splitlines()[-1]))
            bad += 1
            continue
        diff = compare(gold_dir, run_dir)
        if diff is None:
            n = len(os.listdir(gold_dir)) - 1
            print("%-28s %-5s identical (%d files)" % (name, build, n))
            same += 1
        else:
            print("%-28s %-5s DIFFERENT  %s" % (name, build, diff))
            bad += 1
    print()
    print("%d identical, %d different" % (same, bad))
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="photograph the current C")
    r.add_argument("--cases", nargs="*", default=None)
    r.add_argument("--force", action="store_true", help="overwrite an existing golden")
    c = sub.add_parser("check", help="compare the current C to the golden")
    c.add_argument("--cases", nargs="*", default=None)
    c.add_argument(
        "--release",
        action="store_true",
        help="check the -O2 builds instead of the debug ones",
    )
    args = ap.parse_args()
    if getattr(args, "release", False):
        BINS.update(RELEASE_BINS)
    return record(args) if args.cmd == "record" else check(args)


if __name__ == "__main__":
    sys.exit(main())
