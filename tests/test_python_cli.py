#!/usr/bin/env python3
"""Python against the CLI: the same cases as the golden, through the library.

For every golden case the Python binding (onlinespartan.py) runs the stream
four ways, and each must give back what the CLI wrote, exactly:

    push       Stream.push, one window per call
    encode     encode(), the whole stream inside the C
    save       Representation.save: the files, byte for byte (settings.cfg
               by its algorithm keys, its file paths differ)
    load       load() of the golden folder: the same numbers encode gave

What is compared:

    words      every letter of every window, and the window it belongs to
    epochs     every line of epochs.csv, formatted as main.c formats it
    dict_n     ev, bits, alphabet and every cut point, as numbers (==)
    basis_n    every entry of every basis, as numbers (==)
    settings   every algorithm setting the C resolved (file keys left out)

The golden files were written with %.17g, which reads back as the very same
double, so == is the right test: a difference in the last bit is a
difference.

    python3 tests/test_python_cli.py
    python3 tests/test_python_cli.py --cases tsb_drift raw_levels
"""

import argparse
import csv
import json
import os
import sys
import sys as _sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_sys.path.insert(0, ROOT)
_sys.path.insert(0, HERE)
import golden  # noqa: E402  the cases and where their inputs live

import onlinespartan as osp  # noqa: E402

REBASE = {"B": "pca", "A": "oja"}
DBL_MAX = sys.float_info.max


def read_frames(path, d):
    """The data file as (n_frames, d). float() and the C's strtod both round
    the decimal text correctly, so the numbers are the C's numbers."""
    with open(path) as f:
        return np.array(f.read().split(), dtype=np.float64).reshape(-1, d)


def windows(path, d, m_time, stride):
    """The windows stream.c hands out: frames of d numbers, one per line,
    cut every stride frames, each window Mode-1 unfolded (channel c at
    [c*m_time, (c+1)*m_time)). float() and the C's strtod both round the
    decimal text correctly, so the numbers are the C's numbers."""
    with open(path) as f:
        flat = np.array(f.read().split(), dtype=np.float64)
    frames = flat.reshape(-1, d)
    n_win = 0 if len(frames) < m_time else 1 + (len(frames) - m_time) // stride
    return np.stack(
        [frames[w * stride : w * stride + m_time].T.reshape(-1) for w in range(n_win)]
    )


def epoch_line(e):
    # main.c, record_epoch: "%ld,%ld,%.9f,%.9f,%.6f,%d\n"
    return "%d,%d,%.9f,%.9f,%.6f,%d" % (
        e["number"],
        e["first_window"],
        e["theta"],
        e["staleness"],
        e["score"],
        e["type"],
    )


def as_text(rep):
    """A Representation in the shape run_python returns."""
    words = [
        ",".join([str(int(i))] + [str(int(v)) for v in w] + ["%.17g" % r])
        for i, w, r in zip(rep.window, rep.words, rep.r)
    ]
    epochs = [epoch_line(e) for e in rep.epochs]
    saved = {e["number"]: (e, e["basis"]) for e in rep.epochs}
    return words, epochs, saved, rep.settings


def run_python(case_dir, meta):
    """Runs the stream in Python on one case, one window per call. Returns
    (words rows as text, epochs lines as text, {n: (dictionary, basis)},
    settings dict, seconds spent pushing)."""
    settings = dict(channels=meta["channels"], **meta["extra"])
    words, epochs, saved = [], [], {}
    with osp.Stream(settings, rebase=REBASE[meta["build"]]) as s:
        res = s.settings()
        inp = golden.input_path(meta["input"], create=False)
        W = windows(inp, int(res["channels"]), int(res["window"]), int(res["stride"]))
        t0 = time.perf_counter()
        for i, x in enumerate(W):
            word, r, epoch = s.push(x)
            if epoch is not None:
                epochs.append(epoch_line(epoch))
                saved[epoch["number"]] = (s.dictionary(), s.basis())
            if word is not None:
                words.append(
                    ",".join([str(i)] + [str(int(v)) for v in word] + ["%.17g" % r])
                )
        sec = time.perf_counter() - t0
    return words, epochs, saved, res, sec


def run_encode(meta):
    """The same case through encode(). Returns (Representation, seconds)."""
    settings = dict(meta["extra"])
    frames = read_frames(
        golden.input_path(meta["input"], create=False), meta["channels"]
    )
    t0 = time.perf_counter()
    rep = osp.encode(frames, settings, rebase=REBASE[meta["build"]])
    return rep, time.perf_counter() - t0


def compare_saved(case_dir, rep):
    """rep.save into a temporary folder, every file against the golden byte
    for byte; settings.cfg by its algorithm keys."""
    with tempfile.TemporaryDirectory() as tmp:
        rep.save(tmp)
        names = sorted(os.listdir(tmp))
        for f in names:
            if f == "settings.cfg":
                continue
            a = open(os.path.join(case_dir, f), "rb").read()
            b = open(os.path.join(tmp, f), "rb").read()
            if a != b:
                return "save: %s differs from the CLI's" % f
        g = {f for f in os.listdir(case_dir) if f not in ("case.json", "stderr.txt")}
        if g != set(names):
            return "save: files %s vs %s" % (sorted(g), names)
    return None


def read_lines(path, skip_header=True):
    with open(path) as f:
        lines = f.read().splitlines()
    return lines[1:] if skip_header else lines


def check_dictionary(path, dic):
    """dict_n.csv against the Python dictionary, as numbers."""
    rows = list(csv.DictReader(open(path)))
    for j, r in enumerate(rows):
        a = int(r["alphabet"])
        if (
            int(r["bits"]) != dic["bits"][j]
            or a != dic["alphabet"][j]
            or float(r["ev"]) != dic["ev"][j]
        ):
            return "%s position %d: ev/bits/alphabet" % (os.path.basename(path), j)
        for b in range(a):
            cell = r["bkpt%d" % b]
            want = DBL_MAX if cell == "inf" else float(cell)
            if dic["bkpt"][j, b] != want:
                return "%s position %d bkpt%d: %r vs %r" % (
                    os.path.basename(path),
                    j,
                    b,
                    cell,
                    dic["bkpt"][j, b],
                )
    return None


def check_basis(path, basis):
    with open(path) as f:
        next(f)
        gold = np.array([[float(v) for v in line.split(",")[1:]] for line in f])
    if gold.shape != basis.shape:
        return "%s: shape %s vs %s" % (os.path.basename(path), gold.shape, basis.shape)
    bad = np.argwhere(gold != basis)
    if len(bad):
        i, j = bad[0]
        return "%s row %d v%d: %r vs %r" % (
            os.path.basename(path),
            i,
            j,
            gold[i, j],
            basis[i, j],
        )
    return None


def compare(case_dir, words, epochs, saved, res):
    gw = read_lines(os.path.join(case_dir, "words.csv"))
    if gw != words:
        i = next(
            (i for i in range(min(len(gw), len(words))) if gw[i] != words[i]),
            min(len(gw), len(words)),
        )
        return "words line %d: %r vs %r" % (
            i + 2,
            gw[i] if i < len(gw) else "<missing>",
            words[i] if i < len(words) else "<missing>",
        )
    ge = read_lines(os.path.join(case_dir, "epochs.csv"))
    if ge != epochs:
        return "epochs.csv: %r vs %r" % (ge, epochs)
    for n, (dic, basis) in sorted(saved.items()):
        diff = check_dictionary(
            os.path.join(case_dir, "dict_%d.csv" % n), dic
        ) or check_basis(os.path.join(case_dir, "basis_%d.csv" % n), basis)
        if diff:
            return diff
    gs = {
        k: v
        for k, v in osp.parse_settings(
            open(os.path.join(case_dir, "settings.cfg")).read()
        ).items()
        if k not in osp.FILE_KEYS
    }
    if gs != res:
        keys = sorted(k for k in set(gs) | set(res) if gs.get(k) != res.get(k))
        return "settings differ on %s" % ", ".join(keys)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()
    cases = golden.selected(args.cases)

    print(
        "python vs cli -> %s   libraries: %s (B), %s (A)"
        % (
            os.path.relpath(golden.GOLD, ROOT),
            os.path.relpath(osp.LIBS["pca"], ROOT),
            os.path.relpath(osp.LIBS["oja"], ROOT),
        )
    )
    print()
    print("%-28s %-5s %s" % ("case", "build", "result"))
    same = bad = 0
    t_push = t_enc = 0.0
    n_windows = 0
    for name, build, _, _, _ in cases:
        case_dir = os.path.join(golden.GOLD, golden.case_id(name, build))
        meta = json.load(open(os.path.join(case_dir, "case.json")))
        words, epochs, saved, res, sec = run_python(case_dir, meta)
        t_push += sec
        diff = compare(case_dir, words, epochs, saved, res)
        if diff:
            diff = "push: " + diff
        if diff is None:
            rep, sec = run_encode(meta)
            t_enc += sec
            n_windows += int(rep.window[-1]) + 1 if len(rep.window) else 0
            d = compare(case_dir, *as_text(rep))
            diff = ("encode: " + d) if d else compare_saved(case_dir, rep)
        if diff is None:
            back = osp.load(case_dir)
            d = compare(case_dir, *as_text(back))
            diff = ("load: " + d) if d else None
        if diff is None:
            print(
                "%-28s %-5s identical (%d words, %d epochs; push, encode, "
                "save, load)" % (name, build, len(words), len(epochs))
            )
            same += 1
        else:
            print("%-28s %-5s DIFFERENT  %s" % (name, build, diff))
            bad += 1
    print()
    print("%d identical, %d different" % (same, bad))
    if t_enc > 0:
        print(
            "windows through the C: push %.0f/s, encode %.0f/s (%.1fx)"
            % (n_windows / t_push, n_windows / t_enc, t_push / t_enc)
        )
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
