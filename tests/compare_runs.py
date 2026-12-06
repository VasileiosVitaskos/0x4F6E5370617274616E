"""Two benchmark runs side by side: the main metric of every task per method, before and after, and the largest changes.

    python tests/compare_runs.py res/local_before res/local
"""

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

# per task: the metric families shown as means (one line per method) and the ones summed (must stay 0)
MEANS = {
    "task1": ["acc"],
    "task2": ["ari_pam", "ari_hc", "nmi_pam", "nmi_hc"],
    "task3a": ["vus_pr"],
    "task3b": ["vus_pr"],
    "task4": ["tlb", "read_frac"],
    "task5": ["epochs_t1", "epochs_t2", "noise_deg", "angle_med", "angle_max"],
}
SUMS = {"task1": ["viol"], "task4": ["violations", "wrong_answers"]}
TOP = 5
ANGLE = re.compile(r"^angle(\d+)_deg_t(\d+)$")


def family(metric):
    """tlb_t07 -> tlb: one family over all checkpoints."""
    return re.sub(r"_t\d+$", "", metric)


def read(root):
    """{(task, dataset, config, method, form, metric): value} of every results*.csv under root, and the error rows per task."""
    vals, errors, angles = {}, defaultdict(int), defaultdict(list)
    for path in glob.glob(os.path.join(root, "**", "results*.csv"), recursive=True):
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["error"]:
                    errors[r["task"]] += 1
                    continue
                if r["value"] == "":
                    continue
                m = ANGLE.match(r["metric"])
                if (
                    m
                ):  # the W principal angles of one checkpoint become its median and its largest
                    angles[
                        (
                            r["task"],
                            r["dataset"],
                            r["config"],
                            r["method"],
                            r["form"],
                            m.group(2),
                        )
                    ].append(float(r["value"]))
                    continue
                vals[
                    (
                        r["task"],
                        r["dataset"],
                        r["config"],
                        r["method"],
                        r["form"],
                        r["metric"],
                    )
                ] = float(r["value"])
    for (task, ds, cfg, method, form, t), a in angles.items():
        vals[(task, ds, cfg, method, form, "angle_med_t" + t)] = float(np.median(a))
        vals[(task, ds, cfg, method, form, "angle_max_t" + t)] = max(a)
    return vals, errors


def label(method, form):
    return method if form in ("-", "") else "%s %s" % (method, form)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before")
    ap.add_argument("after")
    args = ap.parse_args()
    b, eb = read(args.before)
    a, ea = read(args.after)
    both = sorted(set(b) & set(a))
    print(
        "compare  before %s   after %s   rows matched %d, only before %d, only after %d"
        % (
            args.before,
            args.after,
            len(both),
            len(set(b) - set(a)),
            len(set(a) - set(b)),
        )
    )
    moved = defaultdict(bool)  # method -> did any of its values change
    for task in sorted({k[0] for k in both}):
        keys = [k for k in both if k[0] == task]
        for k in keys:
            moved[label(k[3], k[4])] |= not np.isclose(
                b[k], a[k], rtol=1e-9, atol=1e-12
            )
        for fam in MEANS.get(task, []):
            groups = defaultdict(list)
            for k in keys:
                if family(k[5]) == fam:
                    groups[label(k[3], k[4])].append(k)
            if not groups:
                continue
            print(
                "\n%-7s%-26s %9s %9s %9s   changed"
                % (task, fam, "before", "after", "diff")
            )
            for m in sorted(groups):
                ks = groups[m]
                x, y = np.mean([b[k] for k in ks]), np.mean([a[k] for k in ks])
                n = sum(not np.isclose(b[k], a[k], rtol=1e-9, atol=1e-12) for k in ks)
                print(
                    "  %-31s %9.4f %9.4f %+9.4f   %d of %d"
                    % (m, x, y, y - x, n, len(ks))
                )
        for fam in SUMS.get(task, []):
            ks = [k for k in keys if family(k[5]) == fam]
            if ks:
                print(
                    "  %-31s %9g %9g"
                    % (fam, sum(b[k] for k in ks), sum(a[k] for k in ks))
                )
        print("  %-31s %9d %9d" % ("error rows", eb.get(task, 0), ea.get(task, 0)))
        main_keys = [k for k in keys if family(k[5]) in MEANS.get(task, [])]
        top = sorted(main_keys, key=lambda k: -abs(a[k] - b[k]))[:TOP]
        top = [k for k in top if not np.isclose(b[k], a[k], rtol=1e-9, atol=1e-12)]
        for i, k in enumerate(top):
            print(
                "  %-16s %s  %s %s  %.3f -> %.3f"
                % (
                    "largest changes" if i == 0 else "",
                    k[1][:40],
                    label(k[3], k[4]),
                    k[5],
                    b[k],
                    a[k],
                )
            )
    print(
        "\nunchanged everywhere: %s"
        % ", ".join(sorted(m for m, v in moved.items() if not v))
    )
    print(
        "changed somewhere:    %s" % ", ".join(sorted(m for m, v in moved.items() if v))
    )


if __name__ == "__main__":
    main()
