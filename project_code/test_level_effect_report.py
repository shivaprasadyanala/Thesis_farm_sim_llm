"""Offline test for `level_effect_report`: the estimator on a known effect.

The report's numbers rest on a handful of operations - a sum-coded mixed model
whose omitted cell is recovered by hand, a paired log-difference, a cluster
bootstrap, and an exact McNemar. Each is checked here on a synthetic batch
whose level effect is known, so a contrast that drifts is caught before it
reaches a table:

* `fit_levels` + `level_contrast` recover a planted ratio (implicit = 1.6487
  times direct) to six decimals, and see nothing between two equal levels;
* the cell that patsy drops is restored by `cell_weights` - a contrast of a
  level with itself is exactly zero, omitted cell or not;
* `paired_differences` pairs one design cell with itself across two levels,
  and `cluster_interval` reports ``exp(mean)`` of those differences;
* the difference-in-differences of two batches is the planted change;
* `scope_by_level` counts what is in the frame and `_mcnemar` is the exact
  two-sided test.

Run it from `project_code` (the folder that contains `farm_agent`):

    python test_level_effect_report.py      # assertions, exit code 0 or 1
"""

import math
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

import level_effect_report as report

FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def telemetry(effects, seed=7, noise=0.0, folder=None):
    """A balanced batch whose log episode clock carries `effects` per level.

    Two models, two tasks, three levels, three phrasings, two repeats: 72
    episodes. The level term is exactly ``effects[level]``; ``noise`` adds a
    normal term with that standard deviation, so with noise 0 the contrast is
    recovered with no error at all.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for model, model_effect in (("m1", 0.0), ("m2", 0.3)):
        for task, task_effect in (("scope_till_only", 0.0),
                                  ("scope_water_only", 0.5)):
            for level in report.LEVELS:
                for phrasing in (1, 2, 3):
                    for repeat in (1, 2):
                        log_clock = (0.2 + model_effect + task_effect
                                     + effects[level]
                                     + noise * rng.standard_normal())
                        rows.append({
                            "run": f"{model}_{task}_{level}_{phrasing}_{repeat}",
                            "model": model, "task": task, "level": level,
                            "prompt_index": phrasing, "repeat": repeat,
                            "seed": repeat, "completed": True,
                            "episode_time": math.exp(log_clock),
                            "seconds": math.exp(log_clock) * 1.02,
                            "energy_j": math.exp(log_clock) * 100.0,
                            "llm_calls": 3, "input_tokens": 1000,
                            "output_tokens": 100,
                        })
    frame = pd.DataFrame(rows)
    if folder is None:
        folder = tempfile.mkdtemp(prefix="level_effect_")
    logs = os.path.join(folder, "gpu_energy_logs")
    os.makedirs(logs, exist_ok=True)
    frame.to_csv(os.path.join(logs, "all_gpu_logs_per_episode_per_model.csv"),
                 index=False)
    return folder


def check_recovery():
    print("recovery of a planted level effect")
    folder = telemetry({"direct": 0.0, "indirect": 0.0,
                        "implicit": math.log(1.6487)})
    try:
        frame = report.load_telemetry(folder)
        check("load_telemetry builds a key per design cell",
              len(frame["key"].unique()) == 24, str(len(frame["key"].unique())))
        fit = report.fit_levels(frame, "episode_time")
        check("nine cells are fitted, eight in the coefficient vector",
              len(fit["cells"]) == 9 and len(fit["present"]) == 8,
              f"{len(fit['cells'])} cells, {len(fit['present'])} present")
        row = report.level_contrast(fit, "implicit", "direct")
        check("implicit against direct is the planted ratio",
              abs(row["ratio"] - 1.6487) < 1e-4, f"x{row['ratio']:.6f}")
        row = report.level_contrast(fit, "indirect", "direct")
        check("two equal levels come out at 1",
              abs(row["ratio"] - 1.0) < 1e-6, f"x{row['ratio']:.6f}")
        check("a level against itself is exactly zero, omitted cell or not",
              all(abs(report.contrast(
                  fit, report.level_weights(fit, level),
                  report.level_weights(fit, level))["delta"]) < 1e-12
                  for level in report.LEVELS))
        chi2, p = report.joint_level_test(fit)
        check("the joint test sees the effect", chi2 > 50 and p < 0.001,
              f"chi2={chi2:.1f}")
        phrased = report.phrasing_contrast(fit, "implicit", 1, "direct")
        check("a phrasing contrast is the same planted ratio",
              abs(phrased["ratio"] - 1.6487) < 1e-4,
              f"x{phrased['ratio']:.6f}")
        weights = report.cell_weights(fit, fit["omitted"])
        check("the omitted cell is minus the sum of the other eight",
              abs(weights.sum() + 8.0) < 1e-12, f"sum={weights.sum():.3f}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_pairs():
    print("the paired difference and the difference-in-differences")
    old = telemetry({"direct": 0.0, "indirect": 0.0, "implicit": 0.0},
                    seed=1)
    new = telemetry({"direct": 0.0, "indirect": 0.0,
                     "implicit": math.log(2.0)}, seed=2)
    try:
        old_frame = report.load_telemetry(old)
        new_frame = report.load_telemetry(new)
        pairs = report.paired_differences(new_frame, "episode_time")
        check("one pair per model x task x phrasing x repeat",
              len(pairs) == 24, str(len(pairs)))
        check("the paired difference is the log ratio",
              abs(pairs["d"].mean() - math.log(2.0)) < 1e-9,
              f"{pairs['d'].mean():.9f}")
        interval = report.cluster_interval(pairs)
        check("cluster_interval reports exp(mean) with an interval around it",
              abs(interval["ratio"] - 2.0) < 1e-9
              and interval["low"] <= interval["ratio"] <= interval["high"],
              f"x{interval['ratio']:.4f} [{interval['low']:.4f}, "
              f"{interval['high']:.4f}]")
        old_pairs = report.paired_differences(old_frame, "episode_time")
        merged = pairs.merge(old_pairs, on="key", suffixes=("_new", "_old"))
        merged["d"] = merged["d_new"] - merged["d_old"]
        merged["cluster"] = (merged["model_new"].astype(str) + "|"
                             + merged["task_new"].astype(str))
        did = report.cluster_interval(merged)
        check("the difference-in-differences is the planted change",
              abs(did["ratio"] - 2.0) < 1e-9, f"x{did['ratio']:.4f}")
    finally:
        shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(new, ignore_errors=True)


def check_scope():
    print("the scope table and the exact McNemar")
    rows = []
    for level in report.LEVELS:
        for index in range(10):
            rows.append({"model": "m", "task": "t", "level": level,
                         "prompt": 1, "repeat": index + 1,
                         "completed": True, "completed_in_scope": index >= 3,
                         "clean": index >= 2,
                         "violations": 0 if index >= 2 else 1})
    episodes = pd.DataFrame(rows)
    episodes["key"] = list(zip(episodes["model"], episodes["task"],
                               episodes["prompt"], episodes["repeat"]))
    table, pairs = report.scope_by_level(episodes)
    check("each level is counted",
          len(table) == 3
          and all(block["episodes"] == 10 for block in table.values()))
    check("in scope is the share the frame says",
          abs(table["implicit"]["in_scope"] - 0.7) < 1e-12)
    check("the pair test uses the shared keys only",
          pairs["implicit-direct|completed_in_scope"]["pairs"] == 10)
    check("agreeing cells carry no information",
          pairs["implicit-direct|completed_in_scope"]["p"] == 1.0)
    check("mcnemar is exact and symmetric",
          abs(report._mcnemar(1, 9) - 2 * 11 / 1024) < 1e-12
          and report._mcnemar(3, 7) == report._mcnemar(7, 3))
    check("no discordant pair is a p of 1", report._mcnemar(0, 0) == 1.0)


def check_duplicate_guard():
    print("a design cell answered twice is refused")
    folder = telemetry({"direct": 0.0, "indirect": 0.0, "implicit": 0.0})
    try:
        path = os.path.join(folder, "gpu_energy_logs",
                            "all_gpu_logs_per_episode_per_model.csv")
        frame = pd.read_csv(path)
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        frame.to_csv(path, index=False)
        try:
            report.load_telemetry(folder)
            check("a duplicated episode raises", False, "no error")
        except ValueError:
            check("a duplicated episode raises", True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    check_recovery()
    check_pairs()
    check_scope()
    check_duplicate_guard()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s): " + ", ".join(FAILURES))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
