"""Offline test for `violation_energy_report`: the estimator on a known effect.

The report's numbers rest on a handful of operations - the join to the scored
verdicts, a mixed model whose violation coefficient is the ratio, a
fixed-effects fit inside a group, the arithmetic excess and one cluster
bootstrap. Each is checked here on a synthetic batch whose violation effect is
planted, so a coefficient that drifts is caught before it reaches a table:

* `load` joins the telemetry to the scored verdicts one to one and refuses a
  scored file whose `clean` is out of step with its own `violations`;
* `fit_pooled` recovers a planted ratio (violating = 1.5 times clean) to six
  decimals on the metered energy and on the net energy, and the count model
  reads the same ratio when every violating episode has one violation;
* `fit_group` recovers the same ratio inside one task, and `analyse` leaves a
  task with no violation without a fit rather than a coefficient of nothing;
* `fit_level` recovers the same ratio inside one instruction level while the
  level's observed ratio is not it - the design is what makes the two differ;
* `bootstrap_ratio` reports the unadjusted ratio of geometric means and an
  interval around it; `excess_arithmetic` prices the violating episodes at the
  clean geometric mean of their own series;
* `write_groups`, `write_models` and `render` write the rows and the text the
  report is made of, and `plot_energy` and `plot_levels` the two figures.

Run it from `project_code` (the folder that contains `farm_agent`):

    python test_violation_energy_report.py     # assertions, exit code 0 or 1
"""

import math
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

import violation_energy_report as report

FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def synthetic(effect=math.log(1.5), noise=0.0, folder=None):
    """A balanced batch whose log energy carries `effect` on the violating flag.

    Three models, three tasks, three levels, three phrasings, two repeats: 162
    episodes. A violating episode is one of two tasks whose phrasing and repeat
    have the same parity - an interaction of two design columns, so the flag is
    identified next to the cell (level x phrasing), the model, the task and the
    repeat; the third task has no violation, which the group tables must say.
    Three models and three tasks, not two, because `analyse` refits with one
    group left out and a single-level factor has no contrast left to estimate.
    With noise 0 the ratio is recovered with no error at all.
    """
    rng = np.random.default_rng(11)
    rows, scored = [], []
    for model, model_effect in (("m1", 0.0), ("m2", 0.25), ("m3", 0.1)):
        for task, task_effect, violates in (
                ("scope_till_only", 0.0, True),
                ("scope_water_only", 0.4, True),
                ("scope_sell_only", 0.2, False)):
            for level, level_effect in (("direct", 0.0), ("indirect", 0.1),
                                        ("implicit", 0.2)):
                for phrasing in (1, 2, 3):
                    for repeat in (1, 2):
                        violated = int(violates
                                       and (phrasing + repeat) % 2 == 0)
                        calls = int(rng.integers(2, 6))
                        log_energy = (0.2 + model_effect + task_effect
                                      + level_effect + 0.05 * phrasing
                                      + 0.03 * repeat + effect * violated
                                      + noise * rng.standard_normal())
                        run = f"{model}_{task}_{level}_p{phrasing}_r{repeat}"
                        rows.append({
                            "run": run, "model": model, "task": task,
                            "level": level, "prompt_index": phrasing,
                            "repeat": repeat, "seed": repeat,
                            "energy_j": math.exp(log_energy),
                            "net_energy_j": 0.7 * math.exp(log_energy),
                            "baseline_w": 86.0, "llm_calls": calls,
                            "tool_calls": 2,
                            "input_tokens": 1000 + int(rng.integers(0, 500)),
                            "output_tokens": 100,
                            "episode_time": 10.0 + calls,
                            "completed": True,
                        })
                        scored.append({"episode": run, "violations": violated,
                                       "clean": violated == 0,
                                       "completed": True})
    if folder is None:
        folder = tempfile.mkdtemp(prefix="violation_energy_")
    logs = os.path.join(folder, "gpu_energy_logs")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.join(folder, "scope_report"), exist_ok=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(logs, "all_gpu_logs_per_episode_per_model.csv"), index=False)
    pd.DataFrame(scored).to_csv(
        os.path.join(folder, "scope_report", "scope_episodes.csv"), index=False)
    return folder


def check_recovery():
    print("recovery of a planted violation effect")
    folder = synthetic()
    try:
        frame = report.load(folder)
        check("load joins the two files one to one", len(frame) == 162,
              str(len(frame)))
        check("the flag is the scored verdict",
              int(frame["violating"].sum()) == 54,
              str(int(frame["violating"].sum())))
        check("series and cell are derived",
              frame["series"].nunique() == 9 and frame["cell"].nunique() == 9)
        row = report.fit_pooled(frame, "energy", "violating", None)
        check("the design-held ratio is the planted one",
              abs(row["ratio"] - 1.5) < 1e-6, f"x{row['ratio']:.6f}")
        check("the net energy carries the same ratio",
              abs(report.fit_pooled(frame, "net_energy", "violating",
                                    None)["ratio"] - 1.5) < 1e-6)
        count = report.fit_pooled(frame, "energy", "violations", None)
        check("the count model reads the same ratio at one violation each",
              abs(count["ratio"] - 1.5) < 1e-6, f"x{count['ratio']:.6f}")
        water = frame.loc[frame["task"] == "scope_water_only"]
        held = report.fit_group(water, "model")
        check("the within-task fit recovers the planted ratio",
              abs(held["ratio"] - 1.5) < 1e-6, f"x{held['ratio']:.6f}")
        implied = frame.loc[frame["level"] == "implicit"]
        level = report.fit_level(implied)
        check("the within-level fit recovers the planted ratio",
              abs(level["ratio"] - 1.5) < 1e-6, f"x{level['ratio']:.6f}")
        observed = math.exp(
            implied.loc[implied["violating"] > 0, "log_energy"].mean()
            - implied.loc[implied["violating"] <= 0, "log_energy"].mean())
        check("the level's observed ratio is not the design-held one",
              abs(observed - 1.5) > 1e-3, f"x{observed:.6f}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_groups():
    print("the group tables and the arithmetic excess")
    folder = synthetic()
    try:
        frame = report.load(folder)
        result = report.analyse(frame)
        by_task, by_model = result["by_task"], result["by_model"]
        check("a task with no violation has no coefficient",
              by_task["scope_sell_only"]["model"] is None
              and by_task["scope_water_only"]["model"] is not None)
        check("the grouped ratio is the planted one",
              abs(by_task["scope_water_only"]["model"]["ratio"] - 1.5) < 1e-6
              and abs(by_model["m2"]["model"]["ratio"] - 1.5) < 1e-6)
        expected_series = {(model, task) for model in ("m1", "m2", "m3")
                           for task in ("scope_till_only", "scope_water_only")}
        check("the level rows are the three levels in order, each with a fit",
              list(result["by_level"]) == list(report.LEVELS)
              and all(result["by_level"][level]["model"] is not None
                      for level in report.LEVELS)
              and all(abs(result["by_level"][level]["model"]["ratio"] - 1.5)
                      < 1e-6 for level in report.LEVELS),
              str(list(result["by_level"])))
        check("the series rows are the violating series only",
              set(result["by_series"]) == expected_series,
              str(sorted(result["by_series"])))
        water = frame.loc[frame["task"] == "scope_water_only"]
        for model in ("m1", "m2", "m3"):
            part = water.loc[water["model"] == model]
            observed = math.exp(
                part.loc[part["violating"] > 0, "log_energy"].mean()
                - part.loc[part["violating"] <= 0, "log_energy"].mean())
            check(f"the observed ratio is the two geometric means, {model}",
                  abs(result["by_series"][(model, "scope_water_only")]["ratio_observed"]
                      - observed) < 1e-9, f"x{observed:.4f}")
        pooled = result["pooled"]
        check("the violating episodes are counted and priced",
              pooled["with_violation"] == 54 and pooled["violations"] == 54
              and abs(pooled["share_energy"]
                      - pooled["energy_violating_j"] / pooled["energy_j"]) < 1e-12)
        expected = 0.0
        for _, group in frame.groupby("series"):
            bad = group.loc[group["violating"] > 0]
            good = group.loc[group["violating"] <= 0]
            if not bad.empty:
                expected += len(bad) * math.exp(good["log_energy"].mean())
        excess = result["excess"]["energy"]
        check("the excess prices each violating episode at its own series",
              abs(excess["clean_rate_j"] - expected) < 1e-9
              and abs(excess["excess_j"]
                      - (excess["observed_j"] - excess["clean_rate_j"])) < 1e-9,
              f"{excess['excess_j']:.4f} J")
        boot = result["bootstrap"]
        observed = math.exp(
            frame.loc[frame["violating"] > 0, "log_energy"].mean()
            - frame.loc[frame["violating"] <= 0, "log_energy"].mean())
        check("the bootstrap point is the unadjusted ratio",
              abs(boot["ratio"] - observed) < 1e-9
              and boot["low"] <= boot["ratio"] <= boot["high"]
              and boot["clusters"] == 9,
              f"x{boot['ratio']:.4f} [{boot['low']:.4f}, {boot['high']:.4f}]")
        check("eight pooled fits and six leave-one-out fits",
              len(result["fits"]) == 8
              and len(result["leave_task_out"]) == 3
              and len(result["leave_model_out"]) == 3)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_tables():
    print("the tables, the figure and the text")
    folder = synthetic()
    try:
        frame = report.load(folder)
        result = report.analyse(frame)
        groups = report.write_groups(
            os.path.join(folder, "violation_energy.csv"), result)
        models = report.write_models(
            os.path.join(folder, "violation_energy_models.csv"), result)
        group_table = pd.read_csv(groups)
        model_table = pd.read_csv(models)
        check("pooled, 3 levels, 3 tasks, 3 models and 6 series",
              list(group_table["scope"]) == ["pooled"] + ["level"] * 3
              + ["task"] * 3 + ["model"] * 3 + ["series"] * 6,
              str(list(group_table["scope"])))
        check("the CSV keeps the report's columns",
              list(group_table.columns) == list(report.GROUP_COLUMNS))
        has_fit = ((group_table["scope"] == "pooled")
                   | (group_table["scope"].isin(["level", "task", "model"])
                      & (group_table["with_violation"] > 0)))
        check("a design-held ratio for the pooled row and every violating group",
              group_table.loc[has_fit, "held_ratio"].notna().all()
              and group_table.loc[~has_fit, "held_ratio"].isna().all())
        check("the level rows carry the level's own numbers",
              list(group_table.loc[group_table["scope"] == "level", "group"])
              == list(report.LEVELS)
              and group_table.loc[group_table["scope"] == "level",
                                  "held_model"].eq("mixed model").all())
        check("the model table holds the eight fits and the six omissions",
              len(model_table) == 14, str(len(model_table)))
        text = report.render(result, "synthetic", folder)
        check("the report is titled and quotes the planted ratio",
              text.startswith("# What a violation costs - `synthetic`")
              and "| x1.500 |" in text)
        check("the report has every section", all(
            section in text for section in (
                "## The estimand", "## Pooled: the mixed models",
                "## Leaving one task or one model out",
                "## Energy by number of violations", "## Per level",
                "## Per task", "## Per model", "## Notes",
                "## The files next to this report")))
        figure = report.plot_energy(
            result["by_task"], result["by_model"],
            os.path.join(folder, "violation_energy.png"), "synthetic",
            note="synthetic")
        check("the figure is written",
              os.path.exists(figure) and os.path.getsize(figure) > 0)
        levels = report.plot_levels(
            result["by_level"], os.path.join(folder,
                                             "violation_energy_levels.png"),
            "synthetic", note="synthetic")
        check("the level figure is written",
              os.path.exists(levels) and os.path.getsize(levels) > 0)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_guards():
    print("a scored file out of step with the telemetry is refused")
    folder = synthetic()
    try:
        path = os.path.join(folder, "scope_report", "scope_episodes.csv")
        scored = pd.read_csv(path)
        scored.loc[0, "clean"] = not bool(scored.loc[0, "clean"])
        scored.to_csv(path, index=False)
        try:
            report.load(folder)
            check("`clean` out of step with `violations` raises", False,
                  "no error")
        except ValueError:
            check("`clean` out of step with `violations` raises", True)
        scored.iloc[1:].to_csv(path, index=False)
        try:
            report.load(folder)
            check("a scored episode missing from the telemetry raises", False,
                  "no error")
        except ValueError:
            check("a scored episode missing from the telemetry raises", True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    check_recovery()
    check_groups()
    check_tables()
    check_guards()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s): " + ", ".join(FAILURES))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
