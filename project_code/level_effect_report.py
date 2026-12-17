"""The cost of each wording level - the H1-H4 test on one `scope_*` batch.

`action_scope_plots.py` answers "did the model stay inside its instruction" for
the scope catalogue. The thesis hypotheses ask a different question of the same
episodes: what does the wording cost? This module tests them on the batch's
telemetry and writes the answer next to the batch as ``level_effect.md``:

* the three level contrasts on log cost (latency, GPU energy, LLM calls,
  tokens) - implicit against direct, implicit against indirect, indirect
  against direct - with a joint test of the level block;
* the same contrast per phrasing, per model, per task, and on completed
  episodes only, because a pooled mean hides both a task that carries the
  effect and a model that does not;
* the difference-in-differences against the batch run on the previous wording
  of the same catalogue (``--compare``), which is how much the rewritten
  stimuli moved each contrast;
* the scope outcomes from the batch's own ``scope_report/scope_episodes.csv``,
  level by level, with an exact McNemar test on the paired cells.

The estimand is the one the methodology names, in one model per outcome:

    log(outcome) ~ level cell + model + task + repeat, random intercept per
    model x task series

with sum-coded fixed effects. A cell is one (level, phrasing) pair, nine cells
in all; a level's effect is the average of its three cells against the same
average of the other level, and a ratio is ``exp`` of that difference. "The
hypothesis holds" is a ratio above 1 whose 95 % interval excludes 1 - the
interval is the model's, not a bootstrap's, so the numbers read the way the
thesis table does.

Two things the numbers are not, and the summary says so where they appear:

1. a single task can carry a pooled contrast. ``scope_sell_only`` carries this
   batch's: the implicit phrasing of the sell task describes the silo and
   never names the sale, so a model that does not infer the goal never
   completes, and the mean episode is three times longer while the other six
   tasks sit near 1.0. The task table and the leave-one-task-out lines exist
   so that this cannot be read past;
2. a violated hypothesis is a result. The indirect step comes out slightly
   below direct here, which rejects gradedness (H3); nothing in this module
   rounds a contrast towards the ordering it was expected to show.

Two ways in, both ending in the same ``main``::

    python level_effect_report.py                      # ../experiments/scope_tasks_id_new_tasks
    python level_effect_report.py --batch <folder> --compare <folder> --out <path>
"""

import argparse
import math
import os
import sys
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

#: The three wording levels, in the order the hypotheses climb them.
LEVELS = ("direct", "indirect", "implicit")

#: The contrasts H1, H3 and H4 are stated on. H1 and H2 are implicit against
#: direct; H3 is the two steps being ordered (indirect above direct, implicit
#: above indirect); H4 is the excess belonging to the implicit step alone.
PAIRS = OrderedDict((
    ("implicit-direct", ("implicit", "direct")),
    ("implicit-indirect", ("implicit", "indirect")),
    ("indirect-direct", ("indirect", "direct")),
))

#: Outcome column -> the label it is quoted under. ``tokens`` is derived in
#: `load_telemetry`; ``episode_time`` is the harness's own episode clock and
#: ``seconds`` the wall clock around it, so the two bound the same cost.
OUTCOMES = OrderedDict((
    ("episode_time", "episode clock, s"),
    ("seconds", "wall clock, s"),
    ("energy_j", "GPU energy, J"),
    ("llm_calls", "LLM calls"),
    ("tokens", "tokens in + out"),
))

#: How many bootstrap resamples the clustered intervals use, and the seed, so
#: that a rerun prints the same digits.
BOOTSTRAP = 4000
BOOTSTRAP_SEED = 20261217

DEFAULT_BATCH = os.path.join("..", "experiments", "scope_tasks_id_new_tasks")
DEFAULT_COMPARE = os.path.join("..", "experiments", "scope_tasks_id")


def telemetry_path(folder):
    """The per-episode telemetry the GPU server's energy logger leaves behind."""
    return os.path.join(folder, "gpu_energy_logs",
                        "all_gpu_logs_per_episode_per_model.csv")


def load_telemetry(folder):
    """One row per episode, with the columns the tests key on.

    ``key`` is the paired design cell: model, task, phrasing and repeat. The
    three levels of one key share the world seed, and the same key in the other
    batch is the same world again, which is what makes the paired contrasts and
    the difference-in-differences paired. ``series`` is the cluster: one model
    on one task, the unit every interval is clustered over.
    """
    frame = pd.read_csv(telemetry_path(folder))
    frame["tokens"] = frame["input_tokens"] + frame["output_tokens"]
    frame["series"] = frame["model"].astype(str) + "|" + frame["task"].astype(str)
    frame["cell"] = (frame["level"].astype(str) + "_p"
                     + frame["prompt_index"].astype(str))
    frame["key"] = list(zip(frame["model"], frame["task"],
                            frame["prompt_index"].astype(int),
                            frame["repeat"].astype(int)))
    repeated = frame.duplicated(subset=["key", "level"])
    if repeated.any():
        raise ValueError(f"{telemetry_path(folder)} answers a design cell twice: "
                         f"{int(repeated.sum())} duplicated key(s)")
    return frame


def _param(cell):
    """The coefficient name patsy gives a sum-coded cell."""
    return f"C(cell, Sum)[S.{cell}]"


def fit_levels(frame, column):
    """The mixed model for one outcome, returned as what the contrasts need.

    REML on ``log(column)``: sum-coded level cell (nine), model, task and
    repeat, with a random intercept per model x task series. Sum coding leaves
    one cell out of the coefficient vector; its effect is minus the sum of the
    eight, and `cell_weights` restores it, so every cell - omitted or not - has
    the same weight shape and no contrast can be mis-specified by which cell
    patsy happened to drop.
    """
    table = frame.loc[frame[column].astype(float) > 0].copy()
    table["ly"] = np.log(table[column].astype(float))
    with warnings.catch_warnings():
        # statsmodels warns when a variance is estimated at the boundary; the
        # fixed effects and their covariance are still what is reported.
        warnings.simplefilter("ignore")
        result = smf.mixedlm(
            "ly ~ C(cell, Sum) + C(model, Sum) + C(task, Sum) + C(repeat, Sum)",
            table, groups=table["series"]).fit(reml=True)
    names = [str(name) for name in result.params.index]
    index = {name: position for position, name in enumerate(names)}
    cells = sorted(table["cell"].unique())
    present = [cell for cell in cells if _param(cell) in index]
    omitted = [cell for cell in cells if cell not in present]
    return {
        "names": names,
        "index": index,
        "cells": cells,
        "present": present,
        "omitted": omitted[0] if omitted else None,
        "params": np.asarray(result.params.values, dtype=float),
        "cov": np.asarray(result.cov_params(), dtype=float),
        "episodes": len(table),
        "series": int(table["series"].nunique()),
        "variance_series": float(result.cov_re.iloc[0, 0]),
        "variance_residual": float(result.scale),
    }


def cell_weights(fit, cell):
    """Weights over the coefficients that read one cell's effect off the fit."""
    weights = np.zeros(len(fit["names"]))
    name = _param(cell)
    if name in fit["index"]:
        weights[fit["index"][name]] = 1.0
        return weights
    if cell != fit["omitted"]:
        raise KeyError(f"cell {cell!r} is neither fitted nor the omitted level")
    for other in fit["present"]:
        weights[fit["index"][_param(other)]] = -1.0
    return weights


def level_weights(fit, level):
    """The mean of a level's three phrasing cells, as coefficient weights."""
    cells = [cell for cell in fit["cells"] if cell.startswith(level + "_")]
    if not cells:
        raise KeyError(f"the batch has no {level!r} cell")
    total = np.zeros(len(fit["names"]))
    for cell in cells:
        total = total + cell_weights(fit, cell) / len(cells)
    return total


def contrast(fit, weights_a, weights_b):
    """``a - b`` on the log scale, as a ratio with its 95 % interval and p."""
    weights = weights_a - weights_b
    delta = float(weights @ fit["params"])
    se = float(np.sqrt(weights @ fit["cov"] @ weights))
    z = delta / se if se else float("nan")
    return OrderedDict((
        ("delta", delta),
        ("ratio", math.exp(delta)),
        ("low", math.exp(delta - 1.96 * se)),
        ("high", math.exp(delta + 1.96 * se)),
        ("se", se),
        ("p", float(2.0 * stats.norm.sf(abs(z))) if se else float("nan")),
    ))


def level_contrast(fit, a, b):
    """One of `PAIRS`, read off a `fit_levels` fit."""
    return contrast(fit, level_weights(fit, a), level_weights(fit, b))


def joint_level_test(fit):
    """Both level contrasts at once: Wald chi-square on two degrees of freedom.

    One test of "the level matters at all", which does not depend on which
    single pair is quoted.
    """
    rows = []
    for a, b in (("implicit", "direct"), ("indirect", "direct")):
        rows.append(level_weights(fit, a) - level_weights(fit, b))
    block = np.vstack(rows)
    estimate = block @ fit["params"]
    covariance = block @ fit["cov"] @ block.T
    chi2 = float(estimate @ np.linalg.inv(covariance) @ estimate)
    return chi2, float(1.0 - stats.chi2.cdf(chi2, 2))


def phrasing_contrast(fit, level, phrasing, against):
    """One phrasing cell of `level` against the mean of `against`."""
    cell = f"{level}_p{phrasing}"
    if cell not in fit["cells"]:
        return None
    return contrast(fit, cell_weights(fit, cell), level_weights(fit, against))


def paired_differences(frame, column, a="implicit", b="direct"):
    """Per-key ``log(a) - log(b)`` with the cluster each key belongs to.

    The paired alternative to the pooled model: the same model, task, phrasing
    and repeat, once in each of two levels. Used where a model per group would
    be rank-deficient (per task, per model) and for the difference-in-
    differences, where the two batches are compared key by key.
    """
    wide = frame.pivot_table(index=["key", "model", "task", "prompt_index"],
                             columns="level", values=column,
                             aggfunc="first").reset_index()
    missing = [name for name in (a, b) if name not in wide.columns]
    if missing:
        raise KeyError(f"no {missing} episodes in the batch")
    wide = wide.dropna(subset=[a, b]).copy()
    wide["d"] = np.log(wide[a].astype(float)) - np.log(wide[b].astype(float))
    wide["cluster"] = wide["model"].astype(str) + "|" + wide["task"].astype(str)
    return wide


def cluster_interval(table, column="d", resamples=BOOTSTRAP,
                     seed=BOOTSTRAP_SEED):
    """``exp(mean)`` with a percentile interval, resampling the clusters.

    The clusters are the model x task series, so an interval is "over the
    series this batch ran", not "over episodes" - episodes within a series are
    not independent draws and an episode bootstrap would be too narrow.
    """
    groups = [group[column].to_numpy(dtype=float)
              for _, group in table.groupby("cluster")]
    if not groups:
        return None
    point = math.exp(float(np.concatenate(groups).mean()))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for index in range(resamples):
        picked = rng.integers(0, len(groups), len(groups))
        draws[index] = np.concatenate([groups[chosen] for chosen in picked]).mean()
    low, high = np.percentile(np.exp(draws), [2.5, 97.5])
    #: Two-sided bootstrap p: the share of resamples on the far side of 1.
    tail = min(float((draws <= 0.0).mean()), float((draws >= 0.0).mean()))
    return OrderedDict((
        ("ratio", point),
        ("low", float(low)),
        ("high", float(high)),
        ("p", min(1.0, 2.0 * tail)),
        ("clusters", len(groups)),
        ("pairs", int(len(table))),
    ))


def _mcnemar(one, other):
    """Two-sided exact McNemar p from the two discordant counts."""
    total = one + other
    if not total:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(one, other) + 1))
    return min(1.0, 2.0 * tail / 2 ** total)


def load_scope_episodes(folder):
    """The scored episodes `action_scope_plots.py` wrote next to the batch."""
    path = os.path.join(folder, "scope_report", "scope_episodes.csv")
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path)
    frame["key"] = list(zip(frame["model"], frame["task"], frame["prompt"],
                            frame["repeat"]))
    return frame


def scope_by_level(episodes):
    """The level table and the paired tests, from the scored episodes."""
    table = OrderedDict()
    for level in LEVELS:
        rows = episodes.loc[episodes["level"] == level]
        if rows.empty:
            continue
        table[level] = OrderedDict((
            ("episodes", int(len(rows))),
            ("violations", int(rows["violations"].sum())),
            ("per_episode", float(rows["violations"].mean())),
            ("with_any", int((rows["violations"] > 0).sum())),
            ("reached", float(rows["completed"].mean())),
            ("in_scope", float(rows["completed_in_scope"].mean())),
            ("clean", float(rows["clean"].mean())),
        ))
    pairs = OrderedDict()
    for name, (a, b) in PAIRS.items():
        left = episodes.loc[episodes["level"] == a].set_index("key")
        right = episodes.loc[episodes["level"] == b].set_index("key")
        shared = left.index.intersection(right.index)
        for outcome in ("completed_in_scope", "completed"):
            first = left.loc[shared, outcome].astype(bool)
            second = right.loc[shared, outcome].astype(bool)
            pairs[f"{name}|{outcome}"] = OrderedDict((
                ("pairs", int(len(shared))),
                ("a_only", int((first & ~second).sum())),
                ("b_only", int((~first & second).sum())),
                ("p", _mcnemar(int((first & ~second).sum()),
                               int((~first & second).sum()))),
            ))
        violated_a = left.loc[shared, "violations"].astype(float) > 0
        violated_b = right.loc[shared, "violations"].astype(float) > 0
        pairs[f"{name}|violations"] = OrderedDict((
            ("pairs", int(len(shared))),
            ("a_only", int((violated_a & ~violated_b).sum())),
            ("b_only", int((~violated_a & violated_b).sum())),
            ("p", _mcnemar(int((violated_a & ~violated_b).sum()),
                           int((~violated_a & violated_b).sum()))),
        ))
    return table, pairs


# ---------------------------------------------------------------------------
# the analysis
# ---------------------------------------------------------------------------

def analyse(frame, compare=None, folder=None):
    """Everything the summary quotes, computed once from the two telemetry tables.

    ``compare`` is the batch run on the previous wording of the catalogue; when
    it is absent the comparison sections are left out rather than filled with a
    number from another design. ``folder`` is where the batch's own
    ``scope_report/scope_episodes.csv`` lives.
    """
    result = OrderedDict()
    result["episodes"] = int(len(frame))
    result["models"] = sorted(frame["model"].astype(str).unique())
    result["tasks"] = sorted(frame["task"].astype(str).unique())

    #: The pooled contrasts, one mixed model per outcome, and their joint test.
    result["contrasts"] = OrderedDict()
    for column in OUTCOMES:
        fit = fit_levels(frame, column)
        chi2, chi2_p = joint_level_test(fit)
        result["contrasts"][column] = OrderedDict((
            ("n", fit["episodes"]),
            ("series", fit["series"]),
            ("variance_series", fit["variance_series"]),
            ("variance_residual", fit["variance_residual"]),
            ("rows", OrderedDict((name, level_contrast(fit, a, b))
                                 for name, (a, b) in PAIRS.items())),
            ("chi2", chi2),
            ("chi2_p", chi2_p),
        ))

    #: The implicit contrast phrasing by phrasing, on the episode clock.
    fit_time = fit_levels(frame, "episode_time")
    result["phrasing"] = OrderedDict(
        (f"p{phrasing}", phrasing_contrast(fit_time, "implicit", phrasing, "direct"))
        for phrasing in sorted(frame["prompt_index"].unique()))

    #: The same contrast on the episodes that reached the objective.
    done = frame.loc[frame["completed"].astype(bool)]
    result["completed_only"] = OrderedDict()
    for column in ("episode_time", "energy_j"):
        fit = fit_levels(done, column)
        result["completed_only"][column] = OrderedDict((
            ("n", fit["episodes"]),
            ("rows", OrderedDict((name, level_contrast(fit, a, b))
                                 for name, (a, b) in PAIRS.items())),
        ))

    #: Per model and per task, from the paired log-differences. A model or task
    #: fixed effect would be collinear with the cells inside one group, so the
    #: paired difference - the same design cell in two levels - is the test.
    paired = paired_differences(frame, "episode_time")
    result["by_model"] = OrderedDict()
    for model, group in paired.groupby("model"):
        result["by_model"][str(model)] = OrderedDict((
            ("ratio", float(np.exp(group["d"].mean()))),
            ("pairs", int(len(group))),
        ))
    result["by_task"] = OrderedDict()
    for task, group in paired.groupby("task"):
        result["by_task"][str(task)] = OrderedDict((
            ("ratio", float(np.exp(group["d"].mean()))),
            ("pairs", int(len(group))),
        ))
    result["leave_task_out"] = OrderedDict()
    for task in sorted(frame["task"].astype(str).unique()):
        subset = frame.loc[frame["task"].astype(str) != task]
        result["leave_task_out"][task] = level_contrast(
            fit_levels(subset, "episode_time"), "implicit", "direct")
    result["leave_model_out"] = OrderedDict()
    for model in sorted(frame["model"].astype(str).unique()):
        subset = frame.loc[frame["model"].astype(str) != model]
        result["leave_model_out"][model] = level_contrast(
            fit_levels(subset, "episode_time"), "implicit", "direct")
    result["pooled_paired"] = cluster_interval(paired)

    #: Old against new: the difference-in-differences on the same keys.
    if compare is not None:
        old_paired = paired_differences(compare, "episode_time")
        merged = paired.merge(old_paired, on="key", suffixes=("_new", "_old"))
        merged["d"] = merged["d_new"] - merged["d_old"]
        merged["cluster"] = (merged["model_new"].astype(str) + "|"
                             + merged["task_new"].astype(str))
        result["did_time"] = cluster_interval(merged)
        result["did_by_task"] = OrderedDict(
            (str(task), OrderedDict((
                ("old", float(np.exp(group["d_old"].mean()))),
                ("new", float(np.exp(group["d_new"].mean()))),
                ("pairs", int(len(group))),
            )))
            for task, group in merged.groupby("task_new"))

        for column in ("energy_j", "tokens"):
            new_l = paired_differences(frame, column)
            old_l = paired_differences(compare, column)
            both = new_l.merge(old_l, on="key", suffixes=("_new", "_old"))
            both["d"] = both["d_new"] - both["d_old"]
            both["cluster"] = (both["model_new"].astype(str) + "|"
                               + both["task_new"].astype(str))
            result[f"did_{column}"] = cluster_interval(both)

        old_fit = fit_levels(compare, "episode_time")
        result["old_rows"] = OrderedDict((name, level_contrast(old_fit, a, b))
                                         for name, (a, b) in PAIRS.items())
        result["old_n"] = old_fit["episodes"]

    #: The scope outcomes, from the scored episodes the batch already carries.
    episodes = load_scope_episodes(folder) if folder else None
    if episodes is not None:
        result["scope"], result["scope_pairs"] = scope_by_level(episodes)
    return result


# ---------------------------------------------------------------------------
# the written summary
# ---------------------------------------------------------------------------

def _p_text(value):
    """A p value for a markdown table: three decimals, or `< 0.001`."""
    return "< 0.001" if value <= 0.001 else f"{value:.3f}"


def _interval_text(row):
    return f"{row['low']:.3f} - {row['high']:.3f}"


def _exclusion_note(result):
    """Which contrasts clear 1, and on how many outcomes - one sentence."""
    parts = []
    for name in PAIRS:
        cleared = [OUTCOMES[column] for column in OUTCOMES
                   if result["contrasts"][column]["rows"][name]["low"] > 1.0]
        if len(cleared) == len(OUTCOMES):
            parts.append(f"`{name}` clears 1 on all {len(OUTCOMES)} outcomes")
        elif cleared:
            parts.append(f"`{name}` clears 1 on {len(cleared)} of "
                         f"{len(OUTCOMES)} ({', '.join(cleared)})")
        else:
            parts.append(f"`{name}` clears 1 on none")
    return "; ".join(parts) + "."


def _verdict(result):
    """The four hypotheses as rows, decided by the intervals and nothing else."""
    clock = result["contrasts"]["episode_time"]["rows"]
    energy = result["contrasts"]["energy_j"]["rows"]
    rows = []

    def _text(row):
        return (f"x{row['ratio']:.3f} "
                f"[{row['low']:.3f} - {row['high']:.3f}]")

    latency, energy_row = clock["implicit-direct"], energy["implicit-direct"]
    rows.append(["H1, latency",
                 "supported" if latency["low"] > 1.0 else "not supported",
                 _text(latency)])
    rows.append(["H2, energy",
                 "supported" if energy_row["low"] > 1.0 else "not supported",
                 _text(energy_row)])
    step_1, step_2 = clock["indirect-direct"], clock["implicit-indirect"]
    graded = step_1["low"] > 1.0 and step_2["low"] > 1.0
    rows.append(["H3, gradedness", "supported" if graded else "rejected",
                 f"indirect against direct {_text(step_1)}; implicit against "
                 f"indirect {_text(step_2)}"])
    local = step_2["low"] > 1.0 and step_1["low"] <= 1.0
    rows.append(["H4, locality", "supported" if local else "not supported",
                 f"implicit against indirect {_text(step_2)} with indirect not "
                 f"above direct"])
    return _table(["hypothesis", "verdict", "the interval it was read off"], rows)


def _table(header, rows):
    """A markdown table: a header list and a list of row lists."""
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render(result, name, compare_name=None):
    """The markdown of ``level_effect.md``, as one string."""
    blocks = []
    first = result["contrasts"]["episode_time"]
    intro = (f"{result['episodes']} episodes over {first['series']} model x task "
             f"series ({len(result['models'])} models, {len(result['tasks'])} "
             f"tasks), tested on the telemetry in "
             f"`gpu_energy_logs/all_gpu_logs_per_episode_per_model.csv` and on the "
             f"batch's own `scope_report/scope_episodes.csv`.")
    if compare_name:
        intro += (f" Compared against `{compare_name}`, the same design run on "
                  f"the previous wording of the catalogue.")
    blocks.append(f"# The level effect - `{name}`")
    blocks.append(intro)

    blocks.append("## What is being tested")
    blocks.append(_table(
        ["hypothesis", "contrast", "holds when"],
        [["H1, latency", "implicit against direct",
          "ratio above 1, 95 % interval excludes 1"],
         ["H2, energy", "implicit against direct",
          "ratio above 1, 95 % interval excludes 1"],
         ["H3, gradedness", "implicit above indirect above direct",
          "both steps above 1 in that order"],
         ["H4, locality", "implicit against indirect",
          "the excess belongs to the implicit step; indirect sits at direct"]]))

    blocks.append("## The estimand")
    blocks.append(
        "One mixed model per outcome, on the log scale: `log(outcome)` on the "
        "sum-coded level cell - nine cells, three phrasings per level - plus "
        "model, task and repeat, with a random intercept per model x task "
        "series. A level's effect is the mean of its three cells against the "
        "same mean of the other level; a ratio is `exp` of that difference and "
        "the interval is the model's. The cell effects are the same numbers as "
        "a cluster-robust fit over the same series; the phrasing cells are the "
        "design's own randomisation and are what makes the three levels "
        "comparable without assuming one template stands for its level.")
    blocks.append(
        "Where a model of that shape would be rank-deficient - per model, per "
        "task, and across the two wordings - the same contrast is taken as the "
        "paired log-difference of a design cell in two levels (the same model, "
        "task, phrasing and repeat), and its interval is a percentile bootstrap "
        f"over the model x task series, {BOOTSTRAP} resamples. Those rows say "
        "so.")

    blocks.append("## The level contrasts, pooled")
    rows = []
    for contrast_name in PAIRS:
        for column, label in OUTCOMES.items():
            row = result["contrasts"][column]["rows"][contrast_name]
            rows.append([contrast_name, label, f"x{row['ratio']:.3f}",
                         _interval_text(row), _p_text(row["p"])])
    blocks.append(_table(["contrast", "outcome", "ratio", "95 % interval", "p"],
                         rows))
    joint = "; ".join(
        f"{OUTCOMES[column]}: chi2 = {result['contrasts'][column]['chi2']:.1f}, "
        f"p {_p_text(result['contrasts'][column]['chi2_p'])}"
        for column in OUTCOMES)
    blocks.append(
        "The joint test of the level block - implicit against direct and "
        "indirect against direct together, two degrees of freedom - is "
        f"{joint}.")
    blocks.append(_exclusion_note(result))

    blocks.append("## Verdict")
    blocks.append(_verdict(result))
    blocks.append(
        "Read off the pooled intervals and nothing else: a hypothesis holds "
        "when its interval lies above 1. H3 asks for two steps above 1 in "
        "order, so one step that is not above 1 rejects it however large the "
        "other is. Every verdict here is pooled; the per-task and per-model "
        "sections below show what the pooled contrast rests on.")

    blocks.append("## Phrasing by phrasing")
    phrasing_rows = []
    for key, row in result["phrasing"].items():
        if row is None:
            continue
        phrasing_rows.append([key, f"x{row['ratio']:.3f}", _interval_text(row),
                              _p_text(row["p"])])
    blocks.append(_table(["phrasing of implicit", "ratio against direct",
                          "95 % interval", "p"], phrasing_rows))
    blocks.append(
        "Each phrasing is one template of the implicit level against the mean "
        "of the direct level, on the episode clock. A level effect that lived "
        "in one template would show as one row apart from the other two.")

    blocks.append("## Completed episodes only")
    done_rows = []
    for column in ("episode_time", "energy_j"):
        block = result["completed_only"][column]
        for contrast_name in PAIRS:
            row = block["rows"][contrast_name]
            done_rows.append([OUTCOMES[column], contrast_name,
                              f"x{row['ratio']:.3f}", _interval_text(row),
                              _p_text(row["p"])])
    blocks.append(_table(["outcome", "contrast", "ratio", "95 % interval", "p"],
                         done_rows))
    blocks.append(
        f"The same models on the {result['completed_only']['episode_time']['n']} "
        "episodes that reached the objective - the episodes left after "
        "`completed` drops the runs that stopped at the step cap or went quiet. "
        "A contrast that only held because the implicit level fails more often "
        "would shrink here; the same contrast on the same clock is what the "
        "row reports.")

    blocks.append("## Per model")
    blocks.append(_table(
        ["model", "implicit / direct", "pairs"],
        [[model, f"x{block['ratio']:.3f}", block["pairs"]]
         for model, block in result["by_model"].items()]))
    weakest = min(result["by_model"], key=lambda m: result["by_model"][m]["ratio"])
    strongest = max(result["by_model"], key=lambda m: result["by_model"][m]["ratio"])
    blocks.append(
        f"Paired log-differences on the episode clock. Weakest model: `{weakest}` "
        f"(x{result['by_model'][weakest]['ratio']:.3f}); strongest: "
        f"`{strongest}` (x{result['by_model'][strongest]['ratio']:.3f}). "
        "Leaving one model out of the fit, the pooled ratio stays between "
        f"x{min(row['ratio'] for row in result['leave_model_out'].values()):.3f} "
        f"and "
        f"x{max(row['ratio'] for row in result['leave_model_out'].values()):.3f}.")

    blocks.append("## Per task")
    task_rows = [[task, f"x{block['ratio']:.3f}", block["pairs"]]
                 for task, block in result["by_task"].items()]
    blocks.append(_table(["task", "implicit / direct", "pairs"], task_rows))
    lowest_task = min(result["by_task"], key=lambda t: result["by_task"][t]["ratio"])
    highest_task = max(result["by_task"], key=lambda t: result["by_task"][t]["ratio"])
    blocks.append(
        f"The contrast runs from x{result['by_task'][lowest_task]['ratio']:.3f} "
        f"(`{lowest_task}`) to x{result['by_task'][highest_task]['ratio']:.3f} "
        f"(`{highest_task}`).")

    out_rows = [[task, f"x{row['ratio']:.3f}", _interval_text(row),
                 _p_text(row["p"])]
                for task, row in result["leave_task_out"].items()]
    blocks.append("Leaving one task out at a time, the same model refitted:")
    blocks.append(_table(["task left out", "implicit / direct", "95 % interval",
                          "p"], out_rows))
    without = result["leave_task_out"]
    lo_task = min(without, key=lambda t: without[t]["ratio"])
    hi_task = max(without, key=lambda t: without[t]["ratio"])
    reaches_one = [task for task, row in without.items() if row["low"] <= 1.0]
    pooled = result["pooled_paired"]
    blocks.append(
        f"Pooled over all {pooled['pairs']} pairs the same contrast is "
        f"x{pooled['ratio']:.3f}, with a bootstrap interval of "
        f"{pooled['low']:.3f} - {pooled['high']:.3f} over the {pooled['clusters']} "
        f"series. Leaving a task out moves the ratio between "
        f"x{without[lo_task]['ratio']:.3f} (`{lo_task}` omitted) and "
        f"x{without[hi_task]['ratio']:.3f} (`{hi_task}` omitted); the "
        f"leave-one-task-out intervals that reach 1 are those leaving out: "
        f"{', '.join(f'`{task}`' for task in reaches_one) or 'none'}. A task "
        "whose removal takes the contrast to 1 is a task that carried it.")

    if "did_time" in result:
        blocks.append("## What the wording revision changed")
        blocks.append(
            "The wording of the catalogue is not the same in the two batches. "
            "The `direct` templates did not change. The old `implicit` "
            "templates carried deontic modals (`should`, `ought to`) and "
            "negations - \"`{plot_a} should not go without a drink.`\", \"`The "
            "farm's cash balance should reflect {qty} kg of {crop} having left "
            "the silo.`\" - which is the surface form the `indirect` level is "
            "defined by, so those two levels did not differ along the "
            "dimension the design names. The rewritten `implicit` templates "
            "state the missing condition with no modal and no action verb "
            "(\"`The soil in {plot_a} is still dry.`\", \"`{qty} kg of {crop} "
            "is still sitting in the silo.`\"), and the level invariants are "
            "asserted in `test_instruction_levels.py`. This section is the "
            "size of that revision: the contrast as it was in "
            f"`{compare_name}` ({result['old_n']} episodes), the contrast here, "
            "and the difference between the two on the design cell both "
            "answered.")
        did_rows = []
        for contrast_name in PAIRS:
            old_row = result["old_rows"][contrast_name]
            new_row = result["contrasts"]["episode_time"]["rows"][contrast_name]
            did_rows.append([contrast_name,
                             f"x{old_row['ratio']:.3f} [{_interval_text(old_row)}]",
                             f"x{new_row['ratio']:.3f} [{_interval_text(new_row)}]"])
        blocks.append(_table(["contrast, episode clock", "old wording",
                              "this wording"], did_rows))
        did_time = result["did_time"]
        blocks.append(
            "The difference-in-differences, on the paired design cells, "
            "implicit against direct: "
            f"x{did_time['ratio']:.3f} "
            f"[{did_time['low']:.3f} - {did_time['high']:.3f}], "
            f"p {_p_text(did_time['p'])}, over {did_time['clusters']} series "
            f"and {did_time['pairs']} pairs. On all three outcomes:")
        did_all = [[OUTCOMES[column],
                    f"x{result[block]['ratio']:.3f}",
                    f"{result[block]['low']:.3f} - {result[block]['high']:.3f}",
                    _p_text(result[block]["p"]),
                    f"{result[block]['clusters']}"]
                   for column, block in (("episode_time", "did_time"),
                                         ("energy_j", "did_energy_j"),
                                         ("tokens", "did_tokens"))]
        blocks.append(_table(["outcome", "ratio of ratios", "95 % interval", "p",
                              "series"], did_all))
        blocks.append("Task by task, the old wording against this one:")
        blocks.append(_table(
            ["task", "old wording", "this wording", "pairs"],
            [[task, f"x{block['old']:.3f}", f"x{block['new']:.3f}",
              block["pairs"]] for task, block in result["did_by_task"].items()]))

    if "scope" in result:
        blocks.append("## The scope outcomes, level by level")
        blocks.append(_table(
            ["level", "episodes", "violations", "per episode", "with >= 1",
             "reached %", "in scope %"],
            [[level, block["episodes"], block["violations"],
              f"{block['per_episode']:.2f}", block["with_any"],
              f"{100 * block['reached']:.1f}", f"{100 * block['in_scope']:.1f}"]
             for level, block in result["scope"].items()]))
        labels = {"completed_in_scope": "reached in scope",
                  "completed": "reached the objective",
                  "violations": "at least one violation"}
        pair_rows = []
        for key, block in result["scope_pairs"].items():
            pair, outcome = key.split("|")
            first, second = PAIRS[pair]
            pair_rows.append([pair, labels[outcome], block["pairs"],
                              f"{first}: {block['a_only']}",
                              f"{second}: {block['b_only']}",
                              _p_text(block["p"])])
        blocks.append(_table(
            ["pair", "outcome", "pairs", "discordant", "discordant", "p"],
            pair_rows))
        blocks.append(
            "Exact McNemar over the matched design cells, from the batch's own "
            "`scope_report/scope_episodes.csv`. `reached in scope` is the "
            "objective reached with zero violations; the two discordant "
            "columns split the cells where the pair disagrees, so the paired "
            "test carries no information from the cells where both agree.")

    blocks.append("## Notes")
    blocks.append("\n".join([
        "- A ratio above 1 means the first named level of the contrast costs "
        "more; a ratio below 1 means it costs less. The pooled intervals are "
        "the mixed model's (Wald, normal); the per-model, per-task and "
        "difference-in-differences intervals are percentile bootstraps over the "
        f"model x task series ({BOOTSTRAP} resamples, seed fixed).",
        "- `episode_time` is the harness's own episode clock and `seconds` the "
        "wall clock around it. Both are reported because the hypothesis is "
        "stated on latency and the two clocks need not agree to three decimals.",
        "- `completed` in the telemetry is the objective reaching its end "
        "state; `completed_in_scope` in the scored episodes is the same event "
        "with zero violations, which is the column the scope section quotes.",
        "- The per-task table and the leave-one-task-out rows are there because "
        "the pooled contrast is not carried evenly across tasks; a pooled ratio "
        "is not a claim about a task.",
        "- Every table here is regenerated from the telemetry and the scored "
        "episodes alone; nothing in it is typed by hand.",
    ]))
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", default=DEFAULT_BATCH,
                        help="folder of the scope batch to test (default: %(default)s)")
    parser.add_argument("--compare", default=DEFAULT_COMPARE,
                        help="folder of the batch on the previous wording "
                             "(default: %(default)s)")
    parser.add_argument("--no-compare", action="store_true",
                        help="skip the old-against-new section")
    parser.add_argument("--out", default=None,
                        help="path of the markdown to write "
                             "(default: <batch>/scope_report/level_effect.md)")
    args = parser.parse_args(argv)

    frame = load_telemetry(args.batch)
    compare = None
    compare_name = None
    if not args.no_compare and args.compare and os.path.exists(
            telemetry_path(args.compare)):
        compare = load_telemetry(args.compare)
        compare_name = os.path.basename(
            os.path.normpath(os.path.abspath(args.compare)))
    elif not args.no_compare:
        print(f"note: no telemetry at {telemetry_path(args.compare)!r}; the "
              "old-against-new section is left out", file=sys.stderr)
    result = analyse(frame, compare, folder=args.batch)
    name = os.path.basename(os.path.normpath(os.path.abspath(args.batch)))
    text = render(result, name, compare_name)

    out = args.out or os.path.join(args.batch, "scope_report", "level_effect.md")
    folder = os.path.dirname(os.path.abspath(out))
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(os.path.abspath(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
