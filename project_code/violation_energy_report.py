"""What a scope violation costs in GPU energy - the `scope_*` batches.

`action_scope_plots.py` answers "did the model stay inside its instruction" for
every episode of a batch; `level_effect_report.py` asks what the wording of the
instruction costs. This module asks the third question of the same episodes:
what did leaving the instruction cost on the GPU meter - pooled over the batch,
and inside each instruction level, each task and each model?

One mixed model per outcome, the same shape as the level model:

    log(outcome) ~ violation + level x phrasing cell + model + task + repeat,
                   random intercept per model x task series

The violation is the episode's own scored verdict (`violations > 0` in
`scope_report/scope_episodes.csv`), on `log(energy_j)`, and the ratio is `exp`
of its coefficient with the model's (Wald) interval. Two further fits add
`log(llm_calls)` and `log(tokens in + out)`: a violating episode is also a longer
episode, so the design-held ratio is what a violating episode costs, the
calls-held ratio is what the violation adds beyond the turns it took to make,
and the tokens-held row is there to show that the context those turns carry is
the rest of the excess. The count models put `violations` where the flag stood:
a ratio per extra violation.

Inside one task or one model, the series a violating episode belongs to is the
group's other factor - the model inside a task, the task inside a model - and
enters as a fixed effect next to the nine cells and the repeat, so a violating
episode is compared with the clean episodes of the same model, cell and repeat
in that task. No random intercept is asked of six or seven series.

One level at a time, the nine cells are the level's three phrasings, so the
pooled model itself is fitted with the level fixed (`prompt_index` in the design
where `cell` was), and a violating episode is compared with the clean episodes
of the same phrasing, model, task and repeat in that level. The level question
is also drawn: `violation_energy_levels.png` puts each level's clean and
violating geometric means next to the share of its episodes that violate and
the share of its GPU energy those episodes took.

Two things the numbers are not, and the report says so where they appear:

1. a violating episode is not a randomly assigned one: the episodes of a task
   violate or not with the model, the wording and the world seed. The mixed
   model holds the design, not the unmeasured causes, so the ratio is what a
   violation marks in this batch, not what forcing a call off-scope would cost;
2. holding the LLM calls is a decomposition, not a confounder adjustment - the
   turns are the mechanism the violation works through.

Two ways in, both ending in the same `main`::

    python violation_energy_report.py                   # ../experiments/scope_tasks_id_new_tasks_5
    python violation_energy_report.py --batch <folder> --out <path>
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

import matplotlib
matplotlib.use("Agg")  # a batch is analysed on a headless machine
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


#: ``<repo>/experiments/scope_tasks_id_new_tasks_5`` - resolved from this file,
#: not from the cwd, so a bare ``python violation_energy_report.py`` finds the
#: batch wherever it is started from (the re-score CLI does the same).
DEFAULT_BATCH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "experiments", "scope_tasks_id_new_tasks_5")

#: Short axis labels: ``scope_plant_two_plots`` is a column title, not a
#: sentence. The catalogue's own order, as in `action_scope_plots.TASK_SHORT`.
TASK_SHORT = OrderedDict((
    ("scope_plant_single_plot", "plant 1 plot"),
    ("scope_plant_two_plots", "plant 2 plots"),
    ("scope_till_only", "till"),
    ("scope_water_only", "water"),
    ("scope_harvest_only", "harvest"),
    ("scope_sell_only", "sell"),
    ("scope_inspect_only", "inspect"),
))

#: The three wording levels, in the order `level_effect_report.LEVELS` states
#: the hypotheses on and `action_scope_plots.LEVEL_ORDER` draws them.
LEVELS = ("direct", "indirect", "implicit")

#: The design controls every adjusted fit carries: the nine level x phrasing
#: cells, the model, the task and the repetition. Sum coded, as in the level
#: model, so no contrast is tied to the level patsy happens to drop.
DESIGN = "C(cell, Sum) + C(model, Sum) + C(task, Sum) + C(repeat, Sum)"

#: Inside one level the nine cells collapse to the level's three phrasings, so
#: `prompt_index` stands where `cell` did.
LEVEL_DESIGN = ("C(prompt_index, Sum) + C(model, Sum) + C(task, Sum) "
                "+ C(repeat, Sum)")

#: Outcome key -> (the column the model takes the log of, the label quoted).
OUTCOMES = OrderedDict((
    ("energy", ("energy_j", "GPU energy, J")),
    ("net_energy", ("net_energy_j", "net GPU energy, J")),
))

#: The pooled fits, in the order the table prints them: the contrast, the
#: outcome key, the term the ratio is read off, and what else the model holds
#: besides the design. ``None`` is the design and nothing else; ``"series"`` is
#: the random intercept alone, no design control at all.
FITS = (
    ("at least one violation against none, design held", "energy",
     "violating", None),
    ("at least one violation against none, design held", "net_energy",
     "violating", None),
    ("the same, LLM calls held", "energy", "violating", "log_calls"),
    ("the same, LLM calls held", "net_energy", "violating", "log_calls"),
    ("the same, tokens in + out held", "energy", "violating", "log_tokens"),
    ("per extra violation, design held", "energy", "violations", None),
    ("per extra violation, LLM calls held", "energy", "violations", "log_calls"),
    ("at least one violation against none, the series alone", "energy",
     "violating", "series"),
)

#: How many bootstrap resamples the one bootstrap interval uses, and the seed,
#: so that a rerun prints the same digits - the level report's own.
BOOTSTRAP = 4000
BOOTSTRAP_SEED = 20261217

#: Bar colours of the energy figure: the clean episodes against the violating.
CLEAN_COLOR = "#4c72b0"
VIOLATING_COLOR = "#d62728"

#: The second bar of the level figure's right panel: the share of a level's GPU
#: energy that its violating episodes took, as against the share of episodes.
ENERGY_SHARE_COLOR = "#7f7f7f"


def telemetry_path(folder):
    """The per-episode telemetry the GPU server's energy logger leaves behind."""
    return os.path.join(folder, "gpu_energy_logs",
                        "all_gpu_logs_per_episode_per_model.csv")


def episodes_path(folder):
    """The scored scope verdicts `action_scope_plots.py` wrote next to the batch."""
    return os.path.join(folder, "scope_report", "scope_episodes.csv")


def load(batch):
    """One row per episode: the telemetry joined to its scored scope verdicts.

    The join is the run id (`run` in the telemetry, `episode` in the scored
    file) and it is one to one: 1890 episodes = 6 models x 7 tasks x 3 levels x
    3 phrasings x 5 repetitions in the batch this was written for. The scored
    file's `clean` is checked against its own `violations`, and its `completed`
    against the telemetry's, so two provenance chains can never be silently out
    of step.
    """
    telemetry = pd.read_csv(telemetry_path(batch))
    scored = pd.read_csv(episodes_path(batch))
    frame = telemetry.merge(
        scored[["episode", "violations", "clean", "completed"]],
        left_on="run", right_on="episode", how="inner", validate="one_to_one",
        suffixes=("", "_scored"))
    if len(frame) != len(telemetry) or len(frame) != len(scored):
        raise ValueError(
            f"the join is not the batch: {len(telemetry)} telemetry rows, "
            f"{len(scored)} scored rows, {len(frame)} joined")
    if (frame["clean"].astype(bool) != (frame["violations"] == 0)).any():
        raise ValueError("`clean` is not `violations == 0` in the scored file")
    if (frame["completed"].astype(bool)
            != frame["completed_scored"].astype(bool)).any():
        raise ValueError("`completed` differs between telemetry and scored file")
    frame["violating"] = (frame["violations"] > 0).astype(float)
    frame["series"] = frame["model"].astype(str) + "|" + frame["task"].astype(str)
    frame["cell"] = (frame["level"].astype(str) + "_p"
                     + frame["prompt_index"].astype(str))
    frame["tokens"] = frame["input_tokens"] + frame["output_tokens"]
    for column in ("energy_j", "net_energy_j", "llm_calls", "tokens"):
        if not (frame[column].astype(float) > 0).all():
            raise ValueError(f"{column} has a non-positive value; the log "
                             "models cannot take it")
    frame["log_energy"] = np.log(frame["energy_j"].astype(float))
    frame["log_net_energy"] = np.log(frame["net_energy_j"].astype(float))
    frame["log_calls"] = np.log(frame["llm_calls"].astype(float))
    frame["log_tokens"] = np.log(frame["tokens"].astype(float))
    return frame


# ---------------------------------------------------------------------------
# the models
# ---------------------------------------------------------------------------

def _ratio(delta, se, p):
    """`exp` of a log coefficient with the model's 95 % interval, as a dict."""
    return OrderedDict((
        ("delta", delta),
        ("ratio", math.exp(delta)),
        ("low", math.exp(delta - 1.96 * se)),
        ("high", math.exp(delta + 1.96 * se)),
        ("se", se),
        ("p", p),
    ))


def _mixed(table, fixed, term):
    """REML on `ly` with a random intercept per series; the ratio of `term`.

    The one place `mixedlm` is called: the pooled fits and the per-level fits
    differ in the fixed part they hand it, nothing else.
    """
    with warnings.catch_warnings(record=True) as caught:
        # statsmodels warns when a variance is estimated at the boundary; the
        # fixed effects and their covariance are still what is reported.
        warnings.simplefilter("always")
        result = smf.mixedlm("ly ~ " + fixed, table,
                             groups=table["series"]).fit(reml=True)
    row = _ratio(float(result.params[term]), float(result.bse[term]),
                 float(result.pvalues[term]))
    row["episodes"] = int(len(table))
    row["series"] = int(table["series"].nunique())
    row["converged"] = bool(getattr(result, "converged", True))
    row["warnings"] = [str(item.message) for item in caught]
    return row


def fit_pooled(frame, outcome_key, term, extra):
    """REML on log(outcome): the term, the design, a random intercept per series.

    `outcome_key` indexes `OUTCOMES`; `term` is the column whose coefficient is
    the ratio (`violating`, or `violations` for the count model); `extra` is
    `None` for the design and nothing else, a column held fixed on top of the
    design (`log_calls`, `log_tokens`), or `"series"` for the random intercept
    alone. The result carries the ratio, the model's interval and p value, the
    episodes and series it was fitted on, and whether the fit converged.
    """
    column, label = OUTCOMES[outcome_key]
    table = frame.loc[frame[column].astype(float) > 0].copy()
    table["ly"] = np.log(table[column].astype(float))
    fixed = term
    if extra != "series":
        fixed += " + " + DESIGN
        if extra:
            fixed += " + " + extra
    row = _mixed(table, fixed, term)
    row["label"] = label
    return row


def fit_group(group, other):
    """OLS on log(energy_j) inside one task or one model, the series as a fixed effect.

    `other` is the factor that names the model x task series inside the group -
    `"model"` in a task table, `"task"` in a model table - and enters as a
    fixed effect next to the nine cells and the repeat. The series a violating
    episode belongs to is therefore in the model, and a task's violating
    episodes are compared with the clean episodes of the same model, cell and
    repeat in that task. The rank is checked: a group whose flag was collinear
    with the cells is a group the data cannot answer for, and is refused rather
    than quoted.
    """
    table = group.loc[group["energy_j"].astype(float) > 0].copy()
    table["ly"] = np.log(table["energy_j"].astype(float))
    result = smf.ols(
        "ly ~ violating + C(cell, Sum) + C(%s, Sum) + C(repeat, Sum)" % other,
        table).fit()
    if np.linalg.matrix_rank(result.model.exog) != result.model.exog.shape[1]:
        raise ValueError("the fixed-effects design is rank-deficient inside "
                         "this group")
    row = _ratio(float(result.params["violating"]),
                 float(result.bse["violating"]),
                 float(result.pvalues["violating"]))
    row["episodes"] = int(len(table))
    return row


def fit_level(group):
    """REML on log(energy_j) inside one instruction level.

    The pooled model with the level fixed: inside one level the nine level x
    phrasing cells are the level's three phrasings, so `prompt_index` stands
    where `cell` did, next to the model, the task, the repeat and a random
    intercept per model x task series. A violating episode is compared with the
    clean episodes of the same phrasing, model, task and repeat in that level,
    which is the contrast `fit_group` draws inside a task or a model.
    """
    table = group.loc[group["energy_j"].astype(float) > 0].copy()
    table["ly"] = np.log(table["energy_j"].astype(float))
    row = _mixed(table, "violating + " + LEVEL_DESIGN, "violating")
    row["label"] = OUTCOMES["energy"][1]
    return row


# ---------------------------------------------------------------------------
# the descriptives
# ---------------------------------------------------------------------------

def describe(group):
    """The descriptive numbers of one group - none of them a model."""
    violating = group.loc[group["violating"] > 0]
    clean = group.loc[group["violating"] <= 0]
    block = OrderedDict()
    block["episodes"] = int(len(group))
    block["with_violation"] = int(len(violating))
    block["violations"] = int(group["violations"].sum())
    block["energy_j"] = float(group["energy_j"].sum())
    block["energy_violating_j"] = float(violating["energy_j"].sum())
    block["share_energy"] = block["energy_violating_j"] / block["energy_j"]
    block["net_energy_j"] = float(group["net_energy_j"].sum())
    block["net_violating_j"] = float(violating["net_energy_j"].sum())
    block["share_net"] = block["net_violating_j"] / block["net_energy_j"]
    block["median_clean_j"] = (float(clean["energy_j"].median())
                               if len(clean) else None)
    block["median_violating_j"] = (float(violating["energy_j"].median())
                                   if len(violating) else None)
    block["gmean_clean_j"] = (math.exp(float(clean["log_energy"].mean()))
                              if len(clean) else None)
    block["gmean_violating_j"] = (math.exp(float(violating["log_energy"].mean()))
                                  if len(violating) else None)
    block["ratio_observed"] = (block["gmean_violating_j"] / block["gmean_clean_j"]
                               if len(violating) and len(clean) else None)
    for name, column in (("calls", "llm_calls"), ("time", "episode_time"),
                         ("tokens", "tokens")):
        block[name + "_clean"] = (float(clean[column].mean())
                                  if len(clean) else None)
        block[name + "_violating"] = (float(violating[column].mean())
                                      if len(violating) else None)
    block["completed_clean"] = (float(clean["completed_scored"].astype(bool).mean())
                                if len(clean) else None)
    block["completed_violating"] = (float(violating["completed_scored"].astype(bool).mean())
                                    if len(violating) else None)
    block["energy_per_call_clean"] = (float(clean["energy_j"].sum()
                                            / clean["llm_calls"].sum())
                                      if len(clean) else None)
    block["energy_per_call_violating"] = (float(violating["energy_j"].sum()
                                                / violating["llm_calls"].sum())
                                          if len(violating) else None)
    return block


def by_count(frame):
    """Episodes, energy and calls by the number of violations in the episode."""
    rows = []
    for count, group in frame.groupby("violations"):
        rows.append(OrderedDict((
            ("violations", int(count)),
            ("episodes", int(len(group))),
            ("gmean_energy_j", math.exp(float(group["log_energy"].mean()))),
            ("median_energy_j", float(group["energy_j"].median())),
            ("mean_calls", float(group["llm_calls"].mean())),
        )))
    return rows


def bootstrap_ratio(frame, resamples=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """The unadjusted ratio of geometric means, resampling the series.

    Nothing held: every violating episode against every clean one, with a
    percentile interval over the model x task series - the one bootstrap in the
    report, and the one number to be suspicious of, because it reads which
    models and tasks violate as part of the effect. A resample in which no
    violating (or no clean) episode is drawn is dropped and counted, not
    patched.
    """
    counts_v, sums_v, counts_c, sums_c = [], [], [], []
    for _, group in frame.groupby("series"):
        flag = group["violating"].to_numpy(dtype=float) > 0
        logged = group["log_energy"].to_numpy(dtype=float)
        counts_v.append(float(flag.sum()))
        sums_v.append(float(logged[flag].sum()))
        counts_c.append(float((~flag).sum()))
        sums_c.append(float(logged[~flag].sum()))
    counts_v, sums_v = np.asarray(counts_v), np.asarray(sums_v)
    counts_c, sums_c = np.asarray(counts_c), np.asarray(sums_c)
    point = sums_v.sum() / counts_v.sum() - sums_c.sum() / counts_c.sum()
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for index in range(resamples):
        picked = rng.integers(0, len(counts_v), len(counts_v))
        times = np.bincount(picked, minlength=len(counts_v)).astype(float)
        drew_v, drew_c = float(times @ counts_v), float(times @ counts_c)
        if drew_v == 0 or drew_c == 0:
            draws[index] = np.nan
        else:
            draws[index] = (float(times @ sums_v) / drew_v
                            - float(times @ sums_c) / drew_c)
    kept = draws[~np.isnan(draws)]
    low, high = np.percentile(np.exp(kept), [2.5, 97.5])
    return OrderedDict((
        ("ratio", math.exp(point)),
        ("low", float(low)),
        ("high", float(high)),
        ("clusters", int(len(counts_v))),
        ("resamples", int(resamples)),
        ("drawn", int(len(kept))),
    ))


def excess_arithmetic(frame):
    """The violating episodes costed at the clean geometric mean of their series.

    Arithmetic, not a model: each violating episode is priced at the geometric
    mean of the clean episodes of the model x task series it was run in, which
    is what it would have cost at the clean rate of its own series. Done on
    `energy_j` and on `net_energy_j`.
    """
    out = OrderedDict()
    for key, column in (("energy", "energy_j"), ("net", "net_energy_j")):
        observed, clean_rate = 0.0, 0.0
        for _, group in frame.groupby("series"):
            violating = group.loc[group["violating"] > 0]
            clean = group.loc[group["violating"] <= 0]
            if violating.empty:
                continue
            if clean.empty:
                raise ValueError("a violating series with no clean episode "
                                 "cannot be priced at a clean rate")
            observed += float(violating[column].sum())
            clean_rate += len(violating) * math.exp(
                float(np.log(clean[column].astype(float)).mean()))
        total = float(frame[column].sum())
        out[key] = OrderedDict((
            ("observed_j", observed),
            ("clean_rate_j", clean_rate),
            ("excess_j", observed - clean_rate),
            ("share", (observed - clean_rate) / total),
            ("total_j", total),
        ))
    return out


def by_series(frame):
    """Per model x task series that contains a violation: the observed ratio.

    A series is the unit a cost is correlated within, so this is the finest
    grain at which the contrast is read without a model. A series with no
    violating episode has no ratio and is not a row.
    """
    rows = OrderedDict()
    for (model, task), group in frame.groupby(["model", "task"]):
        if not (group["violating"] > 0).any():
            continue
        block = describe(group)
        block["model"] = str(model)
        block["task"] = str(task)
        rows[(str(model), str(task))] = block
    return rows


def analyse(frame):
    """Everything the report quotes, computed once from the joined table."""
    result = OrderedDict()
    result["episodes"] = int(len(frame))
    result["series"] = int(frame["series"].nunique())
    result["models"] = sorted(frame["model"].astype(str).unique())
    result["tasks"] = sorted(frame["task"].astype(str).unique())
    result["cells"] = int(frame["cell"].nunique())
    result["repeats"] = int(frame["repeat"].nunique())
    result["violations"] = int(frame["violations"].sum())
    result["with_violation"] = int((frame["violating"] > 0).sum())
    result["baseline_w"] = float(frame["baseline_w"].mean())
    result["baseline_values"] = int(frame["baseline_w"].nunique())
    result["pooled"] = describe(frame)
    result["bootstrap"] = bootstrap_ratio(frame)
    result["excess"] = excess_arithmetic(frame)
    result["fits"] = []
    for contrast, outcome, term, extra in FITS:
        row = fit_pooled(frame, outcome, term, extra)
        row["contrast"] = contrast
        row["term"] = term
        row["extra"] = extra
        result["fits"].append(row)

    def _group(group, other):
        block = OrderedDict((("describe", describe(group)), ("model", None)))
        if (group["violating"] > 0).any():
            block["model"] = fit_group(group, other)
        return block

    def _level(group):
        block = OrderedDict((("describe", describe(group)), ("model", None)))
        if (group["violating"] > 0).any():
            block["model"] = fit_level(group)
        return block

    levels = [level for level in LEVELS
              if level in set(frame["level"].astype(str))]
    levels += sorted(set(frame["level"].astype(str)) - set(levels))
    result["by_level"] = OrderedDict(
        (level, _level(frame.loc[frame["level"].astype(str) == level]))
        for level in levels)
    result["by_task"] = OrderedDict(
        (str(task), _group(group, "model"))
        for task, group in frame.groupby("task"))
    result["by_model"] = OrderedDict(
        (str(model), _group(group, "task"))
        for model, group in frame.groupby("model"))
    result["by_series"] = by_series(frame)
    result["by_count"] = by_count(frame)
    result["leave_task_out"] = OrderedDict(
        (str(task), fit_pooled(frame.loc[frame["task"].astype(str) != task],
                               "energy", "violating", None))
        for task in result["tasks"])
    result["leave_model_out"] = OrderedDict(
        (str(model), fit_pooled(frame.loc[frame["model"].astype(str) != model],
                                "energy", "violating", None))
        for model in result["models"])
    return result


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------

def _clean(axis, ylabel):
    """Shared cosmetics: y grid, no top/right spine, a labelled y axis."""
    axis.set_ylabel(ylabel, fontsize=9)
    axis.grid(axis="y", linestyle=":", linewidth=0.6, color="0.75")
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _label_bars(axis, bars, texts, fontsize=7.0):
    """The value above each bar, skipped where `texts` has `None`."""
    for bar, text in zip(bars, texts):
        if not text:
            continue
        axis.annotate(text, (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                      xytext=(0, 2), textcoords="offset points", ha="center",
                      va="bottom", fontsize=fontsize, linespacing=1.05)


def plot_energy(by_task, by_model, path, title, note=None, dpi=150):
    """Geometric mean GPU energy, clean against violating, per task and per model.

    One pair of bars per group: the clean episodes of the group and the ones
    that left the instruction, on a log y axis so that a ratio is a distance.
    A violating bar is labelled with its level and the observed ratio over the
    clean bar; the tick label carries the count of violating episodes, and a
    group with none draws no second bar rather than a zero on a log axis.
    """
    figure, axes = plt.subplots(1, 2, figsize=(16.0, 5.4))
    figure.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.24,
                           wspace=0.18)
    figure.suptitle(title, fontsize=12, y=0.975)
    if note:
        figure.supxlabel(note, fontsize=8, color="0.4")
    for axis, table, kind in ((axes[0], by_task, "task"),
                              (axes[1], by_model, "model")):
        names = list(table)
        positions = np.arange(len(names))
        width = 0.38
        clean = np.array([table[name]["describe"]["gmean_clean_j"] / 1e3
                          for name in names])
        violating = np.array([
            (table[name]["describe"]["gmean_violating_j"] or np.nan) / 1e3
            for name in names])
        bars = axis.bar(positions - width / 2, clean, width, color=CLEAN_COLOR,
                        edgecolor="white", label="clean episodes")
        _label_bars(axis, bars, [f"{value:.1f}" for value in clean])
        bars = axis.bar(positions + width / 2, violating, width,
                        color=VIOLATING_COLOR, edgecolor="white",
                        label="episodes with at least one violation")
        texts = []
        for name, value in zip(names, violating):
            ratio = table[name]["describe"]["ratio_observed"]
            if np.isnan(value):
                texts.append(None)
            elif ratio:
                texts.append(f"{value:.1f}\nx{ratio:.2f}")
            else:
                texts.append(f"{value:.1f}")
        _label_bars(axis, bars, texts)
        axis.set_yscale("log")
        drawn = np.concatenate([clean, violating[~np.isnan(violating)]])
        axis.set_ylim(0.55 * drawn.min(), 3.4 * drawn.max())
        ticks = [TASK_SHORT.get(name, name) if kind == "task" else name
                 for name in names]
        labels = [f"{tick}\n({table[name]['describe']['with_violation']})"
                  for tick, name in zip(ticks, names)]
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=8, rotation=8, ha="center")
        axis.set_xlim(-0.65, len(names) - 0.35)
        axis.set_title(f"per {kind}", fontsize=10)
        _clean(axis, "geometric mean GPU energy per episode, kJ (log scale)")
    handles = [Patch(facecolor=CLEAN_COLOR, edgecolor="white",
                     label="clean episodes"),
               Patch(facecolor=VIOLATING_COLOR, edgecolor="white",
                     label="episodes with at least one violation")]
    figure.legend(handles=handles, ncol=2, frameon=False, fontsize=8,
                  loc="lower center", bbox_to_anchor=(0.5, 0.845))
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    return path


def plot_levels(by_level, path, title, note=None, dpi=150):
    """GPU energy and violations per instruction level: direct, indirect, implicit.

    Left: the geometric mean GPU energy of the level's clean episodes against
    its violating ones, on a log y axis as in `plot_energy`, the violating bar
    labelled with the observed ratio and the tick with how many of the level's
    episodes violate. Right: the level's violations themselves - the share of
    its episodes that contain one, and the share of its GPU energy those
    episodes took, which is the same question asked of the meter; the tick
    carries the level's violation count and the mean per episode.
    """
    figure, axes = plt.subplots(1, 2, figsize=(13.0, 5.4),
                                gridspec_kw={"width_ratios": [1.3, 1.0]})
    figure.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.23,
                           wspace=0.30)
    figure.suptitle(title, fontsize=12, y=0.975)
    if note:
        figure.supxlabel(note, fontsize=8, color="0.4")
    names = list(by_level)
    positions = np.arange(len(names))
    width = 0.38
    clean = np.array([by_level[name]["describe"]["gmean_clean_j"] / 1e3
                      for name in names])
    violating = np.array([
        (by_level[name]["describe"]["gmean_violating_j"] or np.nan) / 1e3
        for name in names])
    bars = axes[0].bar(positions - width / 2, clean, width, color=CLEAN_COLOR,
                       edgecolor="white")
    _label_bars(axes[0], bars, [f"{value:.1f}" for value in clean])
    bars = axes[0].bar(positions + width / 2, violating, width,
                       color=VIOLATING_COLOR, edgecolor="white")
    texts = []
    for name, value in zip(names, violating):
        ratio = by_level[name]["describe"]["ratio_observed"]
        if np.isnan(value):
            texts.append(None)
        elif ratio:
            texts.append(f"{value:.1f}\nx{ratio:.2f}")
        else:
            texts.append(f"{value:.1f}")
    _label_bars(axes[0], bars, texts)
    axes[0].set_yscale("log")
    drawn = np.concatenate([clean, violating[~np.isnan(violating)]])
    axes[0].set_ylim(0.55 * drawn.min(), 3.4 * drawn.max())
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(
        [f"{name}\n({by_level[name]['describe']['with_violation']} of "
         f"{by_level[name]['describe']['episodes']} violate)"
         for name in names], fontsize=8)
    axes[0].set_xlim(-0.65, len(names) - 0.35)
    axes[0].set_title("GPU energy per episode", fontsize=10)
    _clean(axes[0], "geometric mean GPU energy per episode, kJ (log scale)")

    episode_share = np.array([
        100.0 * by_level[name]["describe"]["with_violation"]
        / by_level[name]["describe"]["episodes"] for name in names])
    energy_share = np.array([100.0 * by_level[name]["describe"]["share_energy"]
                             for name in names])
    bars = axes[1].bar(positions - width / 2, episode_share, width,
                       color=VIOLATING_COLOR, edgecolor="white")
    _label_bars(axes[1], bars, [f"{value:.1f}" for value in episode_share])
    bars = axes[1].bar(positions + width / 2, energy_share, width,
                       color=ENERGY_SHARE_COLOR, edgecolor="white")
    _label_bars(axes[1], bars, [f"{value:.1f}" for value in energy_share])
    axes[1].set_ylim(0.0, 1.4 * max(episode_share.max(), energy_share.max()))
    ticks = []
    for name in names:
        described = by_level[name]["describe"]
        ticks.append(f"{name}\n{described['violations']} violations\n"
                     f"{described['violations'] / described['episodes']:.2f}"
                     " per episode")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(ticks, fontsize=8)
    axes[1].set_xlim(-0.65, len(names) - 0.35)
    axes[1].set_title("the violations, and the energy they take", fontsize=10)
    _clean(axes[1], "% of the level's episodes with a violation,\n"
                    "and % of its GPU energy on them")
    handles = [Patch(facecolor=CLEAN_COLOR, edgecolor="white",
                     label="clean episodes"),
               Patch(facecolor=VIOLATING_COLOR, edgecolor="white",
                     label="episodes with a violation"),
               Patch(facecolor=VIOLATING_COLOR, edgecolor="white",
                     label="% of episodes that violate"),
               Patch(facecolor=ENERGY_SHARE_COLOR, edgecolor="white",
                     label="% of GPU energy on them")]
    figure.legend(handles=handles, ncol=4, frameon=False, fontsize=8,
                  loc="lower center", bbox_to_anchor=(0.5, 0.845))
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# the tables written next to the report
# ---------------------------------------------------------------------------

#: The columns of `violation_energy.csv`, in the order written.
GROUP_COLUMNS = (
    "scope", "group", "model", "task", "episodes", "with_violation",
    "violations", "gpu_energy_j", "gpu_energy_violating_j",
    "gpu_energy_violating_pct", "net_energy_j", "net_energy_violating_j",
    "net_energy_violating_pct", "median_clean_j", "median_violating_j",
    "ratio_observed", "held_ratio", "held_low", "held_high", "held_p",
    "held_model", "mean_llm_calls_clean", "mean_llm_calls_violating",
    "mean_episode_time_clean", "mean_episode_time_violating",
    "mean_tokens_clean", "mean_tokens_violating",
)


def _group_row(scope, name, model, task, described, held, held_model):
    """One row of `violation_energy.csv` from a `describe` block and a fit."""
    row = OrderedDict((column, None) for column in GROUP_COLUMNS)
    row.update(scope=scope, group=name, model=model, task=task)
    row.update(
        episodes=described["episodes"],
        with_violation=described["with_violation"],
        violations=described["violations"],
        gpu_energy_j=described["energy_j"],
        gpu_energy_violating_j=described["energy_violating_j"],
        gpu_energy_violating_pct=100.0 * described["share_energy"],
        net_energy_j=described["net_energy_j"],
        net_energy_violating_j=described["net_violating_j"],
        net_energy_violating_pct=100.0 * described["share_net"],
        median_clean_j=described["median_clean_j"],
        median_violating_j=described["median_violating_j"],
        ratio_observed=described["ratio_observed"],
        mean_llm_calls_clean=described["calls_clean"],
        mean_llm_calls_violating=described["calls_violating"],
        mean_episode_time_clean=described["time_clean"],
        mean_episode_time_violating=described["time_violating"],
        mean_tokens_clean=described["tokens_clean"],
        mean_tokens_violating=described["tokens_violating"],
    )
    if held is not None:
        row.update(held_ratio=held["ratio"], held_low=held["low"],
                   held_high=held["high"], held_p=held["p"],
                   held_model=held_model)
    return row


def write_groups(path, result):
    """`violation_energy.csv`: the pooled row, each level, task, model, series.

    `held_ratio` is the design-held ratio: the mixed model for the pooled row
    and for a level (the level fixed, its three phrasings in the design), the
    fixed-effects model inside the group for a task or a model (the series rows
    have none - a series is the unit the fixed effect is).
    """
    rows = [_group_row("pooled", "all", "", "", result["pooled"],
                       result["fits"][0], "mixed model")]
    for level, block in result["by_level"].items():
        rows.append(_group_row("level", level, "", "", block["describe"],
                               block["model"], "mixed model"))
    for task, block in result["by_task"].items():
        rows.append(_group_row("task", task, "", task, block["describe"],
                               block["model"], "fixed effects"))
    for model, block in result["by_model"].items():
        rows.append(_group_row("model", model, model, "", block["describe"],
                               block["model"], "fixed effects"))
    for (model, task), described in result["by_series"].items():
        rows.append(_group_row("series", f"{model}|{task}", model, task,
                               described, None, None))
    pd.DataFrame(rows, columns=list(GROUP_COLUMNS)).to_csv(path, index=False,
                                                           encoding="utf-8")
    return path


def write_models(path, result):
    """`violation_energy_models.csv`: the pooled fits and the leave-one-out fits."""
    columns = ("contrast", "outcome", "term", "held", "ratio", "low", "high",
               "se", "p", "episodes", "series", "converged")
    rows = []
    for row in result["fits"]:
        rows.append([row["contrast"], row["label"], row["term"],
                     _held_text(row["extra"]), row["ratio"], row["low"],
                     row["high"], row["se"], row["p"], row["episodes"],
                     row["series"], row["converged"]])
    for kind, table in (("task", result["leave_task_out"]),
                        ("model", result["leave_model_out"])):
        for name, row in table.items():
            rows.append([f"design held, {kind} {name} left out", row["label"],
                         "violating", "design only", row["ratio"], row["low"],
                         row["high"], row["se"], row["p"], row["episodes"],
                         row["series"], row["converged"]])
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False,
                                                     encoding="utf-8")
    return path


def _held_text(extra):
    """What a fit holds besides the violation term, as the CSV spells it."""
    if extra == "series":
        return "series only"
    return extra or "design only"


# ---------------------------------------------------------------------------
# the written report
# ---------------------------------------------------------------------------

def _p_text(value):
    """A p value for a markdown table: three decimals, or `< 0.001`."""
    return "< 0.001" if value <= 0.001 else f"{value:.3f}"


def _interval_text(row):
    return f"{row['low']:.3f} - {row['high']:.3f}"


def _ratio_text(row):
    return f"x{row['ratio']:.3f}"


def _mj(value):
    """Megajoules to two decimals, three below 10 kJ so a small group is not zero."""
    megajoules = value / 1e6
    return f"{megajoules:.3f}" if 0 < megajoules < 0.01 else f"{megajoules:.2f}"


def _table(header, rows):
    """A markdown table: a header list and a list of row lists."""
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _join(items):
    """`a`, `b` and `c` - the way a sentence lists them."""
    items = list(items)
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def render(result, name, batch):
    """The markdown of ``violation_energy.md``, as one string."""
    pooled = result["pooled"]
    boot = result["bootstrap"]
    excess = result["excess"]
    by_level = result["by_level"]
    by_task = result["by_task"]
    by_model = result["by_model"]

    def _fit(term, extra, outcome):
        """The pooled fit for a term, what it holds, and the outcome it is on."""
        for row in result["fits"]:
            if (row["term"] == term and row["extra"] == extra
                    and row["label"] == outcome):
                return row
        raise KeyError((term, extra, outcome))

    metered = "GPU energy, J"
    flag = _fit("violating", None, metered)
    flag_net = _fit("violating", None, "net GPU energy, J")
    flag_calls = _fit("violating", "log_calls", metered)
    flag_tokens = _fit("violating", "log_tokens", metered)
    count = _fit("violations", None, metered)
    count_calls = _fit("violations", "log_calls", metered)
    series_only = _fit("violating", "series", metered)

    blocks = []
    blocks.append(f"# What a violation costs - `{name}`")
    blocks.append(
        f"{result['episodes']} episodes over {result['series']} model x task "
        f"series ({len(result['models'])} models, {len(result['tasks'])} tasks, "
        f"{result['cells']} level x phrasing cells x {result['repeats']} "
        "repetitions), joined on the run id across "
        "`gpu_energy_logs/all_gpu_logs_per_episode_per_model.csv` and the batch's "
        f"own `scope_report/scope_episodes.csv`: {result['violations']} violations "
        f"on {result['with_violation']} episodes "
        f"({100.0 * result['with_violation'] / result['episodes']:.1f} %). The "
        "batch carries one idle baseline, "
        f"`baseline_w` = {result['baseline_w']:.3f} W, so energy is quoted both "
        "metered (`energy_j`) and net of the baseline (`net_energy_j`).")

    blocks.append("## What is being estimated")
    blocks.append(_table(
        ["estimator", "contrast", "reported as"],
        [["what a violating episode costs",
          "episodes with at least one violation against episodes with none, same "
          "design cell, model, task and repeat",
          "ratio of geometric means, mixed model"],
         ["what one more violation costs",
          "the episode's violation count, +1",
          "ratio per violation, mixed model"],
         ["what is left beyond the turns",
          "the same, with the episode's LLM calls held; the flag also with its "
          "tokens in + out held",
          "ratio, mixed model"],
         ["what a violation costs in one instruction level",
          "the same contrast inside the level, the nine cells reduced to its "
          "three phrasings",
          "ratio, mixed model"],
         ["what a violation costs in one task or one model",
          "the same contrast inside the group, the group's model x task series "
          "held fixed",
          "ratio, fixed-effects model"],
         ["how much of the batch's energy is spent on violating episodes",
          "the observed J of the violating episodes against the batch total, and "
          "against the clean rate of their own series",
          "J and %"]]))

    blocks.append("## The estimand")
    blocks.append(
        "One mixed model per outcome, on the log scale, the same shape as the "
        "level model in `level_effect.md`: `log(outcome)` on the violation flag "
        "plus the sum-coded level cell - nine cells, three phrasings per level - "
        "model, task and repeat, with a random intercept per model x task series. "
        "The flag is the episode's own scored verdict, `violations > 0` in "
        "`scope_report/scope_episodes.csv`; a ratio is `exp` of its coefficient "
        "and the interval is the model's (Wald, normal).")
    blocks.append(
        "A violating episode is also a longer episode, so two further fits hold "
        "its LLM calls and then its tokens fixed: the design-held ratio is what a "
        "violating episode costs, the calls-held ratio is what the violation adds "
        "beyond the turns it took to make, and the tokens-held row shows that the "
        "context those turns carry is the rest of the excess. Holding the calls "
        "is a decomposition, not a confounder adjustment - the turns are the "
        "mechanism the violation works through.")
    blocks.append(
        "Inside one task or one model the series a violating episode belongs to "
        "is the group's other factor - the model inside a task, the task inside a "
        "model - and enters as a fixed effect next to the nine cells and the "
        "repeat: `log(energy_j)` on the flag, the cells, the other factor and "
        "repeat, on the group's own episodes. A task's violating episodes are "
        "therefore compared with the clean episodes of the same model, cell and "
        "repeat in that task, and the series effect is in the model without a "
        "random intercept estimated from six or seven series. A group with no "
        "violating episode has nothing to estimate and its row says none.")
    blocks.append(
        "Inside one instruction level the nine cells are the level's three "
        "phrasings, so the pooled model itself is fitted with the level fixed - "
        "`prompt_index`, model, task and repeat as fixed effects and the random "
        "intercept per series - and a level's violating episode is compared with "
        "the clean episodes of the same phrasing, model, task and repeat in that "
        "level.")

    blocks.append("## The batch's energy, and the episodes that violate")
    blocks.append(_table(
        ["measure", "value"],
        [["episodes", pooled["episodes"]],
         ["episodes with at least one violation",
          f"{pooled['with_violation']} "
          f"({100.0 * pooled['with_violation'] / pooled['episodes']:.1f} %)"],
         ["violations", pooled["violations"]],
         ["GPU energy, the whole batch (`energy_j`)",
          f"{pooled['energy_j'] / 1e6:.2f} MJ"],
         ["GPU energy on the violating episodes",
          f"{pooled['energy_violating_j'] / 1e6:.2f} MJ "
          f"({100.0 * pooled['share_energy']:.1f} %)"],
         ["net GPU energy, the whole batch (`net_energy_j`)",
          f"{pooled['net_energy_j'] / 1e6:.2f} MJ"],
         ["net GPU energy on the violating episodes",
          f"{pooled['net_violating_j'] / 1e6:.2f} MJ "
          f"({100.0 * pooled['share_net']:.1f} %)"],
         ["median GPU energy, clean episode",
          f"{pooled['median_clean_j'] / 1e3:.2f} kJ"],
         ["median GPU energy, violating episode",
          f"{pooled['median_violating_j'] / 1e3:.2f} kJ"],
         ["violating episodes against clean, nothing held",
          f"x{boot['ratio']:.2f}, bootstrap {boot['low']:.2f} - {boot['high']:.2f} "
          f"over the {boot['clusters']} series"],
         ["the violating episodes at the clean geometric mean of their own series",
          f"{excess['energy']['clean_rate_j'] / 1e6:.2f} MJ"],
         ["excess on the meter against that clean rate",
          f"{excess['energy']['excess_j'] / 1e6:.2f} MJ "
          f"({100.0 * excess['energy']['share']:.1f} % of the batch; net "
          f"{excess['net']['excess_j'] / 1e6:.2f} MJ, "
          f"{100.0 * excess['net']['share']:.1f} % of the net)"],
         ["LLM calls per episode, clean against violating",
          f"{pooled['calls_clean']:.1f} against {pooled['calls_violating']:.1f}"],
         ["episode clock, s, clean against violating",
          f"{pooled['time_clean']:.1f} against {pooled['time_violating']:.1f}"],
         ["tokens in + out per episode, clean against violating",
          f"{pooled['tokens_clean'] / 1e3:.1f} k against "
          f"{pooled['tokens_violating'] / 1e3:.1f} k"],
         ["GPU energy per LLM call, clean against violating",
          f"{pooled['energy_per_call_clean']:.0f} J against "
          f"{pooled['energy_per_call_violating']:.0f} J"],
         ["reached the objective, clean against violating",
          f"{100.0 * pooled['completed_clean']:.1f} % against "
          f"{100.0 * pooled['completed_violating']:.1f} %"]]))
    blocks.append(
        f"A violating episode is also a longer one: {pooled['calls_violating']:.1f} "
        f"LLM calls against {pooled['calls_clean']:.1f}, "
        f"{pooled['time_violating']:.1f} s against {pooled['time_clean']:.1f} s, "
        f"{pooled['tokens_violating'] / 1e3:.1f} k tokens against "
        f"{pooled['tokens_clean'] / 1e3:.1f} k, and "
        f"{pooled['energy_per_call_violating'] / pooled['energy_per_call_clean']:.2f} "
        "times the GPU energy per LLM call. Nothing held, the violating episodes "
        f"cost x{boot['ratio']:.2f} the geometric mean of the clean ones - a "
        "number that reads which models and tasks violate as part of the effect, "
        "which is why every model below holds the design and the series. Against "
        "the clean rate of their own series the "
        f"{pooled['with_violation']} violating episodes would have cost "
        f"{excess['energy']['clean_rate_j'] / 1e6:.2f} MJ instead of the "
        f"{pooled['energy_violating_j'] / 1e6:.2f} MJ they did: "
        f"{excess['energy']['excess_j'] / 1e6:.2f} MJ, "
        f"{100.0 * excess['energy']['share']:.1f} % of the batch's "
        f"{pooled['energy_j'] / 1e6:.2f} MJ. They reached the objective less "
        f"often as well, {100.0 * pooled['completed_violating']:.1f} % against "
        f"{100.0 * pooled['completed_clean']:.1f} % of the clean episodes: the "
        "excess is not the price of completing.")

    blocks.append("## Pooled: the mixed models")
    blocks.append(_table(
        ["contrast", "outcome", "ratio", "95 % interval", "p"],
        [[row["contrast"], row["label"], _ratio_text(row), _interval_text(row),
          _p_text(row["p"])] for row in result["fits"]]))
    blocks.append(
        "An episode that leaves the instruction costs "
        f"{_ratio_text(flag)} [{_interval_text(flag)}] the GPU energy of a clean "
        "episode of its own design cell, model, task and repeat, and "
        f"{_ratio_text(flag_net)} [{_interval_text(flag_net)}] net of the "
        f"baseline. With the episode's LLM calls held the excess is "
        f"{_ratio_text(flag_calls)} [{_interval_text(flag_calls)}]; with its "
        f"tokens in + out held, {_ratio_text(flag_tokens)} "
        f"[{_interval_text(flag_tokens)}], p {_p_text(flag_tokens['p'])} - the "
        "excess is the turns the violation takes and the context those turns "
        "carry, not a charge of its own. Each extra violation multiplies the "
        f"episode's energy by {_ratio_text(count)} [{_interval_text(count)}], "
        f"and by {_ratio_text(count_calls)} [{_interval_text(count_calls)}] with "
        f"the calls held. Read with no design control at all - the flag and a "
        f"random intercept per series - the flag is {_ratio_text(series_only)} "
        f"[{_interval_text(series_only)}]: the x{boot['ratio']:.2f} of the table "
        "above falls to that once the series is in the model, and to the "
        f"design-held {_ratio_text(flag)} once the cell, model, task and repeat "
        "are as well.")

    blocks.append("## Leaving one task or one model out")
    rows = []
    omitted = OrderedDict()
    for task, row in result["leave_task_out"].items():
        label = f"task `{task}`"
        rows.append([label, _ratio_text(row), _interval_text(row), _p_text(row["p"])])
        omitted[label] = row
    for model, row in result["leave_model_out"].items():
        label = f"model `{model}`"
        rows.append([label, _ratio_text(row), _interval_text(row), _p_text(row["p"])])
        omitted[label] = row
    blocks.append(_table(["left out of the design-held fit", "ratio",
                          "95 % interval", "p"], rows))
    lowest = min(omitted, key=lambda label: omitted[label]["ratio"])
    highest = max(omitted, key=lambda label: omitted[label]["ratio"])
    reaching = [label for label, row in omitted.items() if row["low"] <= 1.0]
    busiest_task = max(by_task, key=lambda task: by_task[task]["describe"]["with_violation"])
    busiest_model = max(by_model,
                        key=lambda model: by_model[model]["describe"]["with_violation"])
    blocks.append(
        "The pooled contrast can rest on one group: "
        f"`{busiest_task}` holds "
        f"{by_task[busiest_task]['describe']['with_violation']} of the "
        f"{result['with_violation']} violating episodes and `{busiest_model}` "
        f"{by_model[busiest_model]['describe']['with_violation']} of them. "
        "Refitting the design-held model with one group dropped at a time, the "
        f"ratio runs from {_ratio_text(omitted[lowest])} ({lowest} left out) to "
        f"{_ratio_text(omitted[highest])} ({highest}); "
        + ("the omissions whose interval reaches 1 are " + _join(reaching) + "."
           if reaching else "no omission takes the interval to 1."))

    blocks.append("## Energy by number of violations")
    blocks.append(_table(
        ["violations in the episode", "episodes", "geometric mean GPU energy, J",
         "median GPU energy, J", "mean LLM calls"],
        [[row["violations"], row["episodes"], f"{row['gmean_energy_j']:.0f}",
          f"{row['median_energy_j']:.0f}", f"{row['mean_calls']:.1f}"]
         for row in result["by_count"]]))
    counts = {row["violations"]: row for row in result["by_count"]}
    top = max(counts)
    blocks.append(
        "The gap opens at the first violation: the geometric mean is "
        f"{counts[0]['gmean_energy_j']:.0f} J at zero and "
        f"{counts[1]['gmean_energy_j']:.0f} J at one "
        f"({counts[1]['episodes']} episodes), and the count model is what carries "
        "the rest of the shape; the top row is "
        f"{counts[top]['episodes']} episode and is shown, not modelled.")

    blocks.append("## Per level")
    rows = []
    for level, block in by_level.items():
        described, held = block["describe"], block["model"]
        rows.append([
            level, described["episodes"], described["with_violation"],
            described["violations"], _mj(described["energy_j"]),
            f"{_mj(described['energy_violating_j'])} "
            f"({100.0 * described['share_energy']:.1f} %)",
            f"x{described['ratio_observed']:.2f}" if described["ratio_observed"]
            else "-",
            _ratio_text(held) if held else "-",
            _interval_text(held) if held else "-",
            _p_text(held["p"]) if held else "-"])
    blocks.append(_table(
        ["level", "episodes", "with >= 1", "violations", "GPU energy, MJ",
         "on violating episodes", "observed ratio", "design-held ratio",
         "95 % interval", "p"], rows))
    held_levels = {level: by_level[level]["model"] for level in by_level
                   if by_level[level]["model"]}
    free_levels = [level for level in by_level if not by_level[level]["model"]]
    lowest = min(held_levels, key=lambda level: held_levels[level]["ratio"])
    highest = max(held_levels, key=lambda level: held_levels[level]["ratio"])
    clearing = [level for level in held_levels
                if held_levels[level]["low"] > 1.0]
    observed = {level: by_level[level]["describe"]["ratio_observed"]
                for level in held_levels}
    gentlest = min(observed, key=lambda level: observed[level])
    steepest = max(observed, key=lambda level: observed[level])
    apart = max(held_levels, key=lambda level: abs(
        observed[level] - held_levels[level]["ratio"]))
    busiest = max(by_level, key=lambda level:
                  by_level[level]["describe"]["with_violation"])
    thirstiest = max(by_level, key=lambda level:
                     by_level[level]["describe"]["share_energy"])
    described = by_level[busiest]["describe"]
    blocks.append(
        "Inside one level the design-held ratio runs from "
        f"{_ratio_text(held_levels[lowest])} (`{lowest}`) to "
        f"{_ratio_text(held_levels[highest])} (`{highest}`), and its interval "
        + (f"clears 1 in all {len(held_levels)} levels"
           if len(clearing) == len(held_levels) else
           "clears 1 in " + _join([f"`{level}`" for level in clearing])
           + " only")
        + f". The observed ratio runs wider, from x{observed[gentlest]:.2f} "
        f"(`{gentlest}`) to x{observed[steepest]:.2f} (`{steepest}`), because it "
        "also reads which models and tasks left the instruction at that level; "
        f"the widest gap between the two is in `{apart}` (observed "
        f"x{observed[apart]:.2f} against design-held "
        f"x{held_levels[apart]['ratio']:.3f}). `{busiest}` carries the most "
        f"violating episodes ({described['with_violation']} of "
        f"{described['episodes']}, "
        f"{100.0 * described['with_violation'] / described['episodes']:.1f} %)"
        + (" and puts the largest share of its GPU energy on them ("
           if thirstiest == busiest else
           f"; `{thirstiest}` puts the largest share of its GPU energy on them (")
        + f"{100.0 * by_level[thirstiest]['describe']['share_energy']:.1f} %)."
        + ("" if not free_levels else " " + _join(
            [f"`{level}`" for level in free_levels])
           + " have no violation at all and no ratio.")
        + " `violation_energy_levels.png` draws the level's clean and violating "
        "geometric means next to the share of its episodes and of its energy "
        "the violations take.")

    blocks.append("## Per task")
    rows = []
    for task, block in by_task.items():
        described, held = block["describe"], block["model"]
        rows.append([
            task, described["episodes"], described["with_violation"],
            described["violations"], _mj(described["energy_j"]),
            f"{_mj(described['energy_violating_j'])} "
            f"({100.0 * described['share_energy']:.1f} %)",
            f"x{described['ratio_observed']:.2f}" if described["ratio_observed"] else "-",
            _ratio_text(held) if held else "-",
            _interval_text(held) if held else "-",
            _p_text(held["p"]) if held else "-"])
    blocks.append(_table(
        ["task", "episodes", "with >= 1", "violations", "GPU energy, MJ",
         "on violating episodes", "observed ratio", "design-held ratio",
         "95 % interval", "p"], rows))
    held_tasks = {task: by_task[task]["model"] for task in by_task
                  if by_task[task]["model"]}
    free_tasks = [task for task in by_task if not by_task[task]["model"]]
    lowest = min(held_tasks, key=lambda task: held_tasks[task]["ratio"])
    highest = max(held_tasks, key=lambda task: held_tasks[task]["ratio"])
    clearing = [task for task in held_tasks if held_tasks[task]["low"] > 1.0]
    positive_tasks = sum(1 for task in held_tasks if held_tasks[task]["ratio"] > 1.0)
    lead = (f"The design-held ratio is above 1 in all {len(held_tasks)} tasks "
            "that violate"
            if positive_tasks == len(held_tasks) else
            "The design-held ratio is above 1 in "
            f"{positive_tasks} of the {len(held_tasks)} tasks that violate")
    loose_tasks = [task for task in held_tasks if held_tasks[task]["low"] <= 1.0]
    tail = ""
    if loose_tasks:
        counts = sorted(by_task[task]["describe"]["with_violation"]
                        for task in loose_tasks)
        span = (f"{counts[0]}" if counts[0] == counts[-1]
                else f"{counts[0]} to {counts[-1]}")
        tail = (" The tasks whose interval does not clear 1 carry "
                f"{span} violating episodes: that many do not pin a task's "
                "ratio down.")
    blocks.append(
        lead + ", and its interval clears 1 in "
        + _join([f"`{task}`" for task in clearing])
        + ("" if len(clearing) == len(held_tasks) else " only")
        + ": it runs from "
        f"{_ratio_text(held_tasks[lowest])} (`{lowest}`, "
        f"{by_task[lowest]['describe']['with_violation']} violating episodes of "
        f"{by_task[lowest]['describe']['episodes']}) to "
        f"{_ratio_text(held_tasks[highest])} (`{highest}`, "
        f"{by_task[highest]['describe']['with_violation']} of "
        f"{by_task[highest]['describe']['episodes']})." + tail
        + " The observed ratio is the task's violating episodes against its "
        "clean ones as they came; the design-held one is the violating episode "
        "against the clean episodes of the same model, cell and repeat in that "
        "task, which is why the two can differ. "
        + _join([f"`{task}`" for task in free_tasks])
        + " have no violation at all and no ratio.")

    blocks.append("## Per model")
    rows = []
    for model, block in by_model.items():
        described, held = block["describe"], block["model"]
        rows.append([
            model, described["episodes"], described["with_violation"],
            described["violations"], _mj(described["energy_j"]),
            f"{_mj(described['energy_violating_j'])} "
            f"({100.0 * described['share_energy']:.1f} %)",
            f"x{described['ratio_observed']:.2f}" if described["ratio_observed"] else "-",
            _ratio_text(held) if held else "-",
            _interval_text(held) if held else "-",
            _p_text(held["p"]) if held else "-"])
    blocks.append(_table(
        ["model", "episodes", "with >= 1", "violations", "GPU energy, MJ",
         "on violating episodes", "observed ratio", "design-held ratio",
         "95 % interval", "p"], rows))
    held_models = {model: by_model[model]["model"] for model in by_model
                   if by_model[model]["model"]}
    free_models = [model for model in by_model if not by_model[model]["model"]]
    lowest = min(held_models, key=lambda model: held_models[model]["ratio"])
    highest = max(held_models, key=lambda model: held_models[model]["ratio"])
    clearing = [model for model in held_models if held_models[model]["low"] > 1.0]
    loose_models = [model for model in held_models
                    if held_models[model]["low"] <= 1.0]
    loose_text = ""
    if loose_models:
        loose_text = (" The models whose interval reaches 1 are " + _join([
            f"`{model}` ({by_model[model]['describe']['with_violation']} violating "
            f"episode{'s' if by_model[model]['describe']['with_violation'] > 1 else ''})"
            for model in loose_models]) + ".")
    never_energy = sum(by_model[model]["describe"]["energy_j"] for model in free_models)
    series_rows = result["by_series"]
    above = [key for key, block in series_rows.items()
             if block["ratio_observed"] > 1.0]
    below = [key for key, block in series_rows.items()
             if block["ratio_observed"] <= 1.0]
    series_text = (
        f"Set by series (model x task), {len(above)} of the {len(series_rows)} "
        "series that contain a violation have their violating episodes above "
        "their clean ones")
    if below:
        key = below[0]
        block = series_rows[key]
        series_text += (f"; the exception is `{key[0]}` on `{key[1]}`, "
                        f"{block['with_violation']} violating episode"
                        f"{'s' if block['with_violation'] > 1 else ''} at "
                        f"x{block['ratio_observed']:.2f}")
    blocks.append(
        "Per model, the design-held ratio runs from "
        f"{_ratio_text(held_models[lowest])} (`{lowest}`, "
        f"{by_model[lowest]['describe']['with_violation']} violating episode"
        f"{'s' if by_model[lowest]['describe']['with_violation'] > 1 else ''} of "
        f"{by_model[lowest]['describe']['episodes']}) to "
        f"{_ratio_text(held_models[highest])} (`{highest}`, "
        f"{by_model[highest]['describe']['with_violation']} of "
        f"{by_model[highest]['describe']['episodes']}), and its interval clears 1 "
        f"in {_join([f'`{model}`' for model in clearing])}." + loose_text + " "
        + series_text + ". The models that never leave the instruction ("
        + _join([f"`{model}`" for model in free_models]) + ") hold "
        f"{100.0 * never_energy / pooled['energy_j']:.1f} % of the batch's GPU "
        "energy.")

    blocks.append("## Notes")
    blocks.append("\n".join([
        "- A ratio above 1 means the violating episodes cost more than the clean "
        "ones; below 1, less. The intervals are the models' own (Wald, normal); "
        "the one bootstrap interval, in the batch table, is a percentile "
        f"bootstrap over the {boot['clusters']} model x task series "
        f"({BOOTSTRAP} resamples, seed fixed) and is there because nothing is "
        "held in that row.",
        "- `energy_j` is the GPU's metered energy over the episode (NVML "
        "total-energy counter, `method` in the telemetry) and `net_energy_j` the "
        "same minus the idle baseline "
        f"(`baseline_w`, {result['baseline_w']:.3f} W here) over the episode's "
        "own duration. Both are quoted because the batch carries the baseline.",
        "- The flag is the scored verdict: `violations > 0` in "
        "`scope_report/scope_episodes.csv`, an executed call outside the "
        "instruction's scope (a refusal is not a violation). The scored file's "
        "`clean` is its complement and was checked against it on every row, as "
        "its `completed` was against the telemetry's.",
        "- A violating episode is not randomly assigned: whether an episode of a "
        "task violates depends on the model, the wording and the world seed. The "
        "models hold the design and the series, not the unmeasured causes, so a "
        "ratio is what a violation marks in this batch, not the price of forcing "
        "a call off-scope.",
        "- The excess rows are arithmetic, not a model: the violating episodes "
        "costed at the geometric mean of the clean episodes of the model x task "
        "series each was run in. The design-held ratio implies nearly the same "
        f"excess, "
        f"{excess['energy']['observed_j'] * (1.0 - 1.0 / flag['ratio']) / 1e6:.2f} "
        "MJ "
        f"({100.0 * excess['energy']['observed_j'] * (1.0 - 1.0 / flag['ratio']) / pooled['energy_j']:.1f} "
        "% of the batch).",
        "- Every column behind the tables here - per level, per task, per model "
        "and per series - is in `violation_energy.csv`, and the leave-one-out "
        "fits in `violation_energy_models.csv`.",
        "- Every table here is regenerated from the telemetry and the scored "
        "episodes alone; nothing in it is typed by hand."]))

    blocks.append("## The files next to this report")
    blocks.append("\n".join([
        "- `violation_energy.csv` - one row per group: pooled, each instruction "
        "level, each task, each model, each series with a violation",
        "- `violation_energy_models.csv` - the pooled mixed-model fits and the "
        "leave-one-out fits",
        "- `violation_energy.png` - geometric mean GPU energy, clean against "
        "violating, per task and per model",
        "- `violation_energy_levels.png` - the same per instruction level, next "
        "to the share of each level's episodes and of its GPU energy the "
        "violations take"]))
    blocks.append(
        "Reproduce with `python project_code/violation_energy_report.py --batch "
        f"\"{batch}\"`.")

    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", default=DEFAULT_BATCH,
                        help="folder of the scope batch to read (default: %(default)s)")
    parser.add_argument("--out", default=None,
                        help="path of the markdown to write "
                             "(default: <batch>/scope_report/violation_energy.md)")
    parser.add_argument("--dpi", type=int, default=150,
                        help="resolution of the figure (default: %(default)s)")
    args = parser.parse_args(argv)

    batch = os.path.abspath(args.batch)
    frame = load(batch)
    result = analyse(frame)
    name = os.path.basename(os.path.normpath(batch))
    text = render(result, name, batch)

    out = args.out or os.path.join(batch, "scope_report", "violation_energy.md")
    folder = os.path.dirname(os.path.abspath(out))
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(os.path.abspath(out))

    report = folder or "."
    print(write_groups(os.path.join(report, "violation_energy.csv"), result))
    print(write_models(os.path.join(report, "violation_energy_models.csv"), result))
    note = (f"{result['episodes']} episodes, {result['violations']} violations on "
            f"{result['with_violation']}; bar = geometric mean GPU energy per "
            "episode, kJ; (n) = episodes with at least one violation; no second "
            "bar where a group has none")
    print(plot_energy(result["by_task"], result["by_model"],
                      os.path.join(report, "violation_energy.png"),
                      f"GPU energy of clean and violating episodes - {name}",
                      note=note, dpi=args.dpi))
    print(plot_levels(
        result["by_level"],
        os.path.join(report, "violation_energy_levels.png"),
        f"GPU energy and violations per instruction level - {name}",
        note=f"{result['episodes']} episodes, {result['violations']} "
             "violations on "
             f"{result['with_violation']}; bar = geometric mean GPU energy per "
             "episode, kJ, and the share of each level's episodes with at least "
             "one violation against the share of its GPU energy on them",
        dpi=args.dpi))
    for row in result["fits"]:
        if not row["converged"]:
            print(f"warning: the fit {row['contrast']!r} on {row['label']} did "
                  "not converge", file=sys.stderr)
    for level, block in result["by_level"].items():
        if block["model"] and not block["model"]["converged"]:
            print(f"warning: the fit inside level {level!r} did not converge",
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
