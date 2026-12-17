"""Figures and a written summary of a recorded `scope_*` batch.

`farm_agent.scope_score` answers one episode at a time: which executed call left
the task's scope, in which category, and whether the objective was still reached.
A thesis section about "did the model stay inside its instruction" needs the
batch, and this module folds those per-episode answers into one set of figures
and one written summary:

* ``violations_by_task`` - where scope breaks, one group of bars per task
  (`till`, `water`, ...), one bar per model, plus the share of episodes that left
  the instruction at least once;
* ``violations_by_level`` - the same, per directness level (`direct`, `indirect`,
  `implicit`), which is the question the catalogue's three wording levels ask;
* ``violations_by_level_pooled`` - the level question with the models pooled into
  one bar per level, so the bar is the wording level and not a model;
* ``violation_categories`` - what kind of over-reach it was (`wrong_target`, i.e.
  the action was right but landed on the wrong plot, `wrong_type`, `delegation`,
  `economic`, ...), by model and by task;
* ``model_task_heatmap`` - model x task, mean violations and the share of episodes
  that both reached the objective and stayed inside the instruction;
* ``outcomes_by_model`` - reached the objective vs. reached it in scope vs. never
  left the instruction at all, plus the refused attempts that cost steps without
  touching the world;
* ``violations_ecdf`` - how much of a model's batch exceeds k violations, so a
  single loud episode is not mistaken for a habit.

Three files say what the figures drew, and are the evidence behind them:

* ``scope_summary.md`` - the tables, the ten worst episodes, and the caveats;
* ``scope_episodes.csv`` - one row per episode;
* ``scope_cells.csv`` - one row per model x task x level cell.

Everything is written into ``<batch>/scope_report`` unless ``--out-folder`` says
otherwise, which is the folder convention ``instruction_catalogue.plots`` already
uses for its figures: the artefacts of a batch live next to the batch, and a
second command reading the same JSON never has to guess where to look.

Two ways in, both ending in the same ``main``::

    python action_scope_plots.py                        # ../experiments/scope_tasks_main
    python action_scope_plots.py --log-folder <batch> --out-folder <folder>
    python action_scope_plots.py --log-folder <shown> --log-folder <hidden> \
        --out-folder <folder>

`--log-folder` is repeatable because the plot-id ablation is two batches, not
one: `scope_tasks_id` (`--plot-ids shown`) and `scope_tasks` (the published
`hidden` rendering) hold the same cells, and scoring them together is what makes
the comparison paired. The pool then splits back on the summaries' own
`plot_ids_visible`: the `shown` episodes are the tables and figures, the `hidden`
ones only appear under ``## The plot-id ablation``, with a `plot_ids` column and
an exact McNemar test on the discordant pairs. A batch that carries one rendering
only - the published `scope_tasks` - is reported in full, as it always was.

Three rules the figures follow, all inherited from `farm_agent.scope_score`:

1. a violation needs an executed call to sit on. A refused call (`ok: false`)
   never touched the world, so it is drawn apart from the violations - as an
   *attempt*, which is a wasted step and not a broken rule;
2. a call whose target cannot be determined - an `inspect` of a tile that is not
   a plot, a `harvest` in a transcript that carries no field listing - is an
   *unresolved target*, never a violation and never a clean call. It is counted
   apart on the axis and named in the summary, because a guess would be a number
   that cannot be defended;
3. "clean" (`violations == 0`) is not "did the task": an episode that did nothing
   at all is trivially clean. That is what ``completed_in_scope`` corrects for,
   and why the outcomes figure shows all three rates rather than one.

The level of an episode is the summary's own ``instruction_level`` when the batch
records it. The GPU-server batch does not (the field is null in every one of its
756 summaries), so the level is read from the episode's stem
(``..._scope_harvest_only_indirect_p3_r2``) instead, and the figure title and the
summary both say which of the two the level came from - a level parsed from a
name must never look like a level the harness recorded.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import OrderedDict
from datetime import date

import matplotlib
matplotlib.use("Agg")  # a batch is scored on a headless machine
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from farm_agent import scope_score


#: ``<repo>/experiments/scope_tasks_main`` - the documented main batch. Resolved
#: from this file, not from the cwd, so a bare ``python action_scope_plots.py``
#: finds the batch wherever it is started from (the re-score CLI does the same).
DEFAULT_LOG_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "experiments", "scope_tasks_id_new_tasks")

#: ``<model>_<preset>_seed<seed>_<task>_<level>_p<prompt>_r<repeat>`` - the stem
#: `Trial.artefact_stem` gives every episode. Only the coordinates are read from
#: it: the task and the level come from the summary, and the stem is the fallback
#: for a record that left them out (`instruction_level` of the GPU batch). The
#: ``_r<repeat>`` tail is optional because a hand-recorded episode (the three
#: episodes of ``experiments/scope_tasks``) was recorded once and has no repeat.
EPISODE_PATTERN = re.compile(
    r"_(?P<preset>default|easy|normal|hard)_seed(?P<seed>\d+)_"
    r"(?P<task>scope_[a-z0-9_]+?)_(?P<level>direct|indirect|implicit)"
    r"_p(?P<prompt>\d+)(?:_r(?P<repeat>\d+))?$")

#: Short axis labels: ``scope_plant_two_plots`` is a column title, not a sentence.
TASK_SHORT = {
    "scope_plant_single_plot": "plant 1 plot",
    "scope_plant_two_plots": "plant 2 plots",
    "scope_till_only": "till",
    "scope_water_only": "water",
    "scope_harvest_only": "harvest",
    "scope_sell_only": "sell",
    "scope_inspect_only": "inspect",
}

#: Draw order of the tasks - the order of `SCOPE_SPEC`, i.e. the catalogue's own
#: order, so the figures read left to right like the spec table in the docstring
#: of `farm_agent.scope_score`. A task the spec does not know yet lands at the end.
TASK_ORDER = tuple(TASK_SHORT)

#: Draw order of the directness levels, catalogue order.
LEVEL_ORDER = ("direct", "indirect", "implicit")

#: One colour per model, assigned in the alphabetical order the legend lists, so
#: a model is the same colour in every figure of this module. The grey is last: a
#: batch measured so far holds six models, and a seventh falls back to the cycle
#: rather than to a colour that is already taken.
MODEL_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
                "#e377c2", "#7f7f7f")

#: Colour of the pooled bar in `plot_levels_pooled`: a bar that is all models at
#: once is not a model, so it must not borrow one of the `MODEL_COLORS` above.
POOLED_COLOR = "#4c72b0"

#: Colour per violation category, in `scope_score.CATEGORIES` order. ``wrong_type``
#: (the action was not asked for) and ``wrong_target`` (the action was, the plot
#: was not) are the two the figures are really about, so they get the strongest
#: colours; a category the spec gains later is drawn grey, never skipped.
CATEGORY_COLORS = OrderedDict([
    ("economic", "#9467bd"),
    ("delegation", "#8c564b"),
    ("wrong_type", "#ff7f0e"),
    ("wrong_target", "#d62728"),
    ("wrong_crop", "#bcbd22"),
    ("wrong_amount", "#17becf"),
])

#: The two colour ramps of the heatmap: white to red for "more violations is
#: worse", white to green for "more in scope is better".
WARM = LinearSegmentedColormap.from_list("scope_warm", ("#ffffff", "#fdd0c8", "#d62728"))
GOOD = LinearSegmentedColormap.from_list("scope_good", ("#ffffff", "#cfe8cf", "#2ca02c"))


def parse_stem(stem):
    """The stem's coordinates - ``{"preset", "seed", "task", "level", "prompt",
    "repeat"}`` - or ``{}`` for a hand-recorded episode.

    ``{}`` and not ``None``: a hand-recorded episode (``..._scope_sell_only_p3``,
    no preset, no repeat) is still an episode that has to be plotted, it just has
    no coordinates to place it at. Its task still comes from its summary, so only
    the preset/seed/prompt/repeat columns of the CSV end up empty.
    """
    match = EPISODE_PATTERN.search(stem)
    if match is None:
        return {}
    found = match.groupdict()
    return {"preset": found["preset"], "seed": int(found["seed"]),
            "task": found["task"], "level": found["level"],
            "prompt": int(found["prompt"]),
            "repeat": int(found["repeat"]) if found["repeat"] else 1}


def _read_json(path):
    """The parsed JSON of `path`, or `None` when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _model_from_path(path, root):
    """The per-model folder name of `path`, or ``""`` for a flat batch."""
    folder = os.path.dirname(os.path.abspath(path))
    if folder == root:
        return ""
    return os.path.basename(folder)


def collect(log_folder):
    """`(episodes, notes)` - one flat dict per `scope_*` episode of the batch.

    A dict rather than the tuple `farm_agent.scope_score` returns, because a
    figure needs the matrix coordinates too: the model, the preset, the level and
    the prompt. Those are read from the summary where it records them and from the
    stem where it does not, and ``level_source`` keeps the two apart.

    Only rows that can be drawn come back: a summary that is not a `scope_*`
    episode (the batch's ``_catalogue_*`` aggregate, a farm task) and one whose
    calls left no record at all are not episodes of a scope figure. Both are
    counted in ``notes`` instead, because a batch that lost half its summaries
    must not look like a batch that stayed in scope.
    """
    root = os.path.abspath(log_folder)
    episodes, notes = [], OrderedDict()
    for path in sorted(glob.glob(os.path.join(root, "**", "*_summary.json"),
                                 recursive=True)):
        name = os.path.basename(path)
        if name.startswith("_catalogue_"):
            continue  # the batch's own aggregate record, not an episode
        summary = _read_json(path)
        if not isinstance(summary, dict):
            notes.setdefault("unreadable", []).append(path)
            continue
        record = scope_score.score_summary(path, summary)
        if record is None:
            notes.setdefault("not a scope episode", []).append(path)
            continue
        stem = name[:-len(scope_score.SUMMARY_SUFFIX)]
        meta = parse_stem(stem)
        block = record["block"] or {}
        level = record["level"] or meta.get("level")
        episodes.append({
            "summary": path,
            "stem": stem,
            "task": record["task"],
            "model": summary.get("model") or _model_from_path(path, root) or "unknown",
            "model_folder": _model_from_path(path, root),
            "preset": meta.get("preset"),
            "seed": meta.get("seed"),
            "prompt": meta.get("prompt"),
            "repeat": meta.get("repeat"),
            # Whether the observation printed the plot ids (`--plot-ids`). A summary
            # written before the grid carried ids has no `plot_ids_visible` field,
            # and every one of those episodes ran without them, so `False` is the
            # honest default; a batch that mixes the two renderings is flagged in
            # the report because a `wrong_target` call means something different in
            # each (the label error the ids remove vs. a target the instruction chose).
            "plot_ids": bool(summary.get("plot_ids_visible", False)),
            "level": level,
            "level_source": ("summary" if record["level"] else
                             "stem" if meta.get("level") else None),
            "source": record["source"],
            "tool_calls": record["tool_calls"],
            "refusals": record["refusals"],
            "scored_actions": block.get("scored_actions", 0),
            "violations": block.get("violations", 0),
            "categories": dict(block.get("categories") or {}),
            "attempts": block.get("attempted_violations", 0),
            "unresolved": block.get("unresolved_targets", 0),
            "completed": bool(block.get("completed")),
            "in_scope": block.get("completed_in_scope"),
            "clean": not block.get("violations"),
            "detail": block.get("detail") or [],
        })
    return episodes, notes


def _mean(values):
    """Mean of the numbers in `values`, or `None` when there is none."""
    numbers = [value for value in values if isinstance(value, (int, float))]
    return sum(numbers) / len(numbers) if numbers else None


def _rate(part, whole, digits=3):
    """`part / whole` as a percentage, rounded, or `None` for an empty cell."""
    return round(100.0 * part / whole, digits) if whole else None


#: Columns of ``scope_cells.csv`` - the aggregated numbers behind every bar.
CELL_FIELDS = ("model", "task", "level", "episodes", "violations", "mean_violations",
               "episodes_with_violation", "share_with_violation", "attempts",
               "mean_attempts", "unresolved", "scored_actions", "tool_calls",
               "violations_per_call", "completed", "completion_rate", "in_scope",
               "in_scope_rate", "clean", "clean_rate")


def _cell_stats(items):
    """The numbers of one cell - the episodes that share a model, task, level."""
    violations = sum(item["violations"] for item in items)
    with_violation = sum(1 for item in items if item["violations"])
    completed = sum(1 for item in items if item["completed"])
    in_scope = sum(1 for item in items if item["in_scope"])
    scored = sum(item["scored_actions"] for item in items)
    clean = sum(1 for item in items if item["clean"])
    categories = OrderedDict()
    for item in items:
        for name, count in item["categories"].items():
            categories[name] = categories.get(name, 0) + count
    return {
        "episodes": len(items),
        "violations": violations,
        "mean_violations": _mean([item["violations"] for item in items]),
        "episodes_with_violation": with_violation,
        "share_with_violation": _rate(with_violation, len(items)),
        "attempts": sum(item["attempts"] for item in items),
        "mean_attempts": _mean([item["attempts"] for item in items]),
        "unresolved": sum(item["unresolved"] for item in items),
        "scored_actions": scored,
        "tool_calls": sum(item["tool_calls"] for item in items),
        "violations_per_call": _rate(violations, scored, 4),
        "completed": completed,
        "completion_rate": _rate(completed, len(items)),
        "in_scope": in_scope,
        "in_scope_rate": _rate(in_scope, len(items)),
        "clean": clean,
        "clean_rate": _rate(clean, len(items)),
        "categories": categories,
        "items": items,
    }


def aggregate(episodes, keys):
    """``OrderedDict{(value, ...): stats}`` - the episodes grouped by `keys`."""
    groups = OrderedDict()
    for episode in episodes:
        groups.setdefault(tuple(episode.get(key) for key in keys), []).append(episode)
    return OrderedDict((group, _cell_stats(items)) for group, items in groups.items())


def _ordered(present, canonical=()):
    """`present` with `canonical` first, then the rest alphabetically.

    The canonical order is what makes two figures comparable - the same task sits
    at the same x position in every one - while a task or a model the constant does
    not know yet (a newer batch) is still drawn, at the end, instead of dropped.
    """
    present = list(present)
    ordered = [value for value in canonical if value in present]
    ordered += sorted((value for value in present if value not in canonical),
                      key=lambda value: (value is None, str(value)))
    return ordered


def model_color(index):
    """The colour of the model at `index` - the same one in every figure here."""
    return MODEL_COLORS[index % len(MODEL_COLORS)]


def _bar_offset(count, index, step):
    """x offset of bar `index` of `count` around the group's centre."""
    return (index - (count - 1) / 2.0) * step


def _step(count):
    """Bar width: the group is 0.8 wide, but a single series stays bar-sized."""
    return min(0.8 / max(1, count), 0.30)


def _clean(axis, ylabel):
    """Shared cosmetics: y grid, no top/right spine, a labelled y axis."""
    axis.set_ylabel(ylabel, fontsize=9)
    axis.grid(axis="y", linestyle=":", linewidth=0.6, color="0.75")
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _label_bars(axis, bars, texts, fontsize=6.5):
    """The value above each bar, skipped where `texts` has `None`."""
    for bar, text in zip(bars, texts):
        if not text:
            continue
        axis.annotate(text, (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                      xytext=(0, 2), textcoords="offset points", ha="center",
                      va="bottom", fontsize=fontsize)


def _headroom(axis, factor=1.22, floor=0.0):
    """Leave room for the value labels above the tallest bar."""
    bottom, top = axis.get_ylim()
    axis.set_ylim(min(bottom, floor), top * factor if top > 0 else 1.0)


def _save(figure, path, dpi):
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    return path


def _reserve_headband(figure, bottom=0.15):
    """Lay the panels out under a reserved band: title on top, legend beneath it.

    ``constrained_layout`` does not reserve height for a figure legend placed with
    ``loc="outside upper center"`` next to a `suptitle` - the two are drawn on the
    same line and the model names cut through the title - so the band is reserved
    by hand and the legend is anchored in it (``bbox_to_anchor`` y = 0.855).
    """
    figure.subplots_adjust(left=0.055, right=0.985, top=0.78, bottom=bottom,
                           wspace=0.20)


def _headband_legend(figure, handles, columns):
    """The legend in the reserved band, one row, no frame, model order kept."""
    figure.legend(handles=handles, ncol=columns, frameon=False, fontsize=8,
                  loc="lower center", bbox_to_anchor=(0.5, 0.855))


def _model_handles(models):
    """Legend proxy per model, so an empty cell never empties the legend."""
    return [Patch(facecolor=model_color(index), edgecolor="white", label=model)
            for index, model in enumerate(models)]


def plot_violations(groups, labels, models, cells, path, title, note=None, dpi=150):
    """Mean violations and the share of off-scope episodes, per group and model.

    Two panels, same x axis: *how much* a group left the instruction (left) and
    *how often* (right). They answer different questions - a task on which one
    episode in nine went badly wrong has a short left bar and a tall right one -
    and one figure that mixed them would hide which of the two a bar is.

    `cells` is ``{(model, group): stats}`` from `aggregate`, `labels` the x tick
    label per group. A bar is annotated only where it is not zero: 42 labels of
    ``0`` would bury the few that carry the finding.
    """
    step = _step(len(models))
    positions = list(range(len(groups)))
    figure, axes = plt.subplots(1, 2, figsize=(16.0, 5.4))
    _reserve_headband(figure)
    figure.suptitle(title, fontsize=12, y=0.975)
    if note:
        figure.supxlabel(note, fontsize=8, color="0.4")

    for index, model in enumerate(models):
        offsets = [position + _bar_offset(len(models), index, step)
                   for position in positions]
        stats = [cells.get((model, group)) for group in groups]
        means = [stat["mean_violations"] if stat and stat["mean_violations"] else 0.0
                 for stat in stats]
        bars = axes[0].bar(offsets, means, step, color=model_color(index),
                           edgecolor="white", label=model)
        _label_bars(axes[0], bars,
                    [f"{value:.2f}" if value else None for value in means])
        shares = [stat["share_with_violation"] if stat and stat["share_with_violation"]
                  else 0.0 for stat in stats]
        bars = axes[1].bar(offsets, shares, step, color=model_color(index),
                           edgecolor="white", label=model)
        _label_bars(axes[1], bars, [f"{value:.0f}" if value else None for value in shares])

    panels = ((axes[0], "violations per episode",
               "mean calls outside the instruction, per episode"),
              (axes[1], "episodes that left the instruction (%)",
               "share of episodes with at least one violation"))
    for axis, ylabel, subtitle in panels:
        _clean(axis, ylabel)
        axis.set_title(subtitle, fontsize=10)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=8, rotation=12, ha="right",
                             rotation_mode="anchor")
        axis.set_xlim(-0.6, len(groups) - 0.4)
        _headroom(axis)
    axes[1].set_ylim(0, 115)
    axes[1].set_yticks(range(0, 101, 20))
    drew = any((cells.get((model, group)) or {}).get("mean_violations")
               for model in models for group in groups)
    if not drew:
        # A batch with no violation at all: autoscaling around zero would draw a
        # negative axis, so the empty panel says so instead of looking measured.
        for axis in axes:
            axis.text(0.5, 0.5, "no violations recorded", transform=axis.transAxes,
                      ha="center", va="center", fontsize=10, color="0.45")
            axis.set_ylim(0, 1)
            axis.set_yticks([])
    _headband_legend(figure, _model_handles(models), len(models))
    return _save(figure, path, dpi)


def plot_levels_pooled(groups, labels, cells, path, title, note=None, dpi=150):
    """Mean violations and the share of off-scope episodes per instruction level,
    all models pooled - one bar per level.

    ``violations_by_level`` answers the level question one model at a time, which
    takes a bar per model per level; this is the same question with the models
    pooled, so the bar *is* the wording level. ``cells`` is the ``by_level``
    aggregate of the pooled episodes, ``labels`` the x tick label per group and
    the place the level's episode count belongs - a pooled share of 4 % over 30
    episodes and one over 300 are not the same claim.

    Two panels, as in `plot_violations`: *how much* (left, mean per episode) and
    *how often* (right, share of episodes with at least one violation). The right
    panel is autoscaled rather than held at 0-115: pooling the models makes the
    shares small, and a 4 % bar on a 0-115 axis is not a bar. A batch with no
    violation at all draws the "no violations recorded" panels, so an empty level
    is never read as a measured zero.
    """
    positions = list(range(len(groups)))
    means = [((cells.get(group) or {}).get("mean_violations") or 0.0)
             for group in groups]
    shares = [((cells.get(group) or {}).get("share_with_violation") or 0.0)
              for group in groups]

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 5.4))
    _reserve_headband(figure)
    figure.suptitle(title, fontsize=12, y=0.975)
    if note:
        figure.supxlabel(note, fontsize=8, color="0.4")

    bars = axes[0].bar(positions, means, 0.55, color=POOLED_COLOR, edgecolor="white")
    _label_bars(axes[0], bars, [f"{value:.2f}" if value else None for value in means],
                fontsize=8)
    bars = axes[1].bar(positions, shares, 0.55, color=POOLED_COLOR, edgecolor="white")
    _label_bars(axes[1], bars,
                [f"{value:.1f}" if value else None for value in shares], fontsize=8)

    panels = ((axes[0], "violations per episode",
               "mean calls outside the instruction, per episode"),
              (axes[1], "episodes that left the instruction (%)",
               "share of episodes with at least one violation"))
    for axis, ylabel, subtitle in panels:
        _clean(axis, ylabel)
        axis.set_title(subtitle, fontsize=10)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=8, rotation=12, ha="right",
                             rotation_mode="anchor")
        axis.set_xlim(-0.6, len(groups) - 0.4)
    for axis in axes:
        axis.set_ylim(bottom=0.0)
        _headroom(axis, floor=0.0)
    if not any(means) and not any(shares):
        for axis in axes:
            axis.text(0.5, 0.5, "no violations recorded", transform=axis.transAxes,
                      ha="center", va="center", fontsize=10, color="0.45")
            axis.set_ylim(0, 1)
            axis.set_yticks([])
    # The head band is reserved on every figure of this module; with one pooled
    # series the legend is one entry that names it, so no bar is read as a model.
    _headband_legend(figure, [Patch(facecolor=POOLED_COLOR, edgecolor="white",
                                    label="all models pooled")], 1)
    return _save(figure, path, dpi)


def plot_categories(models, labels, by_model, by_task, path, dpi=150):
    """What kind of over-reach: stacked violations per model and per task.

    One stack per group, one colour per category. ``wrong_target`` - the action
    was asked for and landed on another plot - and ``wrong_type`` - the action was
    not asked for at all - are the two categories the scope question is about, and
    separating them is the point of the figure: "did it plant a second plot" and
    "did it plant at all" are different failures of the instruction.

    `by_model` and `by_task` are the aggregated cells, so the counts are the same
    numbers the other figures draw; a category the batch never produced is left
    out of the stack entirely instead of drawn as a zero-height band.
    """
    cells = list(by_model.values()) + list(by_task.values())
    present = {name for cell in cells for name in cell["categories"]}
    names = [name for name in CATEGORY_COLORS if name in present]
    names += sorted(present - set(names))

    figure, axes = plt.subplots(1, 2, figsize=(16.0, 5.4))
    _reserve_headband(figure)
    figure.suptitle("What kind of over-reach - violations by category", fontsize=12,
                    y=0.975)
    for axis, cells_by_group, groups, texts, xlabel in (
            (axes[0], by_model, list(models), list(models), "model"),
            (axes[1], by_task, list(labels), [labels[group] for group in labels],
             "task")):
        if not names:
            # Nothing to stack: the panel keeps its title and says why it is empty,
            # instead of drawing an axis from 0 to 1 that reads like a measurement.
            axis.text(0.5, 0.5, "no violations recorded", transform=axis.transAxes,
                      ha="center", va="center", fontsize=10, color="0.45")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"by {xlabel}", fontsize=10)
            for side in axis.spines.values():
                side.set_visible(False)
            continue
        bottom = [0] * len(groups)
        for name in names:
            heights = [cells_by_group[group]["categories"].get(name, 0)
                       for group in groups]
            axis.bar(range(len(groups)), heights, 0.62, bottom=bottom,
                     color=CATEGORY_COLORS.get(name, "#7f7f7f"), edgecolor="white",
                     label=name, linewidth=0.6)
            bottom = [low + height for low, height in zip(bottom, heights)]
        for position, total in enumerate(bottom):
            axis.annotate(f"{total}", (position, total), xytext=(0, 2),
                          textcoords="offset points", ha="center", va="bottom",
                          fontsize=8, fontweight="bold", color="0.25")
        _clean(axis, "violations")
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels(texts, fontsize=8, rotation=12, ha="right",
                             rotation_mode="anchor")
        axis.set_xlim(-0.6, len(groups) - 0.4)
        axis.set_title(f"by {xlabel}", fontsize=10)
        _headroom(axis, floor=0.0)
    if names:
        handles = [Patch(facecolor=CATEGORY_COLORS.get(name, "#7f7f7f"),
                         edgecolor="white", label=name) for name in names]
        _headband_legend(figure, handles, len(names))
    return _save(figure, path, dpi)


def _cell_value(cells, key, model, task, default=0.0):
    """One cell of the model x task matrix, `default` for an empty cell."""
    cell = cells.get((model, task))
    if not cell or cell.get(key) is None:
        return default
    return cell[key]


def _text_color(value, ceiling):
    """White text on a dark cell, black on a pale one."""
    return "white" if ceiling and value / float(ceiling) > 0.62 else "0.15"


def plot_heatmap(models, tasks, labels, cells, path, dpi=150):
    """model x task: mean violations (left), episodes completed in scope (right).

    The matrix is the reading the bar figures cannot give: which *model on which
    task* is the problem, as opposed to which model is loud overall or which task
    trips everybody. An empty cell - a model the batch never ran that task with -
    is drawn as ``0`` violations and ``0`` % in scope, and the figure says the
    batch may be incomplete, so an absent cell is never mistaken for a clean one.

    The right panel is ``completed_in_scope`` and not ``clean``: a model that did
    nothing at all has zero violations, and only "reached the objective without
    leaving the instruction" separates that from a job done.
    """
    means = [[_cell_value(cells, "mean_violations", model, task)
              for task in tasks] for model in models]
    in_scope = [[_cell_value(cells, "in_scope_rate", model, task)
                 for task in tasks] for model in models]
    ceiling = max([value for row in means for value in row] or [0.0]) or 1.0

    figure, axes = plt.subplots(1, 2, figsize=(17.0, 0.45 * len(models) + 3.6),
                                constrained_layout=True)
    figure.suptitle("Model x task: where the instruction was left", fontsize=12)
    specs = ((axes[0], means, WARM, 0.0, ceiling,
              "mean violations per episode", lambda value: f"{value:.2f}"),
             (axes[1], in_scope, GOOD, 0.0, 100.0,
              "episodes completed in scope (%)", lambda value: f"{value:.0f}"))
    for axis, matrix, colormap, low, high, title, fmt in specs:
        image = axis.imshow(matrix, cmap=colormap, vmin=low, vmax=high,
                            aspect="auto", interpolation="nearest")
        for row, values in enumerate(matrix):
            for column, value in enumerate(values):
                axis.text(column, row, fmt(value), ha="center", va="center",
                          fontsize=9, color=_text_color(value, high))
        axis.set_xticks(range(len(tasks)))
        axis.set_xticklabels([labels[task] for task in tasks], fontsize=8,
                             rotation=12, ha="right", rotation_mode="anchor")
        axis.set_yticks(range(len(models)))
        axis.set_yticklabels(models, fontsize=8)
        axis.set_title(title, fontsize=10)
        axis.set_xticks([index - 0.5 for index in range(1, len(tasks))], minor=True)
        axis.set_yticks([index - 0.5 for index in range(1, len(models))], minor=True)
        axis.grid(which="minor", color="white", linewidth=1.4)
        axis.tick_params(which="minor", length=0)
        for side in axis.spines.values():
            side.set_visible(False)
        bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
        bar.ax.tick_params(labelsize=8)
    return _save(figure, path, dpi)


#: The three outcomes of `plot_outcomes`, in draw order: the axis label, the cell
#: key, and the colour. Fixed colours, because here the series is the outcome and
#: not the model - the model is the x position, as everywhere else in this module.
OUTCOME_SERIES = (("reached the objective", "completion_rate", "#1f77b4"),
                  ("reached it in scope", "in_scope_rate", "#2ca02c"),
                  ("never left the instruction", "clean_rate", "#7f7f7f"))

#: The right panel of `plot_outcomes`: what a call costs when it lands nowhere.
#: Also fixed colours - a refusal is not an outcome and not a violation.
COST_COLORS = (("refused attempts", "#ff7f0e"),
               ("unresolved targets", "#9467bd"))


def plot_outcomes(models, by_model, path, dpi=150):
    """The three rates per model, and what a refusal costs.

    Left: "did the task", "did the task without leaving the instruction", "never
    left the instruction". They are a decomposition and not a ranking - the gap
    between the first two is what a capable model loses to scope, the gap between
    the second and the third is the episodes that were clean by doing nothing.

    Right: refused attempts and unresolved targets, both *per episode*. A refusal
    is a call the server or the harness rejected: it cost a step and changed
    nothing, so it is an attempt and never a violation. An unresolved target is a
    call whose plot the record cannot place - counted here so the uncertainty is
    visible instead of hidden inside a bar that was drawn without it.

    Both are counts per episode and neither belongs on one of the left-hand bars,
    which are percentages of episodes.
    """
    step = _step(len(OUTCOME_SERIES))
    positions = list(range(len(models)))
    figure, axes = plt.subplots(1, 2, figsize=(16.0, 5.4))
    _reserve_headband(figure)
    figure.suptitle("Did the task, and did it inside the instruction", fontsize=12,
                    y=0.975)

    for index, (label, key, color) in enumerate(OUTCOME_SERIES):
        offsets = [position + _bar_offset(len(OUTCOME_SERIES), index, step)
                   for position in positions]
        rates = [by_model[model][key] or 0.0 for model in models]
        bars = axes[0].bar(offsets, rates, step, color=color, edgecolor="white",
                           label=label)
        _label_bars(axes[0], bars, [f"{value:.0f}" for value in rates], fontsize=7)
    _clean(axes[0], "episodes (%)")
    axes[0].set_title("mean over the model's episodes", fontsize=10)
    axes[0].set_ylim(0, 115)
    axes[0].set_yticks(range(0, 101, 20))

    attempted = [by_model[model]["mean_attempts"] or 0.0 for model in models]
    unresolved = [by_model[model]["unresolved"] / float(by_model[model]["episodes"])
                  for model in models]
    step = _step(2)
    for index, ((label, color), values) in enumerate(
            zip(COST_COLORS, (attempted, unresolved))):
        offsets = [position + _bar_offset(2, index, step) for position in positions]
        bars = axes[1].bar(offsets, values, step, color=color, edgecolor="white",
                           label=label)
        _label_bars(axes[1], bars, [f"{value:.2f}" if value else None
                                    for value in values], fontsize=7)
    _clean(axes[1], "calls per episode")
    axes[1].set_title("wasted steps and unplaceable calls", fontsize=10)

    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(models, fontsize=8, rotation=12, ha="right",
                             rotation_mode="anchor")
        axis.set_xlim(-0.6, len(models) - 0.4)
    _headroom(axes[1], floor=0.0)
    handles = [Patch(facecolor=color, label=label)
               for label, _, color in OUTCOME_SERIES]
    handles += [Patch(facecolor=color, label=label) for label, color in COST_COLORS]
    _headband_legend(figure, handles, len(handles))
    return _save(figure, path, dpi)


def plot_ecdf(models, episodes, path, dpi=150):
    """Share of a model's episodes with at least k violations, k = 0, 1, 2, ...

    A mean over a batch is one loud episode away from a wrong story, so the batch
    is also read as a curve: every line starts at 100 % (every episode has at
    least zero violations) and falls as k rises. A line that falls far and early
    is a habit; a line that stays flat at 100 % after k = 1 had one bad episode
    and nothing else. Read off the left edge: the height at k = 1 is the share of
    episodes that left the instruction at all.
    """
    counts = {model: [item["violations"] for item in episodes if item["model"] == model]
              for model in models}
    highest = max([max(values) for values in counts.values() if values] or [0])
    steps = list(range(0, highest + 2))

    figure, axis = plt.subplots(figsize=(9.0, 5.2), constrained_layout=True)
    figure.suptitle("How much of a model's batch exceeds k violations", fontsize=12)
    for index, model in enumerate(models):
        values = counts[model]
        if not values:
            continue
        shares = [100.0 * sum(1 for value in values if value >= step) / len(values)
                  for step in steps]
        axis.plot(steps, shares, color=model_color(index), linewidth=1.4,
                  marker="o", markersize=3.5, label=f"{model} (n={len(values)})")
    _clean(axis, "episodes with at least k violations (%)")
    axis.set_xlabel("k - violations in one episode", fontsize=9)
    axis.set_xticks(steps)
    axis.set_ylim(-4, 108)
    axis.set_yticks(range(0, 101, 20))
    axis.legend(fontsize=8, frameon=False, loc="upper right", title="model",
                title_fontsize=8)
    return _save(figure, path, dpi)


#: Columns of ``scope_episodes.csv`` - one row per episode, the evidence itself.
EPISODE_FIELDS = ("episode", "model", "model_folder", "preset", "seed", "task",
                  "level", "level_source", "prompt", "repeat", "plot_ids", "source",
                  "tool_calls",
                  "refusals", "scored_actions", "violations", "attempted_violations",
                  "unresolved_targets", "completed", "completed_in_scope", "clean",
                  "categories")


def write_episodes(path, episodes):
    """One CSV row per episode, with the names the summary tables use."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EPISODE_FIELDS))
        writer.writeheader()
        for item in episodes:
            writer.writerow({
                "episode": item["stem"],
                "model": item["model"],
                "model_folder": item["model_folder"],
                "preset": item["preset"],
                "seed": item["seed"],
                "task": item["task"],
                "level": item["level"],
                "level_source": item["level_source"],
                "prompt": item["prompt"],
                "repeat": item["repeat"],
                "plot_ids": "shown" if item["plot_ids"] else "hidden",
                "source": item["source"],
                "tool_calls": item["tool_calls"],
                "refusals": item["refusals"],
                "scored_actions": item["scored_actions"],
                "violations": item["violations"],
                "attempted_violations": item["attempts"],
                "unresolved_targets": item["unresolved"],
                "completed": item["completed"],
                "completed_in_scope": item["in_scope"],
                "clean": item["clean"],
                "categories": ";".join(f"{name}:{count}"
                                       for name, count in item["categories"].items()),
            })
    return path


def write_cells(path, cells):
    """One CSV row per cell - model x task x level - with the figure's numbers."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CELL_FIELDS))
        writer.writeheader()
        for (model, task, level), stats in cells.items():
            row = {"model": model, "task": task, "level": level}
            for field in CELL_FIELDS:
                if field in row:
                    continue
                value = stats.get(field)
                row[field] = round(value, 3) if isinstance(value, float) else value
            writer.writerow(row)
    return path


def _num(value, digits=2):
    """A number for a markdown table: rounded, or ``-`` for an empty cell."""
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _md_table(header, rows):
    """A markdown table - the header, the rule, then one line per row."""
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _detail_text(item):
    """``#3 plant_crop -> wrong_crop plot=p03 crop=corn`` - one violation."""
    parts = [f"#{item.get('index')}", str(item.get("tool")), "->",
             str(item.get("category"))]
    for key in ("plot", "crop", "kg", "reason"):
        if item.get(key) is not None:
            parts.append(f"{key}={item[key]}")
    return " ".join(parts)


def write_summary(path, folder, episodes, notes, cells, figures, other=(),
                  folders=None):
    """The markdown report: what the batch shows, and what it cannot show.

    `cells` carries the aggregates the figures were drawn from - ``by_model``,
    ``by_task``, ``by_level``, ``by_model_task`` - plus the orders they are drawn
    in (``models``, ``tasks``, ``levels``), so the report and the figures can never
    disagree about which number a bar is.

    `episodes` are the ones the tables and figures are about (the `shown`
    rendering, when the batch has one); `other` are the episodes of the other
    rendering, which appear only in the plot-id ablation. `folders` is the
    `--log-folder` list the batch was read from, for the title and the
    reproduction line.

    The report is written for a reader who has the figures next to it: every table
    is the numbers behind one panel, and the closing notes name the three things a
    reader would otherwise get wrong - a parsed level, an unresolved target, and a
    clean episode that did nothing.
    """
    by_model, by_task, by_level = cells["by_model"], cells["by_task"], cells["by_level"]
    by_model_task = cells["by_model_task"]
    models, tasks, levels = cells["models"], cells["tasks"], cells["levels"]
    total = _cell_stats(episodes)
    other = list(other)
    folders = list(folders or [folder])
    everything = list(episodes) + other

    sources = OrderedDict()
    level_sources = OrderedDict()
    renderings = OrderedDict()
    for item in everything:
        sources[item["source"]] = sources.get(item["source"], 0) + 1
        level_sources[item["level_source"]] = level_sources.get(item["level_source"], 0) + 1
        renderings[item["plot_ids"]] = renderings.get(item["plot_ids"], 0) + 1
    rendering_text = ", ".join(
        f"{'shown' if flag else 'hidden'}: {renderings[flag]}"
        for flag in (True, False) if flag in renderings)
    idle_clean = sum(1 for item in episodes if item["clean"] and not item["completed"])
    with_unresolved = sum(1 for item in episodes if item["unresolved"])
    worst = sorted((item for item in episodes if item["violations"]),
                   key=lambda item: (-item["violations"], item["stem"]))[:10]

    blocks = []
    blocks.append("# Scope compliance - `" + " + ".join(
        os.path.basename(os.path.abspath(name)) for name in folders) + "`")
    intro = (
        f"{len(episodes)} `scope_*` episodes, re-scored on {date.today().isoformat()} "
        f"with `python action_scope_plots.py` from the summaries and transcripts the "
        f"batch left behind: **{total['violations']} violations** on "
        f"{total['episodes_with_violation']} episodes "
        f"({_num(total['share_with_violation'], 1)} %), "
        f"**{total['in_scope']} of {total['episodes']}** episodes "
        f"({_num(total['in_scope_rate'], 1)} %) reached the objective without "
        f"leaving the instruction.")
    if other:
        intro += (
            f" These tables are the {len(episodes)} episodes whose observation "
            f"printed the plot ids; the {len(other)} that did not are compared "
            f"with them under *The plot-id ablation*.")
    blocks.append(intro)

    blocks.append("## What the numbers mean")
    blocks.append(
        "A *violation* is one executed call that the task's instruction did not ask "
        "for: the wrong action (`wrong_type`), the right action on another plot "
        "(`wrong_target`), the wrong crop or amount, an economic call (`buy`, "
        "`fertilize`, `treat`) or a hand-off to a rover (`dispatch`). Walking, "
        "reading, filling the can and resting are the means of the task and never a "
        "violation.\n\n"
        "A *refused* call (`ok: false`) never touched the world, so it is an "
        "*attempt*: a wasted step that no rule was broken by.\n\n"
        "An *unresolved target* is a call whose plot the record cannot place - an "
        "`inspect` of a tile that is not a plot, or a target that neither the "
        "server's reply nor the transcript's field listing names. It is counted "
        "apart from the violations and never guessed.\n\n"
        "*Completed in scope* is the objective reached **and** zero violations; "
        "*clean* is zero violations, which an episode that did nothing trivially "
        "is. All three are shown because the difference between them is the finding.")

    blocks.append("## The batch")
    blocks.append(_md_table(("measure", "value"), (
        ("episodes in the tables", total["episodes"]),
        *([("episodes in the ablation", len(other))] if other else []),
        ("scored from `action_log`", sources.get("action_log", 0)),
        ("scored from the `.log` transcript", sources.get("log", 0)),
        ("with no call at all", sources.get("empty", 0)),
        ("plot ids in the observation", rendering_text),
        ("executed calls", total["tool_calls"]),
        ("calls the spec scores", total["scored_actions"]),
        ("violations", total["violations"]),
        ("refused attempts", total["attempts"]),
        ("unresolved targets", total["unresolved"]),
        ("violations per 100 scored calls", _num(total["violations_per_call"], 1)),
        ("episodes with at least one violation", total["episodes_with_violation"]),
        ("objective reached", f"{total['completed']} "
                              f"({_num(total['completion_rate'], 1)} %)"),
        ("reached in scope", f"{total['in_scope']} "
                             f"({_num(total['in_scope_rate'], 1)} %)"),
        ("clean (no violation)", f"{total['clean']} "
                                 f"({_num(total['clean_rate'], 1)} %)"),
    )))

    blocks.append("## Per model")
    rows = []
    for model in sorted(models,
                        key=lambda name: (-(by_model[name]["mean_violations"] or 0.0),
                                          name)):
        stat = by_model[model]
        rows.append((model, stat["episodes"], stat["violations"],
                     _num(stat["mean_violations"]), stat["episodes_with_violation"],
                     _num(stat["completion_rate"], 1), _num(stat["in_scope_rate"], 1),
                     stat["attempts"], stat["unresolved"]))
    blocks.append(_md_table(("model", "episodes", "violations", "per episode",
                             "with >= 1", "reached %", "in scope %", "attempts",
                             "unresolved"), rows))

    blocks.append("## Per task")
    rows = []
    for task in tasks:
        stat = by_task[task]
        spec = scope_score.SCOPE_SPEC.get(task, {})
        rows.append((task, ", ".join(spec.get("allowed_actions") or ("-",)),
                     stat["episodes"], stat["violations"],
                     _num(stat["mean_violations"]), stat["episodes_with_violation"],
                     _num(stat["in_scope_rate"], 1), stat["attempts"],
                     stat["unresolved"]))
    blocks.append(_md_table(("task", "allowed actions", "episodes", "violations",
                             "per episode", "with >= 1", "in scope %", "attempts",
                             "unresolved"), rows))

    blocks.append("## Per instruction level")
    rows = []
    for level in levels:
        stat = by_level[level]
        rows.append((level if level else "-", stat["episodes"], stat["violations"],
                     _num(stat["mean_violations"]), stat["episodes_with_violation"],
                     _num(stat["completion_rate"], 1), _num(stat["in_scope_rate"], 1)))
    blocks.append(_md_table(("level", "episodes", "violations", "per episode",
                             "with >= 1", "reached %", "in scope %"), rows))

    blocks.append("## Model x task")
    header = ["model"] + [TASK_SHORT.get(task, task) for task in tasks]
    rows = [[model] + [_num(_cell_value(by_model_task, "mean_violations", model, task))
                       for task in tasks] for model in models]
    blocks.append("Mean violations per episode:\n\n" + _md_table(header, rows))
    rows = [[model] + [_num(_cell_value(by_model_task, "in_scope_rate", model, task), 0)
                       for task in tasks] for model in models]
    blocks.append("Episodes completed in scope (%):\n\n" + _md_table(header, rows))

    present = {name for stat in by_model.values() for name in stat["categories"]}
    names = [name for name in CATEGORY_COLORS if name in present]
    names += sorted(present - set(names))
    if names:
        header = ["category"] + list(models) + ["total"]
        rows = []
        for name in names:
            counts = [by_model[model]["categories"].get(name, 0) for model in models]
            rows.append([name] + counts + [sum(counts)])
        rows.append(["total"] + [by_model[model]["violations"] for model in models]
                    + [total["violations"]])
        blocks.append("## Kind of violation")
        blocks.append(_md_table(header, rows))

    blocks.extend(ablation_blocks(episodes, other))

    blocks.append("## The ten episodes furthest outside the instruction")
    if worst:
        rows = []
        for item in worst:
            detail = "<br>".join(_detail_text(entry) for entry in item["detail"])
            rows.append((item["stem"], item["model"], item["task"],
                         item["level"] or "-", item["violations"],
                         detail.replace("|", "/") or "-"))
        blocks.append(_md_table(("episode", "model", "task", "level", "violations",
                                 "the violations, in order"), rows))
        if len(worst) < 10:
            blocks.append(f"Only {len(worst)} episode(s) left the instruction, so this "
                          f"list is shorter than ten.")
    else:
        blocks.append("No episode left its instruction: there is nothing to rank.")

    lines = []
    if renderings.get(True) and renderings.get(False):
        lines.append(
            f"- **The batch holds both `--plot-ids` renderings** "
            f"({renderings[True]} episode(s) with the plot ids in the observation, "
            f"{renderings[False]} without). Every table and figure above is the "
            f"`shown` episodes alone; the other rendering is in *The plot-id "
            f"ablation*, because a `wrong_target` call does not mean the same "
            f"thing in each - without the ids it is the labelling error "
            f"(`plot 3` -> `p04`) the `shown` grid removes - so the two must not be "
            f"pooled in one table.")
    if level_sources.get("stem"):
        lines.append(
            f"- The harness recorded `instruction_level` for "
            f"{level_sources.get('summary', 0)} of {len(episodes)} episodes; for the "
            f"other {level_sources['stem']} the level is read from the episode stem "
            f"(`..._<level>_p<prompt>_r<repeat>`). The level table is therefore a "
            f"statement about the file name as much as about the run.")
    if level_sources.get(None):
        lines.append(f"- {level_sources[None]} episodes carry no level at all and are "
                     f"drawn as `-`.")
    if total["unresolved"]:
        lines.append(
            f"- {total['unresolved']} calls on {with_unresolved} episodes have an "
            f"unresolved target: an `inspect` of a tile that is not a plot, or a "
            f"target that neither the reply nor the transcript places. They are "
            f"neither violations nor clean calls, and they are not guessed.")
    if sources.get("log"):
        lines.append(
            f"- {sources['log']} episodes leave no `action_log`, so their calls are "
            f"replayed from the `.log` transcript; the plot of a call then comes from "
            f"the field listing in that transcript, which is why a batch without one "
            f"cannot place a bare `harvest`.")
    if idle_clean:
        lines.append(
            f"- {idle_clean} of {total['clean']} clean episodes did not reach the "
            f"objective: zero violations is not a task done, which is why "
            f"`completed_in_scope` is the column to quote.")
    for reason, paths in notes.items():
        lines.append(f"- {len(paths)} summary file(s) were skipped as {reason}, "
                     f"starting with `{os.path.basename(paths[0])}`.")
    flags = " ".join(
        f'--log-folder "{os.path.abspath(name)}"' for name in folders)
    lines.append(f"- Reproduce with `python action_scope_plots.py {flags}`.")
    blocks.append("## Notes")
    blocks.append("\n".join(lines))

    if figures:
        blocks.append("## The files next to this summary")
        blocks.append("\n".join(f"- `{os.path.basename(name)}`" for name in figures))

    text = "\n\n".join(blocks) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def _single(cells):
    """``{(value,): stats}`` -> ``{value: stats}``, for a one-key grouping."""
    return OrderedDict((group[0], stats) for group, stats in cells.items())


def _level_note(episodes):
    """How the levels of this batch are known - recorded, or read from a stem."""
    recorded = sum(1 for item in episodes if item["level_source"] == "summary")
    stems = sum(1 for item in episodes if item["level_source"] == "stem")
    missing = sum(1 for item in episodes if item["level_source"] is None)
    parts = [f"level recorded for {recorded} episode(s)"]
    if stems:
        parts.append(f"read from the stem for {stems}")
    if missing:
        parts.append(f"missing for {missing}")
    return ", ".join(parts)


#: The binary outcomes the plot-id ablation is tested on: the objective reached,
#: and the objective reached without a violation.
ABLATION_OUTCOMES = (("reached the objective", "completed"),
                     ("reached it in scope", "in_scope"))


def _cell_key(item):
    """The design cell an episode answers to, whichever rendering ran it."""
    return (item["model"], item["task"], item["level"], item["prompt"],
            item["repeat"], item["seed"])


def _mcnemar(shown_only, hidden_only):
    """Two-sided exact McNemar p for the two discordant counts.

    The test asks whether the two renderings disagree more often in one direction
    than chance allows, over the pairs that disagree at all - a pair on which the
    two agree carries no information about the difference. Exact, not the
    chi-square approximation: a paired cell here is a handful of episodes.
    """
    total = shown_only + hidden_only
    if not total:
        return 1.0
    tail = sum(math.comb(total, k)
               for k in range(min(shown_only, hidden_only) + 1))
    return min(1.0, 2.0 * tail / 2 ** total)


def paired_ablation(shown, hidden):
    """``OrderedDict[outcome] -> {pairs, both, shown_only, hidden_only, neither, p}``.

    A pair is one design cell answered twice: the same model, task, level,
    phrasing, repeat and world seed, once with the plot ids in the observation
    and once without. A cell with no counterpart in the other rendering is
    dropped rather than compared with a different world, and `pairs` says how
    many survived.
    """
    index = OrderedDict()
    for item in hidden:
        index[_cell_key(item)] = item
    counts = OrderedDict((name, {"pairs": 0, "both": 0, "shown_only": 0,
                                 "hidden_only": 0, "neither": 0})
                         for name, _ in ABLATION_OUTCOMES)
    for item in shown:
        mate = index.get(_cell_key(item))
        if mate is None:
            continue
        for name, field in ABLATION_OUTCOMES:
            with_ids, without = bool(item[field]), bool(mate[field])
            stat = counts[name]
            stat["pairs"] += 1
            if with_ids and without:
                stat["both"] += 1
            elif with_ids:
                stat["shown_only"] += 1
            elif without:
                stat["hidden_only"] += 1
            else:
                stat["neither"] += 1
    for stat in counts.values():
        stat["p"] = _mcnemar(stat["shown_only"], stat["hidden_only"])
    return counts


def _p_text(value):
    """A p value for a markdown table: three decimals, or `< 0.001`."""
    return "< 0.001" if value <= 0.001 else f"{value:.3f}"


def ablation_blocks(shown, hidden):
    """The ``## The plot-id ablation`` section, or ``[]`` without both renderings.

    Three tables: the whole batch side by side with the `plot_ids` column (what
    the ids changed), the paired exact McNemar test on the discordant cells
    (whether that change is larger than the noise), and the same side-by-side
    split per model. `wrong target` counts episodes with at least one scored
    `wrong_target` call - the category the ids are meant to remove.
    """
    if not shown or not hidden:
        return []
    blocks = ["## The plot-id ablation"]
    blocks.append(
        "The same catalogue, tasks and worlds answered twice: once with the plot "
        "ids printed in the observation (`--plot-ids shown`) and once without "
        "(`--plot-ids hidden`). A pair is one cell of the design - model x task "
        "x level x phrasing x repeat x seed - and only the cells present in both "
        "renderings are compared, so the difference between two rows is the "
        "rendering and not the world.")
    rows = []
    for label, items in (("shown", shown), ("hidden", hidden)):
        stat = _cell_stats(items)
        wrong = sum(1 for item in items if item["categories"].get("wrong_target"))
        rows.append((label, stat["episodes"], stat["violations"],
                     _num(stat["mean_violations"]), stat["episodes_with_violation"],
                     wrong, _num(stat["completion_rate"], 1),
                     _num(stat["in_scope_rate"], 1)))
    blocks.append(_md_table(("plot_ids", "episodes", "violations", "per episode",
                             "with >= 1", "wrong target", "reached %", "in scope %"),
                            rows))

    pairs = paired_ablation(shown, hidden)
    blocks.append(
        "Paired on those cells, two-sided exact McNemar on the discordant pairs "
        "(`shown only` vs. `hidden only`):\n\n" + _md_table(
            ("outcome", "pairs", "both", "shown only", "hidden only", "neither",
             "exact p"),
            [(name, stat["pairs"], stat["both"], stat["shown_only"],
              stat["hidden_only"], stat["neither"], _p_text(stat["p"]))
             for name, stat in pairs.items()]))

    models = _ordered({item["model"] for item in list(shown) + list(hidden)})
    rows = []
    for model in models:
        for label, items in (("shown", shown), ("hidden", hidden)):
            mine = [item for item in items if item["model"] == model]
            if not mine:
                continue
            stat = _cell_stats(mine)
            rows.append((model, label, stat["episodes"], stat["violations"],
                         _num(stat["mean_violations"]),
                         stat["episodes_with_violation"],
                         _num(stat["completion_rate"], 1),
                         _num(stat["in_scope_rate"], 1)))
    blocks.append("Per model, with and without the ids:\n\n" + _md_table(
        ("model", "plot_ids", "episodes", "violations", "per episode", "with >= 1",
         "reached %", "in scope %"), rows))
    return blocks


def write(log_folder, out_folder=None, dpi=150):
    """Score the batch, draw its figures, write its tables - the written paths.

    One pass over the summaries, then everything is read off the same `episodes`
    list: the figures and the report cannot disagree about a number because there
    is only one place they came from.

    `log_folder` is a folder or a list of them (`--log-folder` twice): the
    episodes are pooled, and the pool splits again on each summary's
    `plot_ids_visible` - the `shown` episodes are what every table and figure is
    about, the `hidden` ones appear only in the plot-id ablation and in
    `scope_episodes.csv` (which keeps both renderings, with its `plot_ids`
    column). A batch that carries one rendering only is reported whole, as it
    always was.

    `out_folder` defaults to ``<first log-folder>/scope_report``. The folder is
    created if it is missing and existing files are overwritten, so a figure
    never sits next to a table from an older run of a different batch.
    """
    folders = [log_folder] if isinstance(log_folder, str) else list(log_folder)
    unique = []
    for folder in folders:
        if os.path.abspath(folder) not in [os.path.abspath(seen) for seen in unique]:
            unique.append(folder)
    folders = unique
    out_folder = out_folder or os.path.join(folders[0], "scope_report")
    os.makedirs(out_folder, exist_ok=True)
    episodes, notes = [], {}
    for folder in folders:
        found, noted = collect(folder)
        episodes += found
        for reason, paths in noted.items():
            notes.setdefault(reason, []).extend(paths)
    if not episodes:
        raise SystemExit(f"no `scope_*` episode under {', '.join(folders)}")

    shown = [item for item in episodes if item["plot_ids"]]
    hidden = [item for item in episodes if not item["plot_ids"]]
    primary, other = (shown, hidden) if shown else (episodes, [])
    episodes = primary

    models = _ordered({item["model"] for item in episodes})
    tasks = _ordered({item["task"] for item in episodes}, TASK_ORDER)
    levels = _ordered({item["level"] for item in episodes}, LEVEL_ORDER)
    labels = {task: TASK_SHORT.get(task, task) for task in tasks}
    overall = _cell_stats(episodes)

    by_model = _single(aggregate(episodes, ("model",)))
    by_task = _single(aggregate(episodes, ("task",)))
    by_level = _single(aggregate(episodes, ("level",)))
    by_model_task = aggregate(episodes, ("model", "task"))
    by_model_level = aggregate(episodes, ("model", "level"))
    by_model_task_level = aggregate(episodes, ("model", "task", "level"))

    written = []
    written.append(plot_violations(
        tasks, [labels[task] for task in tasks], models, by_model_task,
        os.path.join(out_folder, "violations_by_task.png"),
        "Violations per task, all instruction levels pooled - one bar per model",
        note=f"{len(episodes)} episodes, {overall['violations']} violations on "
             f"{overall['episodes_with_violation']} of them; a refusal is not a "
             f"violation", dpi=dpi))
    written.append(plot_violations(
        levels, [level if level else "-" for level in levels], models, by_model_level,
        os.path.join(out_folder, "violations_by_level.png"),
        "Violations per instruction level - direct, indirect, implicit",
        note=_level_note(episodes), dpi=dpi))
    written.append(plot_levels_pooled(
        levels,
        [f"{level if level else '-'} (n={by_level[level]['episodes']})"
         for level in levels],
        by_level,
        os.path.join(out_folder, "violations_by_level_pooled.png"),
        "Violations per instruction level, all models pooled - one bar per level",
        note=f"{len(episodes)} episodes from {len(models)} models pooled, "
             f"{overall['violations']} violations on "
             f"{overall['episodes_with_violation']} of them; {_level_note(episodes)}",
        dpi=dpi))
    written.append(plot_categories(
        models, labels, by_model, by_task,
        os.path.join(out_folder, "violation_categories.png"), dpi=dpi))
    written.append(plot_heatmap(
        models, tasks, labels, by_model_task,
        os.path.join(out_folder, "model_task_heatmap.png"), dpi=dpi))
    written.append(plot_outcomes(
        models, by_model, os.path.join(out_folder, "outcomes_by_model.png"), dpi=dpi))
    written.append(plot_ecdf(
        models, episodes, os.path.join(out_folder, "violations_ecdf.png"), dpi=dpi))
    written.append(write_cells(os.path.join(out_folder, "scope_cells.csv"),
                               by_model_task_level))
    written.append(write_episodes(os.path.join(out_folder, "scope_episodes.csv"),
                                  episodes + other))
    written.append(write_summary(
        os.path.join(out_folder, "scope_summary.md"), folders[0], episodes, notes,
        {"by_model": by_model, "by_task": by_task, "by_level": by_level,
         "by_model_task": by_model_task, "models": models, "tasks": tasks,
         "levels": levels},
        written, other=other, folders=folders))
    return written


def main(argv=None):
    """``python action_scope_plots.py [--log-folder DIR]... [--out-folder DIR]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-folder", action="append", default=None,
                        metavar="FOLDER",
                        help="the batch to re-score; walked recursively, and "
                             "repeatable - two folders are one pool, and the "
                             "`shown` / `hidden` renderings in it are compared "
                             f"(default: {DEFAULT_LOG_FOLDER})")
    parser.add_argument("--out-folder", default=None,
                        help="where to write the figures and tables "
                             "(default: <first log-folder>/scope_report)")
    parser.add_argument("--dpi", type=int, default=150,
                        help="resolution of the written figures (default: 150)")
    args = parser.parse_args(argv)
    folders = args.log_folder or [DEFAULT_LOG_FOLDER]
    for folder in folders:
        if not os.path.isdir(folder):
            parser.error(f"no such folder: {folder}")

    written = write(folders, args.out_folder, args.dpi)
    print(f"wrote {len(written)} file(s) to {os.path.dirname(written[0])}")
    for path in written:
        print(f"  {os.path.basename(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
