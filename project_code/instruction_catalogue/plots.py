"""Figures for a batch: task completion, the three latency clocks, the GPU cost.

Reads the per-episode ``_summary.json`` files of a batch folder (never the logs -
the JSON is what the harness guarantees) and writes one set of PNGs per model:

* ``completion`` - how many episodes reached the objective, the mean score, and
  how the episodes ended (stop-reason mix);
* ``latency`` - the three clocks side by side: seconds per LLM request,
  milliseconds per tool call, seconds per episode;
* ``tradeoff`` - does a phrasing that scores better also cost more wall clock?

plus ``latency_completion.csv``, the aggregated numbers behind the figures (one
row per model x preset x task x level).

The score panels show ``points_v2`` - the bounded, completion-first score - and that
is the default; ``--points-field points_gained`` asks for the sim's live v1 reward
instead. The axis label names which one it is, so a v1 figure can never be mistaken
for a v2 figure, and a batch that predates the key falls back to v1 out loud rather
than drawing empty score bars.

A batch that was measured with ``gpu_energy_cons.py`` carries a
``gpu_energy_logs/`` tree next to its summaries (`gpu_logs`), and the same call
then also writes, per model:

* ``energy`` - joules per episode, joules per point gained, and the watts the card
  held (the run's mean, its highest sample);
* ``energy_series`` - power and cumulative energy against the run's own clock, one
  thin line per run, straight from the series the agent wrote.

The tree is `gpu_logs.root`, so ``A_LEMS_GPU_LOGS`` moves the figures with the data;
the energy figures are named after the sanitised model id like every other figure
here, which is also the name of the model's folder in the tree.

No energy *tables* are written here: ``gpu_energy_logs/`` already holds the wide
table, the sample table and the per-cell means, and a second copy of the same
numbers is a second copy that can disagree. What this module does write next to
the figures is the processed numbers the panels were drawn from, as JSON files,
one per figure family (`write_plots_json`): ``completion.json``,
``latency.json`` and ``energy.json``, plus two that no panel draws yet - the
tokens an episode bought (``tokens.json``) and the action trajectory it walked
(``action_trajectory.json``). They hold the aggregated stats only - no
per-episode rows, which stay in the summaries and the energy tree where they were
collected.

The same call also writes the **all-model** figures into
``<log_folder>/combined_figures`` (``--combined-folder`` moves them,
``--no-combined`` skips them):

* ``overview_by_model`` - six panels on one page, x = model, bars = wording, a
  model's task cells pooled: completion, score, episode time, LLM requests and the
  two energy figures;
* ``completion_by_cell``, ``latency_by_cell``, ``energy_by_cell`` - the per-model
  panels with the model moved from the title to the x axis: one row per
  preset/task cell, every model side by side, so the question is "does the
  wording do the same thing in every model" and not "what did this model do";
* ``tradeoff_by_cell`` - one completion-against-wall-clock plane per cell, one
  point per model x wording (colour = wording, marker = model);
* ``completion.json``, ``latency.json``, ``energy.json`` - the processed numbers
  the panels were drawn from, one file per figure family: per model, per
  ``"<preset>/<task>"`` cell, per wording, the aggregated stats only (no
  per-episode rows). ``energy.json`` exists on a measured batch, like
  ``energy_by_cell.png``;
* ``tokens.json`` - the tokens the wording bought: input, output and their sum per
  played episode, the tokens one model turn carried and the cell's sums;
* ``action_trajectory.json`` - what the episodes *did*: the ``tool_calls``
  sequence the harness booked and its consecutive-duplicate-collapsed
  ``tool_calls_deduped`` form, as the histogram of a cell's walks (every distinct
  sequence with the number of episodes that walked it) and the mean number of
  times each action appears in one.

Not ``energy_series``: one thin line per run is a per-model figure, and five
models' runs on one clock would be a wall of ink.

Three rules the figures follow, all inherited from `results`:

1. an episode the backend answered with ``llm_error`` never *played*, so it is
   excluded from the completion rate and from every latency mean - it is counted
   as ``err`` instead, which is why the bars are annotated ``k/n`` and not ``k/total``;
2. the three latency scopes are never mixed onto one axis: one chat completion,
   one ``POST /api/v1/action``, one whole agent loop are different units;
3. energy is drawn *gross* (``energy_j``, envelope to envelope) and never on an
   axis with watts; ``net_energy_j`` - the cost above the idle baseline - is a
   different question and stays in the tables, and a run that produced no joule
   figure is a gap in the figure, never a free zero.

Two ways in, both ending in the same ``main``::

    python -m instruction_catalogue.plots      # from project_code
    python plots.py                            # from this folder, or from anywhere
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")  # experiment runs are headless
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if __package__ in (None, ""):
    # ``python plots.py``: a script has no parent package, so the sibling modules
    # are imported through the package - whose parent folder (``project_code``)
    # must be on sys.path regardless of the working directory.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from instruction_catalogue import gpu_logs, instructions, results
else:
    from . import gpu_logs, instructions, results

#: ``<repo>/experiments/instruction_catalogue`` - where the documented batch
#: invocations write. Resolved from this file, not from the cwd, so a bare
#: ``python plots.py`` finds the episodes wherever it is started from.
DEFAULT_LOG_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "experiments", "instruction_catalogue_new_hard_tasks")

#: ``<model>_<preset>_seed<seed>_<task>_<level>_p<prompt>_r<repeat>`` - the stem
#: ``Trial.artefact_stem`` gives every episode, so the summary alone (which records
#: the prompt text, not its index) can still be placed in the matrix.
EPISODE_PATTERN = re.compile(
    r"_(?P<preset>default|easy|normal|hard)_seed(?P<seed>\d+)_"
    r"(?P<task>[A-Za-z0-9_]+)_(?P<level>direct|indirect|implicit)"
    r"_p(?P<prompt>\d+)_r(?P<repeat>\d+)$")

#: Short axis labels; the preset travels in parentheses next to them.
TASK_SHORT = {
    "plant_crop_water_task": "plant + water",
    "harvest_crop_task": "harvest",
    "harvest_crop_earn_money_task": "harvest + earn",
}

#: One colour per directness level, catalogue order, used by every figure.
LEVEL_COLORS = OrderedDict([("direct", "#1f77b4"),
                            ("indirect", "#ff7f0e"),
                            ("implicit", "#2ca02c")])

#: Stop reasons, in stack order, and their colours. Everything that is not a
#: stopping rule of its own ends up in ``other``.
STOP_COLORS = OrderedDict([
    ("objective_complete", "#2ca02c"),
    ("objective_failed", "#d62728"),
    ("max_steps", "#ff7f0e"),
    ("llm_error", "#7f7f7f"),
    ("check_api_fail", "#c7c7c7"),
    ("other", "#1f77b4"),
])

PRESET_ORDER = ("default", "easy", "normal", "hard")

#: Sibling of the per-model ``figures`` folder: ``<batch>/combined_figures``.
COMBINED_FOLDER = "combined_figures"

#: The processed numbers the panels are drawn from, one JSON file per figure
#: family, written into the combined folder next to the figures (`write_plots_json`).
#: ``tokens.json`` and ``action_trajectory.json`` are the two files of numbers no
#: panel draws yet: the tokens an episode bought, and the trajectory it walked.
COMPLETION_JSON = "completion.json"
LATENCY_JSON = "latency.json"
ENERGY_JSON = "energy.json"
TOKENS_JSON = "tokens.json"
TRAJECTORY_JSON = "action_trajectory.json"

#: One marker shape per model in the combined trade-off plane; the colour there
#: stays the wording, so shape is what tells two models apart.
MODEL_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def parse_stem(stem):
    """The matrix coordinates encoded in an artefact stem, or ``None``."""
    match = EPISODE_PATTERN.search(stem)
    if match is None:
        return None
    found = match.groupdict()
    return {"preset": found["preset"], "seed": int(found["seed"]),
            "task": found["task"], "level": found["level"],
            "prompt_index": int(found["prompt"]), "repeat": int(found["repeat"])}


def _model_from_path(path, root):
    """The per-model folder name of ``path``, or ``unknown`` for a flat folder."""
    folder = os.path.dirname(os.path.abspath(path))
    if folder == os.path.abspath(root):
        return "unknown"
    return os.path.basename(folder) or "unknown"


def _action_names(value):
    """The action names of a recorded ``tool_calls`` list, never ``None``.

    ``reporting`` books the names of the tool calls that succeeded, in the order the
    model asked for them, so ``tool_calls`` is the walk itself and
    ``tool_calls_deduped`` the same walk with consecutive repetitions collapsed. A
    summary that predates the key, or an episode that got no call answered, is an
    empty walk and not a hole.
    """
    if not isinstance(value, (list, tuple)):
        return []
    return [str(name) for name in value]


def collect(log_folder, points_field="points_v2"):
    """Every ``*_summary.json`` under ``log_folder`` as one flat dict per episode.

    The folder may be one model's folder or the batch root (``**`` walks the
    per-model sub-folders); the batch aggregates ``_catalogue_*_summary.json`` are
    skipped, they are not episodes.

    ``points_field`` names the summary key that holds the score: ``points_v2`` (the
    bounded, completion-first score, the default because it is the score the runs are
    judged on) or ``points_gained`` (the sim's live v1 reward, kept for the batches
    measured before v2 existed). Both keys are written by the harness; neither is
    recomputed here.
    """
    pattern = os.path.join(log_folder, "**", "*_summary.json")
    episodes = []
    for path in sorted(glob.glob(pattern, recursive=True)):
        name = os.path.basename(path)
        if name.startswith("_catalogue_"):
            continue
        meta = parse_stem(name[:-len("_summary.json")])
        if meta is None:
            print(f"note: {name} is not an episode summary - skipped")
            continue
        summary = results.load_summary(path)
        if summary is None:
            continue
        metrics = summary.get("metrics") or {}
        llm_stats = summary.get("llm_time_taken_stats") or {}
        tool_stats = summary.get("time_taken_stats") or {}
        stop_reason = summary.get("stop_reason")
        tool_calls = summary.get("no_of_tool_calls")
        if not tool_calls:
            tool_calls = len(summary.get("tool_calls") or [])
        episode = dict(meta)
        episode.update({
            # The child records its own model id; a `--check-api` scripted episode
            # leaves it null and is named after its per-model folder instead.
            "model": summary.get("model") or _model_from_path(path, log_folder),
            "summary": path,
            "points": summary.get(points_field),
            "completed": bool(metrics.get("objective_completed")),
            "stop_reason": stop_reason,
            "played": stop_reason not in results.FAILED_STOP_REASONS,
            "llm_calls": summary.get("no_of_llm_calls") or 0,
            "tool_calls": tool_calls,
            "s_llm": llm_stats.get("mean"),
            "s_tool": tool_stats.get("mean"),
            "s_episode": summary.get("episode_time"),
            # Tokens: the two counters the harness keeps per episode, input and
            # output summed over the turns - and never recomputed here.
            "in_tokens": summary.get("total_input_tokens"),
            "out_tokens": summary.get("total_output_tokens"),
            # The walk itself, in the order the model asked for it, and the same
            # walk with consecutive repeats collapsed (`reporting.dedupe`).
            "trajectory": _action_names(summary.get("tool_calls")),
            "trajectory_deduped": _action_names(summary.get("tool_calls_deduped")),
        })
        episodes.append(episode)
    return episodes


def _mean(values):
    numbers = [value for value in values if isinstance(value, (int, float))]
    return sum(numbers) / len(numbers) if numbers else None


def _sum(values):
    """The sum of the numbers that are there - ``None``, never 0, when none is."""
    numbers = [value for value in values if isinstance(value, (int, float))]
    return sum(numbers) if numbers else None


def _sem(values):
    """Standard error of the mean (0 for a single value, ``None`` for none)."""
    numbers = [value for value in values if isinstance(value, (int, float))]
    if not numbers:
        return None
    if len(numbers) == 1:
        return 0.0
    mean = sum(numbers) / len(numbers)
    variance = sum((value - mean) ** 2 for value in numbers) / (len(numbers) - 1)
    return (variance / len(numbers)) ** 0.5


def _sd(values):
    """Sample standard deviation (0 for a single value, ``None`` for none).

    The energy bars carry this whisker instead of a SEM: one phrasing that costs
    0.5x and one that costs 2x average to a number that describes neither, and the
    spread is the finding - not an uncertainty about it.
    """
    numbers = [value for value in values if isinstance(value, (int, float))]
    if not numbers:
        return None
    if len(numbers) == 1:
        return 0.0
    mean = sum(numbers) / len(numbers)
    return (sum((value - mean) ** 2 for value in numbers) / (len(numbers) - 1)) ** 0.5


def _number(value):
    """A float from a recorded cell, or ``None`` for an empty/unparsable one.

    The energy rows come back from JSON, where a run that never closed its
    envelope has ``""`` where a joule figure would be - and ``""`` must not be
    read as zero.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _cell_stats(items):
    """The numbers one bar stands for: completion, score, the three clocks."""
    played = [item for item in items if item["played"]]
    completed = [item for item in played if item["completed"]]
    stop_counts = OrderedDict()
    for item in items:
        key = item["stop_reason"] if item["stop_reason"] in STOP_COLORS else "other"
        stop_counts[key] = stop_counts.get(key, 0) + 1

    llm_totals = [item["llm_calls"] * item["s_llm"] for item in played
                  if isinstance(item["s_llm"], (int, float))]
    tool_totals = [item["tool_calls"] * item["s_tool"] for item in played
                   if isinstance(item["s_tool"], (int, float))]
    return {
        "n": len(items),
        "played": len(played),
        "errors": len(items) - len(played),
        "completed": len(completed),
        "completion_rate": (100.0 * len(completed) / len(played) if played else None),
        "stop_counts": stop_counts,
        "mean_points": _mean([item["points"] for item in played]),
        "mean_llm_calls": _mean([item["llm_calls"] for item in played]),
        "mean_tool_calls": _mean([item["tool_calls"] for item in played]),
        "mean_s_llm": _mean([item["s_llm"] for item in played]),
        "mean_s_tool": _mean([item["s_tool"] for item in played]),
        "mean_s_episode": _mean([item["s_episode"] for item in played]),
        "sem_s_episode": _sem([item["s_episode"] for item in played]),
        "mean_llm_seconds": _mean(llm_totals),
        "mean_tool_seconds": _mean(tool_totals),
        "episodes": items,
    }


def _token_total(item):
    """An episode's tokens consumed - input plus output - or ``None`` if either is gone."""
    into, out = item.get("in_tokens"), item.get("out_tokens")
    if not isinstance(into, (int, float)) or not isinstance(out, (int, float)):
        return None
    return into + out


def _token_cell_stats(items):
    """The tokens one cell bought: input, output and their sum, per played episode.

    The counters are the harness's own - ``total_input_tokens`` and
    ``total_output_tokens`` of the reply, summed over the episode's turns - so a
    token figure here reads the same as the summary it came from and nothing is
    re-tokenised. ``mean_tokens_per_llm_call`` is the tokens one *model turn*
    carried (`no_of_llm_calls`, the number ``--max-steps`` bounds and the evaluation
    calls a turn); an episode that never called the model has no such ratio and is
    left out of that mean rather than counted as a zero - the same rule the error
    count follows everywhere else here. An episode the backend answered with
    ``llm_error`` spent nothing and is out of every mean for that reason.
    """
    played = [item for item in items if item["played"]]
    totals = [_token_total(item) for item in played]
    per_turn = [total / item["llm_calls"] for total, item in zip(totals, played)
                if total is not None and isinstance(item["llm_calls"], int)
                and item["llm_calls"] > 0]
    return {
        "n": len(items),
        "played": len(played),
        "errors": len(items) - len(played),
        "mean_input_tokens": _mean([item.get("in_tokens") for item in played]),
        "mean_output_tokens": _mean([item.get("out_tokens") for item in played]),
        "mean_total_tokens": _mean(totals),
        "sd_total_tokens": _sd(totals),
        "sum_input_tokens": _sum([item.get("in_tokens") for item in played]),
        "sum_output_tokens": _sum([item.get("out_tokens") for item in played]),
        "sum_tokens": _sum(totals),
        "mean_tokens_per_llm_call": _mean(per_turn),
    }


#: How the action names of one trajectory are joined into a JSON object key: the
#: histogram of walks is a JSON object, so the sequence it keys has to be a string.
TRAJECTORY_JOINER = " > "

#: What the histogram calls a walk that answered without calling any tool - the join
#: of an empty sequence is the empty string, which reads like a missing key. A
#: ``silent_steps`` episode is exactly this: the model did speak, it just never
#: asked for an action, and the cell has to show that instead of hiding it.
TRAJECTORY_EMPTY = "(no tool calls)"


def _trajectory_histogram(sequences):
    """``{"a > b > c": episodes}`` of one cell, most walked first, ties alphabetical."""
    counts = OrderedDict()
    for sequence in sequences:
        key = TRAJECTORY_JOINER.join(sequence) if sequence else TRAJECTORY_EMPTY
        counts[key] = counts.get(key, 0) + 1
    return OrderedDict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _action_means(sequences):
    """``{action: mean number of times it appears in one walk}``, actions alphabetical."""
    totals = OrderedDict()
    for sequence in sequences:
        for action in sequence:
            totals[action] = totals.get(action, 0) + 1
    return OrderedDict((action, totals[action] / len(sequences))
                       for action in sorted(totals)) if sequences else OrderedDict()


def _trajectory_cell_stats(items):
    """The action trajectory a cell walked: the ``tool_calls`` of its episodes.

    ``tool_calls`` is the walk the harness booked - the successful tool calls in the
    order the model asked for them - and ``tool_calls_deduped`` the same walk with
    consecutive repetitions collapsed (`reporting.dedupe`), so the difference of the
    two lengths is the number of calls that only repeated the call before them.
    A walk is a sequence, so the cell keeps the histogram and never a row per
    episode: every distinct sequence with the number of played episodes that walked
    it, most walked first, the names joined with `TRAJECTORY_JOINER`, and a walk
    that called no tool at all counted under `TRAJECTORY_EMPTY`.
    ``mean_action_counts`` is the same numbers counted per action instead of per
    walk - how many times one action appears in an average episode.

    ``mean_tool_calls`` is deliberately *not* repeated here: it is the summary's own
    ``no_of_tool_calls``, which `_cell_stats` already carries, and two names for one
    number are two numbers that can disagree.
    """
    played = [item for item in items if item["played"]]
    walked = [item.get("trajectory") or [] for item in played]
    deduped = [item.get("trajectory_deduped") or [] for item in played]
    return {
        "n": len(items),
        "played": len(played),
        "errors": len(items) - len(played),
        "mean_tool_calls_deduped": _mean([len(sequence) for sequence in deduped]),
        "mean_repeated_tool_calls":
            _mean([len(sequence) - len(clean) for sequence, clean
                   in zip(walked, deduped)]),
        "mean_distinct_actions": _mean([len(set(sequence)) for sequence in walked]),
        "mean_action_counts": _action_means(walked),
        "mean_action_counts_deduped": _action_means(deduped),
        "distinct_trajectories": len(_trajectory_histogram(walked)),
        "trajectories": _trajectory_histogram(walked),
        "trajectories_deduped": _trajectory_histogram(deduped),
    }


def _task_rank(task):
    """Catalogue order of a task, unknown tasks last (matrix stability)."""
    task_order = list(instructions.TASK_OBJECTIVES)
    return task_order.index(task) if task in task_order else len(task_order)


def _preset_rank(preset):
    """Preset order (``default, easy, normal, hard``), unknown presets last."""
    return (PRESET_ORDER.index(preset) if preset in PRESET_ORDER
            else len(PRESET_ORDER))


def aggregate(episodes):
    """``results[model][(preset, task)][level]`` -> `_cell_stats` of that cell.

    Ordered by preset, then by catalogue task order, then by level, so the figures
    of two models (or two batches) line up bar for bar. The cell dict carries the
    three families' numbers side by side - the bars' (`_cell_stats`), the tokens
    (`_token_cell_stats`) and the action trajectory (`_trajectory_cell_stats`) -
    because all three are counted from the same episode rows and one pass cannot
    disagree with itself; the field tuples narrow them back down for each JSON
    file (`write_plots_json`).
    """
    grouped = {}
    for episode in episodes:
        cell = (episode["preset"], episode["task"])
        grouped.setdefault(episode["model"], {}).setdefault(cell, {})
        grouped[episode["model"]][cell].setdefault(episode["level"], []).append(episode)

    models = OrderedDict()
    for model, cells in grouped.items():
        ordered = OrderedDict()
        for cell in sorted(cells, key=lambda item: (_preset_rank(item[0]),
                                                    _task_rank(item[1]), item[1])):
            levels = OrderedDict()
            for level in level_order(cells[cell]):
                items = cells[cell][level]
                stats = _cell_stats(items)
                stats.update(_token_cell_stats(items))
                stats.update(_trajectory_cell_stats(items))
                levels[level] = stats
            ordered[cell] = levels
        models[model] = ordered
    return models


def _energy_cell_stats(items):
    """The numbers one energy bar stands for, over a cell's recorded runs.

    A run that died before its envelope closed still counts in ``n`` - the cell was
    attempted - but contributes no joule figure, so ``n_ok`` next to ``n`` is what
    says a mean is built from fewer runs than the cell planned. ``net_energy_j`` is
    kept as a number, not drawn: it is the cost above the idle baseline, which only
    exists when a baseline was taken and answers a different question than the
    gross draw a lab meter would see.
    """
    completed = sum(1 for item in items if item.get("completed") is True)
    played = [item for item in items
              if item.get("stop_reason") not in results.FAILED_STOP_REASONS]
    peaks = [_number(item.get("peak_power_w")) for item in items]
    peaks = [value for value in peaks if value is not None]
    return {
        "n": len(items),
        "n_ok": sum(1 for item in items if str(item.get("exit_code")) == "0"),
        "played": len(played),
        "errors": len(items) - len(played),
        "completed": completed,
        "completion_rate": (100.0 * completed / len(played) if played else None),
        "mean_energy_j": _mean([_number(item.get("energy_j")) for item in items]),
        "sd_energy_j": _sd([_number(item.get("energy_j")) for item in items]),
        "mean_net_energy_j":
            _mean([_number(item.get("net_energy_j")) for item in items]),
        "mean_avg_power_w": _mean([_number(item.get("avg_power_w")) for item in items]),
        "peak_power_w": max(peaks) if peaks else None,
        "mean_j_per_point": _mean([_number(item.get("j_per_point")) for item in items]),
        "mean_j_per_llm_call":
            _mean([_number(item.get("j_per_llm_call")) for item in items]),
        "mean_episode_time": _mean([_number(item.get("episode_time")) for item in items]),
        "mean_points": _mean([_number(item.get("points")) for item in items]),
        "episodes": items,
    }


def energy_cells(rows):
    """``{(preset, task): {level: stats}}`` of one model's rows - `aggregate`'s shape.

    Built from the recorded run rows and not from ``energy_by_cell.csv``: that table
    averages the presets of a task together, and two worlds are not the same
    experiment. The rows carry every matrix coordinate, so the energy bars line up
    with the completion bars of the same cell without a join.
    """
    grouped = {}
    for row in rows:
        cell = (str(row.get("preset") or "unknown"), str(row.get("task", "")))
        grouped.setdefault(cell, {}).setdefault(str(row.get("level", "")),
                                                []).append(row)

    cells = OrderedDict()
    for cell in sorted(grouped, key=lambda item: (_preset_rank(item[0]),
                                                  _task_rank(item[1]), item[1])):
        levels = OrderedDict()
        for level in level_order(grouped[cell]):
            levels[level] = _energy_cell_stats(grouped[cell][level])
        cells[cell] = levels
    return cells


def collect_series(log_folder, rows):
    """``{run: (level, samples)}`` of the runs whose series is still in the tree.

    Read through the row's own ``series`` column (`gpu_logs.series_path`) and not
    from ``all_gpu_samples.csv``: the tidy table is a convenience a batch may skip
    (``--no-samples``), while the copy next to the record is the evidence itself.
    A run measured while the mount was not visible has no copy and is simply not
    one of the lines - its joules are still in the bars.
    """
    series = OrderedDict()
    for row in rows:
        path = gpu_logs.series_path(log_folder, row)
        if not path or not os.path.isfile(path):
            continue
        samples, _ = gpu_logs.series_rows(path)
        if samples:
            series[str(row.get("run") or os.path.basename(path))] = (
                str(row.get("level", "")), samples)
    return series


def _bar_offset(count, index, step):
    """x offset of bar ``index`` of ``count`` around the group's centre."""
    return (index - (count - 1) / 2.0) * step


def _clean(axis, ylabel):
    """Shared cosmetics: y grid, no top/right spine, a labelled y axis.

    ``ylabel=None`` leaves the axis unlabelled: a grid shares one y axis per
    column, and the label belongs on the top row only.
    """
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=9)
    axis.grid(axis="y", linestyle=":", linewidth=0.6, color="0.75")
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _label_bars(axis, bars, texts, anchor=None, fontsize=7):
    """Value above each bar; ``anchor`` lifts it over an error bar.

    A bar that hangs below zero carries its value under the tip: the score axis may
    start below zero (see `plot_completion`), so a label placed "above" a negative
    bar would land on the wrong side of the zero line.
    """
    positions = anchor if anchor is not None else [bar.get_height() for bar in bars]
    for bar, text, position in zip(bars, texts, positions):
        if not text:
            continue
        below = position < 0
        axis.annotate(text, (bar.get_x() + bar.get_width() / 2.0, position),
                      xytext=(0, -2 if below else 2), textcoords="offset points",
                      ha="center", va="top" if below else "bottom", fontsize=fontsize)


def _headroom(axis, factor=1.18):
    """Leave room for the value labels above the tallest bar."""
    bottom, top = axis.get_ylim()
    axis.set_ylim(bottom, top * factor if top > 0 else 1.0)


def _step(level_count):
    """Bar width: the group is 0.8 wide, but one level alone stays bar-sized.

    A folder with a single wording (a `--check-api` smoke round, or a model that
    only ran one level) would otherwise draw one bar 0.8 wide across a 1.2 wide
    axis - a slab, not a bar.
    """
    return min(0.8 / max(1, level_count), 0.28)


def _plain_ticks(axis, values):
    """Plain x tick labels on a log axis: ``310``, not ``3.1 x 10^2``.

    Two regimes, because matplotlib decides differently: under one decade it
    labels the sub-decade ticks (as *minor* ticks, in scientific notation), over
    several decades it labels only the powers of ten. The first gets plain numbers
    on the minors, the second a 1-2-5 major grid (``5, 10, 20, 50, 100``) - the
    scale itself stays logarithmic either way, the axis label says so.
    """
    formatter = mticker.FuncFormatter(
        lambda value, _: f"{value:,.0f}" if value >= 10 else f"{value:g}")
    axis.xaxis.set_major_formatter(formatter)
    positive = sorted(value for value in values if value and value > 0)
    if not positive:
        return
    if positive[-1] < 10 * positive[0]:
        axis.xaxis.set_minor_formatter(formatter)
    else:
        axis.xaxis.set_major_locator(
            mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))


def _save(figure, path, dpi):
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    return path


def score_name(points_field):
    """``v2`` or ``v1`` - which score a panel shows, for the axis labels.

    Spelled out in the figure: the bounded, completion-first ``points_v2`` and the
    sim's live ``points_gained`` are different numbers on different scales, and an
    unlabelled ``score (points)`` reads as the reward either way.
    """
    return "v2" if points_field == "points_v2" else "v1"


def _score_limits(collection):
    """y range of a mean-score panel over one or more ``cells`` mappings.

    A v2 score can be negative - a failure that wasted crops or spent its actions
    on invalid calls - and a bar under a hard zero would be clipped to
    invisibility, so the axis starts at zero only when nothing is below it; the
    third value says whether the zero line has to be drawn. Several mappings give
    the range a grid shares down its score column.
    """
    scores = [cell["mean_points"] for cells in collection
              for levels in cells.values() for cell in levels.values()
              if cell and cell["mean_points"] is not None]
    low = min(scores + [0.0])
    return low * 1.15 if low < 0 else 0, max(scores + [100.0]) * 1.15, low < 0


def _draw_completion(axes, cells, points_field, header=True, tick=None,
                     tick_fontsize=8):
    """The three completion panels of ``cells`` drawn on ``axes``; returns levels.

    ``cells`` is the ``{group: {level: stats}}`` mapping `aggregate` returns. The
    per-model figure passes a model's preset/task cells and leaves ``tick`` at
    ``None`` - `cell_label` names them; the combined figures pass one model per
    group and hand in a ``tick`` that names it - the panels do not care which, a
    group is a group. ``header`` says whether the axes carry their titles and y
    labels, which a grid says once, on its top row.
    """
    groups = list(cells)
    levels = levels_of(cells)
    step = _step(len(levels))
    positions = list(range(len(groups)))
    offsets = {level: [position + _bar_offset(len(levels), index, step)
                       for position in positions]
               for index, level in enumerate(levels)}

    for level in levels:
        color = LEVEL_COLORS.get(level, "#333333")
        stats = [cells[group].get(level) for group in groups]
        rates = [cell["completion_rate"] if cell and cell["completion_rate"] is not None
                 else 0.0 for cell in stats]
        texts = []
        for index, cell in enumerate(stats):
            if not cell:
                texts.append(None)
                continue
            label = f"{cell['completed']}/{cell['played']}"
            texts.append(label + (f"\nerr {cell['errors']}" if cell["errors"] else ""))
        bars = axes[0].bar(offsets[level], rates, step, label=level, color=color,
                           edgecolor="white")
        _label_bars(axes[0], bars, texts,
                    anchor=[max(rate, 5.0) for rate in rates], fontsize=6)

        points = [cell["mean_points"] if cell and cell["mean_points"] is not None else 0.0
                  for cell in stats]
        bars = axes[1].bar(offsets[level], points, step, label=level, color=color,
                           edgecolor="white")
        _label_bars(axes[1], bars,
                    [f"{value:.0f}" if cell and cell["mean_points"] is not None else None
                     for value, cell in zip(points, stats)])

        bottom = [0.0] * len(groups)
        for reason, reason_color in STOP_COLORS.items():
            shares = [100.0 * cell["stop_counts"].get(reason, 0) / cell["n"] if cell else 0.0
                      for cell in stats]
            if not any(shares):
                continue
            axes[2].bar(offsets[level], shares, step, bottom=bottom, color=reason_color,
                        edgecolor="white", linewidth=0.4)
            bottom = [low + share for low, share in zip(bottom, shares)]

    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels([(tick or cell_label)(group) for group in groups],
                             fontsize=tick_fontsize, rotation=12, ha="right",
                             rotation_mode="anchor")
        axis.set_xlim(-0.6, len(groups) - 0.4)
    ylabels = ("% episodes completed",
               f"mean score (points, {score_name(points_field)})", "% of episodes")
    for axis, ylabel in zip(axes, ylabels):
        _clean(axis, ylabel if header else None)
    if header:
        axes[0].set_title("goal reached (completed / played, err = llm_error)",
                          fontsize=10)
        axes[1].set_title(f"mean score ({score_name(points_field)})", fontsize=10)
        axes[2].set_title("how the episodes ended", fontsize=10)
    return levels


def plot_completion(model, cells, path, dpi=150, points_field="points_v2"):
    """Completion rate, mean score and the stop-reason mix, per cell and level.

    Three panels, same x axis: the bar height answers "did it reach the goal", the
    annotation ``k/n`` counts the episodes that *played* (an ``llm_error`` episode
    is reported as ``k err`` instead of silently counting as a failure), and the
    stack says *why* the rest stopped. The middle panel scores ``points_field`` and
    says which one on its axis, because a v2 mean and a v1 mean are not comparable.
    """
    figure, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), constrained_layout=True)
    figure.suptitle(f"{model} - task completion by instruction directness", fontsize=12)
    levels = _draw_completion(axes, cells, points_field)
    axes[0].set_ylim(0, 118)
    bottom, top, below_zero = _score_limits([cells])
    axes[1].set_ylim(bottom, top)
    if below_zero:
        axes[1].axhline(0.0, color="0.35", linewidth=0.6)
    axes[2].set_ylim(0, 100)
    axes[0].legend(title="wording", fontsize=8, title_fontsize=8, frameon=False,
                   loc="upper center", ncol=len(levels), bbox_to_anchor=(0.5, -0.12))
    handles = [Patch(color=color, label=reason.replace("_", " "))
               for reason, color in STOP_COLORS.items()
               if any(cell and cell["stop_counts"].get(reason)
                      for levels in cells.values() for cell in levels.values())]
    axes[2].legend(handles=handles, fontsize=7, frameon=False, loc="upper center",
                   ncol=2, bbox_to_anchor=(0.5, -0.12))
    return _save(figure, path, dpi)


#: The three latency panels: (stat, scale, label format, unit, title). One clock
#: per panel and one unit per axis - seconds per request, milliseconds per tool
#: call, seconds per episode - and the order the panels are drawn in.
LATENCY_SPECS = (("mean_s_llm", 1.0, "{:.2f}", "seconds",
                  "one LLM request (client-side clock)"),
                 ("mean_s_tool", 1000.0, "{:.1f}", "milliseconds",
                  "one tool call (server round trip)"),
                 ("mean_s_episode", 1.0, "{:.1f}", "seconds",
                  "one episode (whole agent loop)"))


def _draw_latency_panel(axis, cells, spec, header=True, headroom=True,
                        tick=None, tick_fontsize=8):
    """One clock of ``cells`` drawn on ``axis``; returns ``(levels, peak)``.

    ``cells`` is the ``{group: {level: stats}}`` mapping `aggregate` returns, so
    the groups are one model's cells in the per-model figure and one model per
    group in the combined grid - the panels only ever see groups. ``peak`` is the
    tallest bar with its whisker, which a grid needs to set the shared y top once
    per column: `_headroom` per row would multiply the shared limit once per row.
    ``headroom=False`` leaves that top, and the empty-panel scale, to the caller.
    """
    groups = list(cells)
    levels = levels_of(cells)
    step = _step(len(levels))
    positions = list(range(len(groups)))
    offsets = {level: [position + _bar_offset(len(levels), index, step)
                       for position in positions]
               for index, level in enumerate(levels)}
    key, scale, fmt, unit, title = spec
    recorded = False
    peak = 0.0
    for level in levels:
        color = LEVEL_COLORS.get(level, "#333333")
        stats = [cells[group].get(level) for group in groups]
        heights = [cell[key] * scale if cell and cell[key] is not None else 0.0
                   for cell in stats]
        recorded = recorded or any(heights)
        errors = None
        if key == "mean_s_episode":
            errors = [(cell["sem_s_episode"] or 0.0) * scale if cell else 0.0
                      for cell in stats]
        bars = axis.bar(offsets[level], heights, step, label=level, color=color,
                        edgecolor="white", yerr=errors, capsize=2,
                        error_kw={"elinewidth": 0.8, "ecolor": "0.3"})
        anchors = ([height + (error or 0.0) for height, error in zip(heights, errors)]
                   if errors else None)
        _label_bars(axis, bars, [fmt.format(value) if value else None
                                 for value in heights], anchor=anchors)
        whiskers = errors if errors else [0.0] * len(heights)
        peak = max([peak] + [height + whisker
                             for height, whisker in zip(heights, whiskers)])
    _clean(axis, unit if header else None)
    if header:
        axis.set_title(title, fontsize=10)
    if headroom:
        _headroom(axis)
    if not recorded:
        # An empty panel must say so: a scripted `--check_api` round has no LLM
        # clock, and a backend that only answered 403 has no timings either.
        axis.text(0.5, 0.5, "no timings recorded", transform=axis.transAxes,
                  ha="center", va="center", fontsize=10, color="0.45")
        if headroom:
            axis.set_ylim(0, 1)
    axis.set_xticks(positions)
    axis.set_xticklabels([(tick or cell_label)(group) for group in groups],
                         fontsize=tick_fontsize, rotation=12, ha="right",
                         rotation_mode="anchor")
    axis.set_xlim(-0.6, len(groups) - 0.4)
    return levels, peak


def plot_latency(model, cells, path, dpi=150):
    """The three clocks, one panel each - never on a shared axis.

    A bar is the mean of the cell's repeats; the episode panel carries a SEM
    whisker because that is the scope whose spread a reader needs, and every bar is
    annotated with its own value. ``mean_s_tool`` is shown in milliseconds: a round
    trip to the farm server is ~20 ms here, so seconds would flatten it to 0.0.
    """
    figure, axes = plt.subplots(3, 1, figsize=(11.5, 10.8), sharex=True,
                                constrained_layout=True)
    figure.suptitle(f"{model} - latency per scope (mean over the repeats)",
                    fontsize=12)
    levels = None
    for axis, spec in zip(axes, LATENCY_SPECS):
        levels, _peak = _draw_latency_panel(axis, cells, spec)
    axes[0].legend(title="wording", fontsize=8, title_fontsize=8, frameon=False,
                   loc="upper left", ncol=len(levels))
    return _save(figure, path, dpi)


def plot_tradeoff(model, cells, path, dpi=150, points_field="points_v2"):
    """Score against wall clock, per episode (left) and per cell (right).

    The score on the y axis is ``points_field`` and the label says so - the v2 score
    can be negative, which is exactly the "spent more without reaching the goal" case
    this figure is about.

    Left: every episode that played, episode seconds (log) against score; a filled
    marker reached the objective, a hollow one did not. Right: one point per cell
    and level - mean episode seconds against completion rate, the levels of a cell
    joined by a dashed line, so the direction the wording moves the trade-off in is
    visible at a glance.

    ``llm_error`` episodes are in neither panel: they never reached the model, so
    their 0 points and ~0 seconds would read as a free failure.
    """
    levels = levels_of(cells)
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)
    figure.suptitle(f"{model} - does the better-scoring wording also cost more "
                    f"wall clock?", fontsize=12)

    episode_times = []
    for level in levels:
        color = LEVEL_COLORS.get(level, "#333333")
        played = [item for level_cells in cells.values() if level in level_cells
                  for item in level_cells[level]["episodes"]
                  if item["played"] and isinstance(item["s_episode"], (int, float))
                  and item["s_episode"] > 0]
        episode_times.extend(item["s_episode"] for item in played)
        done = [item for item in played if item["completed"]]
        missed = [item for item in played if not item["completed"]]
        if done:
            axes[0].scatter([item["s_episode"] for item in done],
                            [item["points"] or 0 for item in done],
                            s=26, color=color, alpha=0.85, linewidth=0)
        if missed:
            axes[0].scatter([item["s_episode"] for item in missed],
                            [item["points"] or 0 for item in missed],
                            s=30, facecolor="none", edgecolor=color, linewidth=0.9)
    axes[0].set_xscale("log")
    _plain_ticks(axes[0], episode_times)
    axes[0].set_xlabel("episode time (s, log scale)", fontsize=9)
    axes[0].set_title("every episode (filled = objective reached)", fontsize=10)
    _clean(axes[0], f"score (points, {score_name(points_field)})")
    _headroom(axes[0])
    # Proxies, not the scatters: a folder whose episodes all failed would leave a
    # labelled-scatter legend empty (and matplotlib warns about it).
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6,
                      color=LEVEL_COLORS.get(level, "#333333"), label=level)
               for level in levels]
    axes[0].legend(handles=handles, title="wording", fontsize=8, title_fontsize=8,
                   frameon=False, loc="upper left")

    anchors = []
    cell_times = []
    for cell, level_cells in cells.items():
        points = []
        for level in levels:
            cell_stats = level_cells.get(level)
            if not cell_stats or cell_stats["mean_s_episode"] is None:
                continue
            if cell_stats["completion_rate"] is None:
                continue
            points.append((level, cell_stats))
        if not points:
            continue
        xs = [cell_stats["mean_s_episode"] for _, cell_stats in points]
        ys = [cell_stats["completion_rate"] for _, cell_stats in points]
        cell_times.extend(xs)
        axes[1].plot(xs, ys, color="0.6", linestyle="--", linewidth=0.8, zorder=1)
        for level, cell_stats in points:
            axes[1].scatter(cell_stats["mean_s_episode"], cell_stats["completion_rate"],
                            s=20 + 1.2 * (cell_stats["mean_llm_calls"] or 0),
                            color=LEVEL_COLORS.get(level, "#333333"),
                            edgecolor="white", linewidth=0.6, zorder=2)
        anchors.append({"codes": [cell_code(cell)], "x": xs[ys.index(max(ys))],
                        "y": max(ys)})

    # Two cells that end at the same rate and seconds apart would label over each
    # other (``plant + water`` at easy and at normal both sit at 100 %), so the
    # labels of near-identical cells are merged into one, with a leader line to the
    # cluster they belong to.
    merged = []
    for anchor in anchors:
        previous = merged[-1] if merged else None
        if (previous is not None
                and abs(anchor["x"] - previous["x"]) <= 0.08 * previous["x"]
                and abs(anchor["y"] - previous["y"]) <= 5):
            previous["codes"].extend(anchor["codes"])
            previous["x"] = (previous["x"] + anchor["x"]) / 2.0
            continue
        merged.append(anchor)
    for anchor in merged:
        # Label away from the middle of the panel - above a high point, below a
        # mid-low one - and above a ~0 % point, where below is under the axis.
        above = anchor["y"] >= 50 or anchor["y"] < 8
        axes[1].annotate(", ".join(anchor["codes"]), (anchor["x"], anchor["y"]),
                         xytext=(0, 14 if above else -16), textcoords="offset points",
                         ha="center", va="bottom" if above else "top", fontsize=7,
                         color="0.35",
                         arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.6,
                                     "shrinkA": 0, "shrinkB": 3})
    axes[1].set_xscale("log")
    _plain_ticks(axes[1], cell_times)
    axes[1].set_xlabel("mean episode time (s, log scale)", fontsize=9)
    axes[1].set_title("one point per cell and wording "
                      "(marker size = mean LLM calls)", fontsize=10)
    _clean(axes[1], "completion rate (%)")
    axes[1].set_ylim(-18, 126)
    return _save(figure, path, dpi)


#: The three energy panels: (stat, spread used as whisker, label format, unit, title).
ENERGY_SPECS = (("mean_energy_j", "sd_energy_j", "{:,.0f}", "joules",
                 "energy per episode (gross draw, whisker = sd)"),
                ("mean_j_per_point", None, "{:,.1f}", "joules per point",
                 "energy per point gained (lower is better)"),
                ("mean_avg_power_w", None, "{:.0f}", "watts",
                 "mean power (bar), highest sample (tick)"))


def _draw_energy_panel(axis, cells, spec, header=True, headroom=True,
                       tick=None, tick_fontsize=8, label_fontsize=7):
    """One energy panel of ``cells`` drawn on ``axis``; returns ``(levels, peak)``.

    The two embellishments of the per-model figure are found by the stat they
    belong to and not by the panel's position, so a grid may lay them out its own
    way: the ``k/n`` note goes on the joules-per-episode panel (``n_ok`` is what
    says a mean was built from fewer runs than the cell planned) and the highest
    power sample is ticked over the watts panel. ``peak`` and ``headroom`` are the
    grid's, as in `_draw_latency_panel`; ``label_fontsize`` is the grid's too - a
    panel with five models x three wordings in it has narrower bars than a
    per-model panel and a joule figure is six characters long.
    """
    groups = list(cells)
    levels = levels_of(cells)
    step = _step(len(levels))
    positions = list(range(len(groups)))
    offsets = {level: [position + _bar_offset(len(levels), index, step)
                       for position in positions]
               for index, level in enumerate(levels)}
    key, spread_key, fmt, unit, title = spec
    recorded = False
    peak = 0.0
    for level in levels:
        color = LEVEL_COLORS.get(level, "#333333")
        stats = [cells[group].get(level) for group in groups]
        heights = [cell[key] if cell and cell[key] is not None else 0.0
                   for cell in stats]
        recorded = recorded or any(heights)
        errors = ([(cell[spread_key] or 0.0) if cell else 0.0 for cell in stats]
                  if spread_key else None)
        bars = axis.bar(offsets[level], heights, step, label=level, color=color,
                        edgecolor="white", yerr=errors, capsize=2,
                        error_kw={"elinewidth": 0.8, "ecolor": "0.3"})
        texts = []
        for cell in stats:
            if not cell or cell[key] is None:
                texts.append(None)
                continue
            text = fmt.format(cell[key])
            if key == "mean_energy_j" and cell["n_ok"] != cell["n"]:
                # Only where something went wrong: a partial mean must not look
                # like a cell that measured every attempt it planned.
                text += f"\n{cell['n_ok']}/{cell['n']}"
            texts.append(text)
        anchors = ([height + (error or 0.0) for height, error in zip(heights, errors)]
                   if errors else None)
        _label_bars(axis, bars, texts, anchor=anchors, fontsize=label_fontsize)
        if key == "mean_avg_power_w":
            peaks = [cell["peak_power_w"] if cell and cell["peak_power_w"]
                     else 0.0 for cell in stats]
            axis.scatter(offsets[level], peaks, marker="_", s=70, color="0.15",
                         linewidth=1.2, zorder=3)
            peak = max([peak] + peaks)
        whiskers = errors if errors else [0.0] * len(heights)
        peak = max([peak] + [height + whisker
                             for height, whisker in zip(heights, whiskers)])
    _clean(axis, unit if header else None)
    if header:
        axis.set_title(title, fontsize=10)
    if headroom:
        _headroom(axis)
    if not recorded:
        # A measured batch can still hold a cell with no figure at all: the
        # envelope never closed, or the episode died before it ran.
        axis.text(0.5, 0.5, "no energy recorded", transform=axis.transAxes,
                  ha="center", va="center", fontsize=10, color="0.45")
        if headroom:
            axis.set_ylim(0, 1)
    axis.set_xticks(positions)
    axis.set_xticklabels([(tick or cell_label)(group) for group in groups],
                         fontsize=tick_fontsize, rotation=12, ha="right",
                         rotation_mode="anchor")
    axis.set_xlim(-0.6, len(groups) - 0.4)
    return levels, peak


def plot_energy(model, cells, path, dpi=150):
    """What an episode costs: joules, joules per point, and the watts it held.

    Three panels, same x axis. ``energy_j`` is the whole episode envelope - the
    number a meter at the wall would see - with the sd of the repeats as whisker:
    a wording that costs 0.5x and one that costs 2x average to a number that
    describes neither. The middle panel is the cost per point gained, the energy
    figure that stays comparable across a task a model sometimes fails; the right
    panel is the mean power the run held, with its highest sample over it, so a
    throttled or idling card is visible next to a busy one.

    A cell whose attempts did not all produce a figure is annotated ``k/n``: a mean
    built from two of three runs is then visible instead of merely lower.
    """
    figure, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), constrained_layout=True)
    figure.suptitle(f"{model} - what an episode costs (mean over the repeats)",
                    fontsize=12)
    levels = None
    for axis, spec in zip(axes, ENERGY_SPECS):
        levels, _peak = _draw_energy_panel(axis, cells, spec)
    axes[0].legend(title="wording", fontsize=8, title_fontsize=8, frameon=False,
                   loc="upper left", ncol=len(levels))
    return _save(figure, path, dpi)


def plot_energy_series(model, series, path, dpi=150):
    """Power and cumulative energy of every measured run, on its own clock.

    Two panels, one x axis (seconds since the run's first sample), because watts and
    joules are different units: the left says how hard the card was driven, the
    right what that added up to. A run whose right-hand line is already tall at
    t = 0 paid for its model load before the agent loop started; a run whose left
    line sits at the idle baseline while its episode clock runs was waiting on the
    network, not on the GPU. Colour is the wording, so a level that costs more is
    recognisable from run to run.
    """
    levels = level_order({level for level, _ in series.values()})
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)
    figure.suptitle(f"{model} - GPU power and cumulative energy of "
                    f"{len(series)} measured run(s)", fontsize=12)
    for _run, (level, samples) in series.items():
        style = {"color": LEVEL_COLORS.get(level, "#333333"), "linewidth": 1.0,
                 "alpha": 0.55}
        if len(samples) < 2:
            style.update({"marker": "o", "markersize": 3})  # one sample is a dot
        elapsed = [sample["elapsed_s"] for sample in samples]
        axes[0].plot(elapsed, [sample["power_w"] for sample in samples], **style)
        axes[1].plot(elapsed, [sample["energy_j"] for sample in samples], **style)

    for axis, ylabel, title in zip(axes, ("power (W)", "cumulative energy (J)"),
                                   ("how hard the card was driven",
                                    "what the episode added up to")):
        _clean(axis, ylabel)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("seconds since the run's first sample", fontsize=9)
        if axis.get_xlim()[1] > 0:  # a single sample at t = 0 has no extent
            axis.set_xlim(left=0)
    handles = [Line2D([], [], color=LEVEL_COLORS.get(level, "#333333"),
                      linewidth=1.4, label=level) for level in levels]
    axes[0].legend(handles=handles, title="wording", fontsize=8, title_fontsize=8,
                   frameon=False, loc="best")
    return _save(figure, path, dpi)


def pooled_levels(cells):
    """``{level: stats}`` of one model with its preset/task cells pooled.

    The per-cell figures say how a wording behaves in one world; this is the
    model's average over its cells, which is what an all-model comparison needs.
    Built from the episodes with `_cell_stats`, so ``played`` / ``errors`` /
    ``completed`` still count episodes and an ``llm_error`` episode is still not a
    failure.
    """
    collected = {}
    for levels in cells.values():
        for level, stats in levels.items():
            collected.setdefault(level, []).extend(stats["episodes"])
    return OrderedDict((level, _cell_stats(collected[level]))
                       for level in level_order(collected))


def pooled_energy(rows):
    """``{level: stats}`` of one model's energy runs with its cells pooled."""
    grouped = {}
    for row in rows:
        grouped.setdefault(str(row.get("level", "")), []).append(row)
    return OrderedDict((level, _energy_cell_stats(grouped[level]))
                       for level in level_order(grouped))


def _cells_of(models):
    """The preset/task cells the batch ran, in `aggregate` order.

    A cell is kept once however many models ran it: the by-cell figures use the
    list for their rows.
    """
    cells = set()
    for model_cells in models.values():
        cells.update(model_cells)
    return sorted(cells, key=lambda item: (_preset_rank(item[0]), _task_rank(item[1]),
                                           item[1]))


def _by_cell(models, cell):
    """``{model: {level: stats}}`` of one preset/task cell - `aggregate` transposed.

    A model that never ran the cell is left out rather than drawn as a row of
    zero bars, so a batch whose models ran different tasks still reads honestly.
    """
    return OrderedDict((model, cells[cell]) for model, cells in models.items()
                       if cell in cells)


def _levels_of_models(models):
    """The wordings that occur anywhere in ``models``, in catalogue order."""
    return level_order({level for cells in models.values()
                        for levels in cells.values() for level in levels})


def wording_handles(levels):
    """One legend patch per wording, in catalogue order - the combined legends."""
    return [Patch(color=LEVEL_COLORS.get(level, "#333333"), label=level)
            for level in levels]


def _stop_handles(models):
    """One legend patch per stop reason that occurs anywhere in ``models``."""
    return [Patch(color=color, label=reason.replace("_", " "))
            for reason, color in STOP_COLORS.items()
            if any(cell and cell["stop_counts"].get(reason)
                   for cells in models.values() for levels in cells.values()
                   for cell in levels.values())]


def _grid(labels, columns, width, row_height):
    """A grid of ``labels`` rows by ``columns`` panels, one y axis per column.

    Every row also gets a narrow column on its left that is not a panel: it holds
    the row's name turned on its side. A name written over the first panel's title
    collides with the column title above it, and one written into the panel lands
    on the bars. Returns the figure and the panels only - the label column is not
    something a caller draws into.
    """
    figure, axes = plt.subplots(len(labels), columns + 1,
                                figsize=(width, row_height * len(labels) + 0.8),
                                constrained_layout=True, sharey="col", squeeze=False,
                                gridspec_kw={"width_ratios": [0.12] + [1.0] * columns})
    for row, label in enumerate(labels):
        holder = axes[row][0]
        holder.set_axis_off()
        holder.text(0.5, 0.5, label, rotation=90, ha="center", va="center",
                    fontsize=10, fontweight="bold", transform=holder.transAxes)
    return figure, [list(row_axes)[1:] for row_axes in axes]


#: The six overview panels: (kind, y label, title). ``kind`` picks the numbers out
#: of `pooled_levels` and `pooled_energy`; x is the model and the bars are the
#: wordings. ``{score}`` is filled in with `score_name`, so the score panel says
#: whether it is the v2 or the v1 reward.
OVERVIEW_SPECS = (("episodes", "% episodes completed",
                   "goal reached (completed / played, cells pooled)"),
                  ("points", "mean score (points, {score})", "mean score ({score})"),
                  ("episode", "seconds",
                   "one episode (whole agent loop, whisker = sem)"),
                  ("llm_calls", "LLM requests per episode", "LLM requests per episode"),
                  ("energy", "joules", "energy per episode (gross draw)"),
                  ("joules_per_point", "joules per point",
                   "energy per point gained (lower is better)"))


def _overview_series(kind, names, pooled, measured, level):
    """The heights, labels and whiskers of one wording in one overview panel.

    ``pooled`` is ``{model: {level: stats}}`` from `pooled_levels`, ``measured``
    the same shape from `pooled_energy` and may be empty. Returns three lists of
    ``len(names)``: the bar height (0 where the model has no such cell), the label
    over the bar (``None`` for a gap) and the whisker (``None`` when the panel has
    none - only the episode clock carries one).
    """
    heights, texts, errors = [], [], []
    for name in names:
        stats = pooled.get(name, {}).get(level)
        energy_stats = measured.get(name, {}).get(level)
        height, text, error = 0.0, None, None
        if kind == "episodes" and stats:
            height = stats["completion_rate"] or 0.0
            text = f"{stats['completed']}/{stats['played']}"
        elif kind == "points" and stats:
            height = stats["mean_points"] or 0.0
            text = f"{stats['mean_points']:.0f}"
        elif kind == "episode" and stats:
            height = stats["mean_s_episode"] or 0.0
            text = f"{stats['mean_s_episode']:.1f}"
            error = stats["sem_s_episode"] or 0.0
        elif kind == "llm_calls" and stats:
            height = stats["mean_llm_calls"] or 0.0
            text = f"{stats['mean_llm_calls']:.1f}"
        elif kind == "energy" and energy_stats:
            value = energy_stats["mean_energy_j"]
            height = value or 0.0
            text = f"{value:,.0f}" if value is not None else None
        elif kind == "joules_per_point" and energy_stats:
            # A wording whose pooled runs earned no point has no joule-per-point
            # figure at all (`_ratio` records ``""``, `_mean` answers ``None``):
            # the bar is a gap with no label, not a labelling crash.
            value = energy_stats["mean_j_per_point"]
            height = value or 0.0
            text = f"{value:,.1f}" if value is not None else None
        heights.append(height)
        texts.append(text)
        errors.append(error)
    return heights, texts, errors


def plot_overview(models, path, dpi=150, points_field="points_v2", energy=None):
    """Every model on one page: six panels, x = model, bars = wording.

    The per-model figure answers "what did this model do"; this one answers "does
    the wording do the same thing everywhere", with a model's preset/task cells
    pooled into one bar per wording (`pooled_levels`) so that no cell's farm gets
    a longer axis than another's. Completion counts the pooled episodes (``k/n``
    next to the bar), the episode clock carries its sem, and the two energy panels
    say ``no energy recorded`` on a batch that was never measured - a gap is not a
    zero bar. The by-cell figures are what says whether the pooled mean hides a
    step between two farms.
    """
    names = list(models)
    pooled = OrderedDict((name, pooled_levels(cells)) for name, cells in models.items())
    measured = OrderedDict()
    for name in names:
        rows = (energy or {}).get(name)
        if rows:
            measured[name] = pooled_energy(rows)
    levels = level_order({level for stats in pooled.values() for level in stats})
    step = _step(len(levels))
    positions = list(range(len(names)))
    offsets = {level: [position + _bar_offset(len(levels), index, step)
                       for position in positions]
               for index, level in enumerate(levels)}

    # Two panels across, three down: a panel has to be wide enough for five models
    # x three wordings and a value label over each bar, and a third column would
    # leave the joule figures of two neighbouring bars on top of each other.
    figure, axes = plt.subplots(3, 2, figsize=(15.5, 13.2), constrained_layout=True)
    figure.suptitle("all models - the wording effect, task cells pooled per model",
                    fontsize=12)
    for axis, (kind, ylabel, title) in zip(axes.ravel(), OVERVIEW_SPECS):
        recorded = False
        for level in levels:
            heights, texts, errors = _overview_series(kind, names, pooled, measured,
                                                      level)
            recorded = recorded or any(heights)
            whiskers = errors if kind == "episode" else None
            bars = axis.bar(offsets[level], heights, step, label=level,
                            color=LEVEL_COLORS.get(level, "#333333"),
                            edgecolor="white", yerr=whiskers, capsize=2,
                            error_kw={"elinewidth": 0.8, "ecolor": "0.3"})
            if kind == "episodes":
                anchors = [max(height, 5.0) for height in heights]
            elif whiskers:
                anchors = [height + (error or 0.0)
                           for height, error in zip(heights, errors)]
            else:
                anchors = None
            _label_bars(axis, bars, texts, anchor=anchors, fontsize=6)
        score = {"score": score_name(points_field)}
        _clean(axis, ylabel.format(**score))
        axis.set_title(title.format(**score), fontsize=10)
        if recorded:
            _headroom(axis)
        else:
            # A measured batch only; an unmeasured one has no joule figure at all,
            # and four empty panels must say why rather than read as zero cost.
            axis.text(0.5, 0.5, "no energy recorded" if kind in ("energy",
                                                                 "joules_per_point")
                      else "no data recorded", transform=axis.transAxes,
                      ha="center", va="center", fontsize=10, color="0.45")
            axis.set_ylim(0, 1)
        axis.set_xticks(positions)
        axis.set_xticklabels(names, fontsize=7, rotation=12, ha="right",
                             rotation_mode="anchor")
        axis.set_xlim(-0.6, len(names) - 0.4)
    figure.legend(handles=wording_handles(levels), title="wording",
                  loc="outside lower center", ncol=len(levels), frameon=False,
                  fontsize=8, title_fontsize=8)
    return _save(figure, path, dpi)


def plot_completion_by_cell(models, path, dpi=150, points_field="points_v2"):
    """Every model on one task cell: one row per cell, x = model, bars = wording.

    The same three panels as `plot_completion` with the model moved from the
    figure title to the x axis, so the question is "for this farm, do all the
    models answer the wording the same way" - which five per-model figures cannot
    answer. The y axis is shared down each column: a 40 % bar in the top row is
    the same height as a 40 % bar in the last one.
    """
    cells = _cells_of(models)
    panels = [_by_cell(models, cell) for cell in cells]
    figure, axes = _grid([cell_label(cell) for cell in cells], 3, 17.5, 3.6)
    for row, cell in enumerate(cells):
        _draw_completion(axes[row], panels[row], points_field, header=(row == 0),
                         tick=model_label, tick_fontsize=7)
    bottom, top, below_zero = _score_limits(panels)
    for row in range(len(cells)):
        axes[row][0].set_ylim(0, 118)
        axes[row][1].set_ylim(bottom, top)
        if below_zero:
            axes[row][1].axhline(0.0, color="0.35", linewidth=0.6)
        axes[row][2].set_ylim(0, 100)
    figure.suptitle("all models - task completion by instruction directness "
                    "(one row per task cell)", fontsize=12)
    handles = wording_handles(_levels_of_models(models)) + _stop_handles(models)
    figure.legend(handles=handles,
                  title="colour = wording (bars) / stop reason (stack)",
                  loc="outside lower center", ncol=min(len(handles), 6),
                  frameon=False, fontsize=7, title_fontsize=8)
    return _save(figure, path, dpi)


def plot_latency_by_cell(models, path, dpi=150):
    """Every model on one task cell, the three clocks side by side.

    `plot_latency` with the model on the x axis, one row per preset/task cell.
    The y top of a column is set once, from the tallest bar with its whisker in
    any row: `_headroom` per row would multiply the shared limit once per row and
    shrink every bar below the first.
    """
    cells = _cells_of(models)
    figure, axes = _grid([cell_label(cell) for cell in cells], len(LATENCY_SPECS),
                         17.5, 3.6)
    peaks = {}
    for row, cell in enumerate(cells):
        panel = _by_cell(models, cell)
        for column, spec in enumerate(LATENCY_SPECS):
            _levels, peaks[(row, column)] = _draw_latency_panel(
                axes[row][column], panel, spec, header=(row == 0), headroom=False,
                tick=model_label, tick_fontsize=7)
    for column in range(len(LATENCY_SPECS)):
        top = max(peaks[(row, column)] for row in range(len(cells)))
        axes[0][column].set_ylim(0, top * 1.18 if top > 0 else 1)
    figure.suptitle("all models - latency per scope (one row per task cell)",
                    fontsize=12)
    levels = _levels_of_models(models)
    figure.legend(handles=wording_handles(levels), title="wording",
                  loc="outside lower center", ncol=len(levels), frameon=False,
                  fontsize=8, title_fontsize=8)
    return _save(figure, path, dpi)


def plot_energy_by_cell(models, path, dpi=150):
    """Every model on one task cell, the three energy panels side by side.

    `plot_energy` with the model on the x axis, one row per preset/task cell and
    a y top per column, set once from the tallest bar of any row - see
    `plot_latency_by_cell`. Only called for a batch that was measured; a batch
    without ``gpu_energy_logs/`` never gets the file rather than a page of
    ``no energy recorded``.
    """
    cells = _cells_of(models)
    figure, axes = _grid([cell_label(cell) for cell in cells], len(ENERGY_SPECS),
                         17.5, 3.6)
    peaks = {}
    for row, cell in enumerate(cells):
        panel = _by_cell(models, cell)
        for column, spec in enumerate(ENERGY_SPECS):
            _levels, peaks[(row, column)] = _draw_energy_panel(
                axes[row][column], panel, spec, header=(row == 0), headroom=False,
                tick=model_label, tick_fontsize=7, label_fontsize=6)
    for column in range(len(ENERGY_SPECS)):
        top = max(peaks[(row, column)] for row in range(len(cells)))
        axes[0][column].set_ylim(0, top * 1.18 if top > 0 else 1)
    figure.suptitle("all models - what an episode costs (one row per task cell)",
                    fontsize=12)
    levels = _levels_of_models(models)
    figure.legend(handles=wording_handles(levels), title="wording",
                  loc="outside lower center", ncol=len(levels), frameon=False,
                  fontsize=8, title_fontsize=8)
    return _save(figure, path, dpi)


def plot_tradeoff_by_cell(models, path, dpi=150):
    """Every model in one plane per task cell: completion rate against wall clock.

    One point per model x wording. x is the cell's mean episode seconds (log
    scale), y its completion rate - the two numbers the right panel of
    `plot_tradeoff` joins with a dashed line for a single model. Colour is the
    wording, the marker shape is the model, so a wording that pushes a model up
    (more completions) and to the right (more seconds) is visible for all of them
    in the same plane. Marker size is constant here: it carried the mean LLM calls
    per cell, and with five models in the plane that would be a second size
    scale nobody could read.
    """
    cells = _cells_of(models)
    names = list(models)
    markers = {name: MODEL_MARKERS[index % len(MODEL_MARKERS)]
               for index, name in enumerate(names)}
    figure, axes = plt.subplots(1, len(cells), figsize=(5.8 * len(cells), 4.6),
                                constrained_layout=True, sharey=True, squeeze=False)
    for column, cell in enumerate(cells):
        axis = axes[0][column]
        times = []
        for name, level_cells in _by_cell(models, cell).items():
            for level, stats in level_cells.items():
                if stats["mean_s_episode"] is None or stats["completion_rate"] is None:
                    continue
                times.append(stats["mean_s_episode"])
                axis.scatter(stats["mean_s_episode"], stats["completion_rate"],
                             marker=markers[name], s=48,
                             color=LEVEL_COLORS.get(level, "#333333"),
                             edgecolor="white", linewidth=0.6, zorder=3)
        axis.set_xscale("log")
        _plain_ticks(axis, times)
        axis.set_xlabel("mean episode time (s, log scale)", fontsize=9)
        axis.set_title(cell_label(cell), fontsize=10)
        axis.set_ylim(-6, 110)
        _clean(axis, "completion rate (%)" if column == 0 else None)
    figure.suptitle("all models - does the better-completing wording also cost "
                    "more wall clock?", fontsize=12)
    figure.legend(handles=wording_handles(_levels_of_models(models)), title="wording",
                  loc="outside lower left", frameon=False, fontsize=8, title_fontsize=8)
    figure.legend(handles=[Line2D([], [], marker=markers[name], linestyle="",
                                  markersize=7, color="0.35", label=name)
                           for name in names],
                  title="model", loc="outside lower right", frameon=False, fontsize=8,
                  title_fontsize=8)
    return _save(figure, path, dpi)


#: The processed stats each figure family draws: the keys of `_cell_stats` /
#: `_energy_cell_stats` a panel reads, and never the per-episode ``episodes`` rows.
COMPLETION_FIELDS = ("n", "played", "errors", "completed", "completion_rate",
                     "stop_counts", "mean_points")
LATENCY_FIELDS = ("n", "played", "errors", "mean_llm_calls", "mean_tool_calls",
                  "mean_s_llm", "mean_s_tool", "mean_s_episode", "sem_s_episode",
                  "mean_llm_seconds", "mean_tool_seconds")
#: The tokens a cell bought (``tokens.json``) - the per-episode means with the
#: spread, the cell's sums, and what one model turn carried. ``mean_input_tokens``
#: and ``sum_input_tokens`` are the context the wording cost, not a constant: a
#: phrasing that keeps the episode open longer pays it again on every turn.
TOKEN_FIELDS = ("n", "played", "errors", "mean_input_tokens", "mean_output_tokens",
                "mean_total_tokens", "sd_total_tokens", "sum_input_tokens",
                "sum_output_tokens", "sum_tokens", "mean_tokens_per_llm_call")
#: The walk a cell's episodes took (``action_trajectory.json``) - the histogram of
#: the ``tool_calls`` sequences and of their ``tool_calls_deduped`` form, plus the
#: means a table or a panel needs without re-counting the histogram. ``mean_tool_calls``
#: comes from `_cell_stats` (the summary's ``no_of_tool_calls``) so the count in this
#: file is the same number as in ``latency.json``.
TRAJECTORY_FIELDS = ("n", "played", "errors", "mean_tool_calls",
                     "mean_tool_calls_deduped", "mean_repeated_tool_calls",
                     "mean_distinct_actions", "mean_action_counts",
                     "mean_action_counts_deduped", "distinct_trajectories",
                     "trajectories", "trajectories_deduped")
#: `_energy_cell_stats`' ``mean_points`` is left out on purpose: it averages the
#: energy record's own ``points`` field, not the ``points_field`` score the score
#: panels draw, so writing it next to ``completion.json`` would be two different
#: averages wearing one name.
ENERGY_FIELDS = ("n", "n_ok", "played", "errors", "completed", "completion_rate",
                 "mean_energy_j", "sd_energy_j", "mean_net_energy_j",
                 "mean_avg_power_w", "peak_power_w", "mean_j_per_point",
                 "mean_j_per_llm_call", "mean_episode_time")


def _rounded(value):
    """A float to three decimals for the JSON, as `write_table` rounds its CSV.

    A dict is rounded value by value and keeps its order - ``stop_counts``,
    ``mean_action_counts`` and the trajectory histograms are objects inside the cell
    and must not be flattened into one number.
    """
    if isinstance(value, dict):
        return OrderedDict((key, _rounded(item)) for key, item in value.items())
    return round(value, 3) if isinstance(value, float) else value


def _cell_json(cells, fields):
    """``{model: {"<preset>/<task>": {level: {field: value}}}}`` - the stats only.

    A tuple cannot be a JSON object key, so a preset/task pair is written as
    ``"<preset>/<task>"``. Only the named ``fields`` travel: the per-episode rows
    (``episodes``) are the raw data behind these numbers, not the numbers a panel
    draws, so they stay in the summaries and the energy tree. A stat the cell never
    produced is written as ``null``, never as a zero.
    """
    payload = OrderedDict()
    for model, model_cells in cells.items():
        by_cell = OrderedDict()
        for (preset, task), levels in model_cells.items():
            by_level = OrderedDict()
            for level, stats in levels.items():
                by_level[level] = OrderedDict(
                    (field, _rounded(stats.get(field))) for field in fields)
            by_cell[f"{preset}/{task}"] = by_level
        payload[model] = by_cell
    return payload


def _write_json(path, payload):
    """Write one ``indent=2`` JSON file, utf-8; returns its path."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def write_plots_json(out_folder, models, measured=None):
    """The processed numbers behind the figures as JSON files; returns their paths.

    One file per figure family, each ``{model: {"<preset>/<task>": {level: stats}}}``
    of the processed numbers that family's panels read: ``completion.json``
    (completion rate, score, stop-reason counts), ``latency.json`` (the three clocks
    with the counts they were averaged over), and - on a measured batch -
    ``energy.json`` (the joule figures, the watts and their spread). Two more carry
    the numbers no panel draws yet, from the same cells and the same rows:
    ``tokens.json`` (input, output and total tokens, per episode and as the cell's
    sum, with the tokens one model turn carried) and ``action_trajectory.json``
    (the ``tool_calls`` walk of the cell and its ``tool_calls_deduped`` form). The
    per-episode rows are not repeated in any of them: those are the raw data, and
    these files are the numbers the bars stand for. A batch that was not measured
    with ``gpu_energy_cons.py`` has no energy figure, so it gets no
    ``energy.json`` either.
    """
    paths = [
        _write_json(os.path.join(out_folder, COMPLETION_JSON),
                    _cell_json(models, COMPLETION_FIELDS)),
        _write_json(os.path.join(out_folder, LATENCY_JSON),
                    _cell_json(models, LATENCY_FIELDS)),
        _write_json(os.path.join(out_folder, TOKENS_JSON),
                    _cell_json(models, TOKEN_FIELDS)),
        _write_json(os.path.join(out_folder, TRAJECTORY_JSON),
                    _cell_json(models, TRAJECTORY_FIELDS)),
    ]
    if measured:
        paths.append(_write_json(os.path.join(out_folder, ENERGY_JSON),
                                 _cell_json(measured, ENERGY_FIELDS)))
    return paths


def write_combined(models, out_folder, dpi=150, points_field="points_v2", energy=None):
    """The all-model figures of a batch into one folder; returns the written paths.

    ``models`` is `aggregate`'s ``{model: {cell: {level: stats}}}`` and ``energy``
    maps a model to its measured run rows (``gpu_logs.episode_rows`` keyed by
    `instructions.model_folder`); an empty ``energy`` means the batch was not
    measured with ``gpu_energy_cons.py``, and then no ``energy_by_cell.png`` is
    written - a page of empty energy panels is not a figure. Next to the figures go
    the processed numbers they were drawn from, as ``completion.json``,
    ``latency.json``, ``tokens.json``, ``action_trajectory.json`` and (measured
    batches) ``energy.json`` (`write_plots_json`).
    """
    os.makedirs(out_folder, exist_ok=True)
    paths = [
        plot_overview(models, os.path.join(out_folder, "overview_by_model.png"),
                      dpi=dpi, points_field=points_field, energy=energy),
        plot_completion_by_cell(models,
                                os.path.join(out_folder, "completion_by_cell.png"),
                                dpi=dpi, points_field=points_field),
        plot_latency_by_cell(models, os.path.join(out_folder, "latency_by_cell.png"),
                             dpi=dpi),
        plot_tradeoff_by_cell(models, os.path.join(out_folder, "tradeoff_by_cell.png"),
                              dpi=dpi),
    ]
    measured = None
    if energy:
        # `plot_energy_by_cell` wants the same shape `aggregate` gives, so the run
        # rows are binned into cells first - `energy_cells` is that binning.
        measured = OrderedDict((model, energy_cells(rows))
                               for model, rows in energy.items() if rows)
        paths.append(plot_energy_by_cell(
            measured, os.path.join(out_folder, "energy_by_cell.png"), dpi=dpi))
    paths.extend(write_plots_json(out_folder, models, measured))
    return paths


#: Columns of ``latency_completion.csv`` - the aggregated numbers behind the bars.
AGGREGATE_FIELDS = ("model", "preset", "task", "level", "episodes", "played", "errors",
                    "completed", "completion_rate", "mean_points", "mean_llm_calls",
                    "mean_tool_calls", "mean_s_llm", "mean_s_tool", "mean_s_episode",
                    "sem_s_episode", "mean_llm_seconds", "mean_tool_seconds")


def write_table(path, model, cells):
    """One row per model x preset x task x level, rounded floats, ``None`` holes."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(AGGREGATE_FIELDS))
        writer.writeheader()
        for (preset, task), levels in cells.items():
            for level, cell_stats in levels.items():
                row = {"model": model, "preset": preset, "task": task,
                       "level": level, "episodes": cell_stats["n"],
                       "played": cell_stats["played"], "errors": cell_stats["errors"],
                       "completed": cell_stats["completed"]}
                for field in AGGREGATE_FIELDS:
                    if field in row:
                        continue
                    value = cell_stats.get(field)
                    row[field] = round(value, 3) if isinstance(value, float) else value
                writer.writerow(row)
    return path


def write(log_folder, out_folder=None, dpi=150, points_field="points_v2",
          combined=True, combined_folder=None):
    """Every figure and the table of a batch folder; returns the written paths.

    The figures are per model (a batch may hold several), written into
    ``<log_folder>/figures`` unless ``out_folder`` says otherwise, and named after
    the sanitised model id so two models never overwrite each other.

    ``combined`` also writes the all-model figures into
    ``<log_folder>/combined_figures`` - a sibling of the per-model folder, so
    ``--out-folder`` moves it too - or into ``combined_folder`` when that is
    given; `write_combined` says what is drawn there.

    ``points_field`` picks the score the score panels show: ``points_v2`` - the
    bounded, completion-first score - by default, or ``points_gained`` for the sim's
    live v1 reward. A batch that carries the key for not one episode was measured
    before v2 existed; it falls back to ``points_gained`` and says so, because empty
    score bars look like a bug rather than like an old batch.

    A batch that was measured with ``gpu_energy_cons.py`` also gets the energy
    figures per model (the series one only where the runs still have their CSV); a
    plain batch has no ``gpu_energy_logs/``, so `gpu_logs.episode_rows` returns
    nothing and the same call draws exactly what it always drew - the energy figures
    are additive, never a second command.
    """
    log_folder = os.path.abspath(log_folder)
    episodes = collect(log_folder, points_field)
    if not episodes:
        print(f"no episode summaries under {log_folder} - nothing to plot")
        return []
    missing = len([episode for episode in episodes if episode["points"] is None])
    if points_field != "points_gained" and missing == len(episodes):
        # Not one episode carries the key: the batch predates it. Falling back beats
        # a figure of empty score bars with a note underneath that nobody reads.
        print(f"note: no episode under {log_folder} has {points_field} - this batch "
              f"predates it; plotting points_gained (v1) instead")
        points_field = "points_gained"
        episodes = collect(log_folder, points_field)
        missing = len([episode for episode in episodes if episode["points"] is None])
    # Say it out loud: only v1 is what the sim paid, and the figures say which is drawn.
    print(f"score: {points_field} - "
          + ("the bounded, completion-first score" if points_field == "points_v2"
             else "the sim's live v1 reward"))
    if missing:
        # A partly migrated batch: re-running those episodes is the only fix that
        # keeps one score on one axis.
        print(f"note: {missing} of {len(episodes)} episode(s) have no {points_field} "
              f"and are left out of the score means")
    models = aggregate(episodes)

    # Keyed by the sanitised id: the tree's folders are named with
    # `instructions.model_folder`, the summaries by whatever id the child recorded,
    # and both go through the same sanitiser the batch folder uses.
    measured = OrderedDict()
    for row in gpu_logs.episode_rows(log_folder):
        measured.setdefault(
            instructions.model_folder(str(row.get("model", ""))), []).append(row)

    out_folder = os.path.abspath(out_folder or os.path.join(log_folder, "figures"))
    os.makedirs(out_folder, exist_ok=True)

    paths = []
    plotted_keys = set()
    for model, cells in models.items():
        stem = os.path.join(out_folder, instructions.sanitise(model))
        plotted_keys.add(instructions.sanitise(model))
        paths.append(plot_completion(model, cells, f"{stem}_completion.png", dpi=dpi,
                                     points_field=points_field))
        paths.append(plot_latency(model, cells, f"{stem}_latency.png", dpi=dpi))
        paths.append(plot_tradeoff(model, cells, f"{stem}_tradeoff.png", dpi=dpi,
                                   points_field=points_field))
        paths.append(write_table(f"{stem}_latency_completion.csv", model, cells))
        bars = sum(len(levels) for levels in cells.values())
        plotted = sum(cell["n"] for levels in cells.values() for cell in levels.values())
        print(f"{model}: {plotted} episode(s), {len(cells)} preset/task "
              f"pair(s), {bars} bar(s)")
        runs = measured.get(instructions.model_folder(model))
        if not runs:
            continue
        paths.append(plot_energy(model, energy_cells(runs), f"{stem}_energy.png",
                                 dpi=dpi))
        series = collect_series(log_folder, runs)
        if series:
            paths.append(plot_energy_series(model, series,
                                            f"{stem}_energy_series.png", dpi=dpi))
        print(f"{model}: {len(runs)} measured run(s) with energy, "
              f"{len(series)} with a series")
    for key, runs in measured.items():
        if key not in plotted_keys:
            # Not an error: a measured run whose summaries were cleaned up, or a
            # model folder that arrived after this batch's episodes were plotted.
            print(f"note: {key} has {len(runs)} energy record(s) but no episode "
                  f"summaries - not plotted")
    print(f"figures: {out_folder}")
    for path in paths:
        print(f"  {os.path.basename(path)}")
    if combined:
        # The same numbers with the models on the x axis: a sibling folder of the
        # per-model one, so a batch that was re-plotted elsewhere keeps its pairs.
        combined_folder = os.path.abspath(
            combined_folder or os.path.join(os.path.dirname(out_folder), COMBINED_FOLDER))
        energy = OrderedDict(
            (model, measured[instructions.model_folder(model)])
            for model in models if instructions.model_folder(model) in measured)
        combined_paths = write_combined(models, combined_folder, dpi=dpi,
                                        points_field=points_field, energy=energy)
        print(f"combined figures: {combined_folder}")
        for path in combined_paths:
            print(f"  {os.path.basename(path)}")
    else:
        combined_paths = []
    for path in combined_paths:
        paths.append(path)
    return paths


def main(argv=None):
    """``python plots.py [--log-folder <folder>]`` - the same from the module.

    Re-plots a finished batch: no server, no LLM, no catalogue file - only the
    ``_summary.json`` files that are already there. Without ``--log-folder`` the
    batch folder of this repository is used, so a bare ``python plots.py``
    redraws the figures of ``experiments/instruction_catalogue`` with the v2 score;
    ``--points-field points_gained`` redraws them with the sim's v1 reward instead.
    The per-model figures go to ``figures/`` and the all-model ones to
    ``combined_figures/`` next to it (``--no-combined`` skips the second set).
    """
    parser = argparse.ArgumentParser(
        prog="plots.py",
        description="Plot task completion, the latency clocks and - for a batch "
                    "measured with gpu_energy_cons.py - the GPU energy of a "
                    "catalogue batch folder.")
    parser.add_argument("--log-folder", default=DEFAULT_LOG_FOLDER,
                        help="batch folder (or one model's sub-folder) to read "
                             "(default: <repo>/experiments/instruction_catalogue)")
    parser.add_argument("--out-folder", default=None,
                        help="where the PNGs/CSV go (default: <log-folder>/figures)")
    parser.add_argument("--combined-folder", default=None,
                        help="where the all-model PNGs go (default: a "
                             "combined_figures folder next to the per-model one, "
                             "i.e. <log-folder>/combined_figures)")
    parser.add_argument("--no-combined", action="store_true",
                        help="skip the all-model figures and write the per-model "
                             "ones only")
    parser.add_argument("--dpi", type=int, default=150, help="PNG resolution")
    parser.add_argument("--points-field", default="points_v2",
                        choices=("points_gained", "points_v2"),
                        help="which summary key is the score: points_v2 (the "
                             "bounded, completion-first score, the default) or "
                             "points_gained (the sim's live v1 reward). A batch with "
                             "no points_v2 at all falls back to points_gained")
    args = parser.parse_args(argv)
    return 0 if write(args.log_folder, args.out_folder, args.dpi, args.points_field,
                      combined=not args.no_combined,
                      combined_folder=args.combined_folder) else 1


def level_order(present):
    """``direct, indirect, implicit`` first (catalogue order), then any extras."""
    known = [level for level in instructions.LEVELS if level in present]
    return known + sorted(set(present) - set(instructions.LEVELS))


def levels_of(cells):
    """The levels present in a ``{cell: {level: ...}}`` mapping, in `level_order`."""
    return level_order({level for level_cells in cells.values()
                        for level in level_cells})


def cell_label(cell):
    """``plant + water (easy)`` - the axis tick of one preset/task pair."""
    preset, task = cell
    return f"{TASK_SHORT.get(task, task)} ({preset})"


def model_label(model):
    """The axis tick of a model in the combined figures: its id, as recorded."""
    return model


#: One letter per task group, for the annotation of the trade-off panel.
TASK_CODE = {"plant_crop_water_task": "P", "harvest_crop_task": "H",
             "harvest_crop_earn_money_task": "M"}


def cell_code(cell):
    """``P-E`` - task initial and preset initial (``plant + water`` at ``easy``)."""
    preset, task = cell
    return f"{TASK_CODE.get(task, '?')}-{preset[0].upper()}"


if __name__ == "__main__":
    raise SystemExit(main())
