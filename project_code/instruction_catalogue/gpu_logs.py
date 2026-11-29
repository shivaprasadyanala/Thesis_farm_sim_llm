"""Where the energy of a measured batch is kept, and in which shape.

``gpu_energy_cons.py`` wraps every episode of the catalogue in one NVML envelope;
``measure_cpu_energy.py`` wraps the same episode in one CPU package envelope when
the driver was asked for it (``--cpu``/``--cpu-only``). This module owns the
*files* those envelopes produce, the way `results` owns the score tables - and it
owns them twice, in two sibling trees that differ in nothing but their `Layout`::

    <log-folder>/gpu_energy_logs/                the NVML envelope (Layout `GPU`)
        all_gpu_logs_per_episode_per_model.csv   wide:   one row per episode
        all_gpu_samples.csv                      long:   one row per NVML sample
        energy_by_cell.csv                       means per model x task x level
        baselines.json                           idle baselines, and when measured
        <model>/                                 one folder per model id
            episodes.csv                         this model's rows of the wide table
            <run>.json                           envelope + matrix cell + the row
            <run>.csv                            the NVML time series, as sampled

    <log-folder>/cpu_energy_logs/                the package counter (Layout `CPU`)
        all_cpu_logs_per_episode_per_model.csv   same columns as the GPU wide table
        all_cpu_samples.csv                      one row per RAPL sample
        energy_by_cell.csv                       same shape, CPU joules
        baselines.json                           idle package power, and when taken
        <model>/
            episodes.csv
            <run>.json                           meter summary + matrix cell + the row
            <run>.csv                            the RAPL time series, as sampled

The two trees share every field name of the row (`energy_j`, `avg_power_w`,
`peak_power_w`, `net_energy_j`, `method`, `samples`, ...), so the same episode can
be joined across them on ``run`` and added up; what differs is the tree root, the
file names, the counter the samples carry (millijoules from NVML, microjoules from
RAPL) and the ``method`` that says which instrument answered.

Why this shape
--------------
* **The series stays raw.** ``<run>.csv`` is a copy of the instrument's own file
  (``unix_time_s, utc, energy_mj|energy_uj, power_w``), untouched - evidence a
  reviewer can re-integrate. The GPU agent names that file after the run too
  (``/start?name=``), so ``~/alems-telemetry`` and the batch folder show the same
  name; a re-measured run is suffixed instead of overwriting the first attempt, and
  ``row["series"]`` - not a guessed file name - is what says which file belongs to
  which run.
* **A wide table is what statistics need.** ``all_gpu_logs_per_episode_per_model.csv``
  joins the energy of a run with its score, tokens, stop reason and verdict: one
  row per episode, every model, ready for pandas and directly comparable with the
  plain batch's ``_catalogue_*.csv``.
* **A long table is what plots need.** ``all_gpu_samples.csv`` holds one row per
  sample with ``elapsed_s`` and the cumulative ``energy_j`` since the run started,
  so "power draw over an episode" and "when did the spike happen" are one
  ``groupby`` away and never need the per-run files again.
* **Cells are what a chapter table needs.** ``energy_by_cell.csv`` averages a cell
  (model x task x level) over its phrasings and repeats with the spread next to the
  mean - a mean without its sd hides a 0.5x/2x split.
* **The per-run JSON is the source of truth.** It carries the row that appears in
  the tables, so every table is a *projection*: delete them and
  ``python -m instruction_catalogue.gpu_logs <log-folder>`` rebuilds them from the
  run files. No number is derived twice, and a half-written table cannot outlive
  the data it claims to summarise.

Where it lives
--------------
A tree sits inside the batch's ``--log-folder`` by default, because an experiment
folder should be one self-contained unit that can be archived, copied into the
thesis repo or re-analysed later. ``A_LEMS_GPU_LOGS`` (GPU) and ``A_LEMS_CPU_LOGS``
(CPU) - the layouts' ``env_root`` - override the root for the case where the data
belongs outside the batch folder (a shared ``telemetry/`` tree, a second disk); a
relative value is resolved against the batch folder, so
``A_LEMS_CPU_LOGS=telemetry/cpu_energy_logs`` gives::

    <log-folder>/telemetry/cpu_energy_logs/<model>/<run>.csv

Per-model sub-folders use `instructions.model_folder`, the sanitising the batch
itself uses for its episode folders, so a model's energy files and its episode
logs always sit under the same name.

Units
-----
Joules, seconds, watts, as the instrument reports them. ``net_energy_j`` is
``energy_j - baseline_w * duration_s`` and only exists when an idle baseline was
taken; a missing baseline is an empty cell, never a made-up zero. ``peak_power_w``
is the highest *sample* of the envelope (an NVML poll interval on the GPU, a RAPL
sampling interval on the CPU), not an instantaneous maximum.
"""

import argparse
import csv
import json
import os
import shutil
from collections import OrderedDict
from datetime import datetime, timezone
from statistics import mean, stdev

from . import instructions

#: Order of the levels inside a cell table (the batch's own order).
LEVEL_ORDER = {"direct": 0, "indirect": 1, "implicit": 2}

#: Columns of ``all_gpu_logs_per_episode_per_model.csv`` (and of ``episodes.csv``).
#: Three blocks in this order: what was run (the matrix cell), how it ended (the
#: batch's verdict plus the episode's own numbers), what it cost (the envelope).
#: ``j_per_point``/``j_per_llm_call`` are the derived efficiencies a model
#: comparison is actually about, so they are materialised here once instead of
#: being recomputed - slightly differently - in every notebook.
EPISODE_FIELDS = (
    "run", "model", "task", "level", "prompt_index", "repeat", "seed", "preset",
    "objective",
    "exit_code", "stop_reason", "seconds", "episode_time", "points", "completed",
    "llm_calls", "tool_calls", "input_tokens", "output_tokens",
    "energy_j", "net_energy_j", "avg_power_w", "peak_power_w", "duration_s",
    "baseline_w", "method", "samples", "j_per_point", "j_per_llm_call",
    "gpu_run_id", "start_utc", "stop_utc",
    "series", "host_csv", "episode_log",
)

#: Columns of ``all_gpu_samples.csv``: the episode identity left, the sample right.
#: ``energy_j`` is cumulative since the run's first sample (counter difference, or
#: the trapezoidal integral when the GPU has no counter), so one column means
#: "joules since the run started" on every GPU. The raw counter column is the one
#: field a `Layout` renames - ``energy_mj`` for NVML's millijoules, ``energy_uj``
#: for RAPL's microjoules - because that is the name the instrument itself uses.
SAMPLES_FIELDS = (
    "run", "model", "task", "level", "prompt_index", "repeat",
    "sample", "elapsed_s", "unix_time_s", "utc", "power_w", "energy_mj", "energy_j",
)

#: Columns of ``energy_by_cell.csv``.
CELL_FIELDS = (
    "model", "task", "level", "n", "n_ok",
    "energy_j_mean", "energy_j_sd", "energy_j_min", "energy_j_max",
    "net_energy_j_mean", "avg_power_w_mean", "peak_power_w_mean",
    "episode_time_mean", "points_mean", "completed_rate",
    "j_per_point_mean", "j_per_llm_call_mean",
)


class Layout:
    """One energy tree: where it lives, what its files are called, what it counts.

    Two instances exist - `GPU` for the NVML envelope and `CPU` for the package
    counter - and every function below takes one, defaulting to `GPU`. The tree's
    behaviour is therefore written once; the two collectors differ in this table
    only. The *row* fields are the same in both trees, which is what lets the same
    episode be joined across them on ``run`` and its joules added up.
    """

    def __init__(self, name, dirname, env_root, episodes_csv, samples_csv,
                 counter_field, counter_scale, device_key="gpu",
                 extra_fields=(), cells_csv="energy_by_cell.csv",
                 baselines_json="baselines.json", model_episodes_csv="episodes.csv"):
        #: ``"gpu"``/``"cpu"``: the console prefix, the file-name suffix, the key
        #: of `LAYOUTS`.
        self.name = name
        #: Folder of the tree, inside the batch folder unless `env_root` says so.
        self.dirname = dirname
        #: Environment variable naming an alternative root (absolute, or relative
        #: to the batch folder). Read on every call, not at import: a batch can be
        #: pointed elsewhere per run.
        self.env_root = env_root
        #: The cross-model wide table: one row per measured episode.
        self.episodes_csv = episodes_csv
        #: The tidy time series: one row per sample, every episode.
        self.samples_csv = samples_csv
        #: Per-cell means (model x task x level), with the spread next to them.
        self.cells_csv = cells_csv
        #: The idle baselines ``net_energy_j`` was computed against.
        self.baselines_json = baselines_json
        #: Inside a model folder: the wide table restricted to that model.
        self.model_episodes_csv = model_episodes_csv
        #: The counter column of the series, under the name the instrument uses.
        self.counter_field = counter_field
        #: Joules per counter unit (NVML reports millijoules, RAPL microjoules).
        self.counter_scale = counter_scale
        #: Key of the device in ``baselines.json`` (``gpu``/``cpu``).
        self.device_key = device_key
        #: Row fields only this collector fills (``domains`` for the CPU).
        self.extra_fields = tuple(extra_fields)

    @property
    def title(self):
        """``GPU``/``CPU`` - what a figure or a console line calls this tree."""
        return self.name.upper()

    @property
    def fields(self):
        """Columns of the wide table and of the per-model copy."""
        return EPISODE_FIELDS + self.extra_fields

    @property
    def samples_fields(self):
        """Columns of the long table, with this tree's own counter name."""
        return tuple(self.counter_field if field == "energy_mj" else field
                     for field in SAMPLES_FIELDS)

    def __repr__(self):
        return f"Layout({self.name!r}, {self.dirname!r})"


#: The NVML envelope of ``gpu_energy_cons.py``: millijoules, sampled on the host.
GPU = Layout("gpu", "gpu_energy_logs", "A_LEMS_GPU_LOGS",
             "all_gpu_logs_per_episode_per_model.csv", "all_gpu_samples.csv",
             "energy_mj", 1e-3)

#: The package counter of ``measure_cpu_energy.py``: microjoules, sampled in the
#: container. Same row fields plus ``domains`` (which RAPL domains answered).
CPU = Layout("cpu", "cpu_energy_logs", "A_LEMS_CPU_LOGS",
             "all_cpu_logs_per_episode_per_model.csv", "all_cpu_samples.csv",
             "energy_uj", 1e-6, device_key="cpu", extra_fields=("domains",))

#: Both trees, in the order the figures are drawn.
LAYOUTS = (GPU, CPU)


# ---------------------------------------------------------------- the tree

def root(log_folder, layout=GPU):
    """``<log-folder>/<layout.dirname>``, or the layout's ``env_root`` override."""
    override = os.environ.get(layout.env_root)
    if override:
        if not os.path.isabs(override):
            override = os.path.join(log_folder, override)
        return os.path.abspath(override)
    return os.path.join(os.path.abspath(log_folder), layout.dirname)


def model_dir(log_folder, model, layout=GPU):
    """The model's own folder in the tree (the batch's sanitised model id)."""
    return os.path.join(root(log_folder, layout), instructions.model_folder(model))


def run_paths(log_folder, model, run, layout=GPU):
    """``(json, csv)`` of one run: its record and its raw series."""
    folder = model_dir(log_folder, model, layout)
    return os.path.join(folder, f"{run}.json"), os.path.join(folder, f"{run}.csv")


def label(path, base):
    """`path` relative to `base`, forward-slashed; the bare name if it escapes.

    Tables travel (thesis repo, a supervisor's machine), so a recorded path is
    relative to the batch folder whenever the file is inside it - the same rule
    `results` applies to its summary column.
    """
    try:
        relative = os.path.relpath(path, base)
    except ValueError:  # different drive on Windows
        return os.path.basename(path)
    if relative.startswith(os.pardir):
        return str(path).replace(os.sep, "/")
    return relative.replace(os.sep, "/")


def series_path(log_folder, row, layout=GPU):
    """The series file of a recorded run, from the row's own ``series`` column.

    Not ``<run>.csv``: the file name is whatever the agent answered with (a
    re-measured run is suffixed), and older records were written when the agent
    still numbered its own files - the column is the only thing that says which
    file belongs to which run. ``None`` when the run has no series at all.
    """
    name = os.path.basename(str(row.get("series") or "").replace("\\", "/"))
    if not name:
        return None
    return os.path.join(model_dir(log_folder, row.get("model", ""), layout), name)


# ---------------------------------------------------------------- numbers

def _number(text):
    """A float from a CSV/JSON cell, or ``None`` for an empty/unparsable one."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _as_int(text):
    """An int for sorting (``"3"`` -> 3); unparsable sorts first."""
    try:
        return int(text)
    except (TypeError, ValueError):
        return 0


def _ratio(energy_j, per):
    """``energy / per`` rounded to 4 decimals, or ``""`` when that is meaningless."""
    energy, count = _number(energy_j), _number(per)
    if energy is None or not count or count <= 0:
        return ""
    return round(energy / count, 4)


def _mean(values, digits=3):
    """Mean over the numbers present (``None``/``""`` holes do not count)."""
    numbers = [value for value in values if isinstance(value, (int, float))]
    return round(mean(numbers), digits) if numbers else ""


def _spread(values, digits=3):
    """Standard deviation over the numbers present; ``""`` below two samples."""
    numbers = [value for value in values if isinstance(value, (int, float))]
    return round(stdev(numbers), digits) if len(numbers) > 1 else ""


# ---------------------------------------------------------------- the series

def series_rows(path, layout=GPU):
    """Parse one time series into per-sample rows, plus the number of bad lines.

    The instrument writes ``unix_time_s, utc, energy_<unit>, power_w`` and the
    counter is *cumulative*, so the physics is in the differences. Each row
    therefore gets ``energy_j``: the counter difference since the first sample when
    there is a counter, otherwise the trapezoidal integral of ``power_w`` - one
    column, one meaning, whichever instrument answered. ``layout.counter_field`` and
    ``layout.counter_scale`` are the only thing that differs between the GPU's
    millijoules and the CPU's microjoules.

    Integration uses the wall clock because neither instrument logs a monotonic
    one; a clock step during a run then shows up as an odd ``elapsed_s`` in this
    table rather than being silently absorbed.
    """
    try:
        handle = open(path, "r", encoding="utf-8", newline="")
    except OSError as exc:
        print(f"note: cannot read the {layout.name} series {path} ({exc})")
        return [], 1

    rows, skipped = [], 0
    first_time = first_counter = None
    prev_time = prev_power = None
    integrated = 0.0
    with handle:
        for record in csv.DictReader(handle):
            wall = _number(record.get("unix_time_s"))
            power = _number(record.get("power_w"))
            if wall is None or power is None:
                skipped += 1
                continue
            counter = _number(record.get(layout.counter_field))
            if first_time is None:
                first_time, first_counter = wall, counter
            if counter is not None and first_counter is not None:
                energy_j = (counter - first_counter) * layout.counter_scale
            else:
                if prev_time is not None:
                    integrated += 0.5 * (power + prev_power) * (wall - prev_time)
                energy_j = integrated
            prev_time, prev_power = wall, power
            rows.append(OrderedDict((
                ("sample", len(rows) + 1),
                ("elapsed_s", round(wall - first_time, 3)),
                ("unix_time_s", record.get("unix_time_s", "")),
                ("utc", record.get("utc", "")),
                ("power_w", round(power, 3)),
                (layout.counter_field,
                 "" if counter is None else record.get(layout.counter_field, "")),
                ("energy_j", round(energy_j, 3)),
            )))
    return rows, skipped


def series_stats(path, layout=GPU):
    """``(samples, peak_power_w, energy_j)`` of a series, or zeros when unreadable.

    Two of these are data-quality numbers as much as physics: a run whose sample
    count is far below ``duration_s / sample_interval`` was not sampled densely
    enough to trust its average, and the series' ``energy_j`` can be compared with
    the envelope's to catch a counter reset.
    """
    rows, _ = series_rows(path, layout)
    if not rows:
        return 0, "", ""
    return len(rows), max(row["power_w"] for row in rows), rows[-1]["energy_j"]


def series_name(run, source=None):
    """The file name a run's series gets in its model folder.

    The agent names its file after the run, so the copy normally keeps that name and
    the tree and the mount agree. Two cases fall back to ``<run>.csv``: an older
    agent, whose file is still called ``gpu0_<UTC>``, and a re-measured run, which
    the agent had to suffix (``<run>_2``) to keep both attempts - the suffix is part
    of the name it answers with, so it is kept here too, and neither attempt's series
    is silently overwritten.
    """
    stem = os.path.splitext(os.path.basename(str(source or "")))[0]
    if stem and stem not in (".", "..") and (stem == run or stem.startswith(run + "_")):
        return stem + ".csv"
    return os.path.basename(str(run)) + ".csv"


def copy_series(source, target, layout=GPU):
    """Copy the instrument's CSV to the run's own name; a missing file is not fatal.

    For the GPU the source is the host agent's file on the mount
    (``GPU_TELEMETRY_DIR``), which is the host's evidence and may not be there when
    this driver runs on the host itself. The CPU meter writes its series inside the
    container, so it always exists - the copy is then what gives the file its final
    name before the row that names it is written. Either way a failed copy is a
    note, not an exception: the measurement - already in hand - is kept without its
    series.
    """
    try:
        shutil.copyfile(source, target)
        return target
    except OSError as exc:
        print(f"      {layout.name}: no series copy ({exc}); the file is {source}")
        return None


def record(log_folder, model, run, envelope, row, source=None, layout=GPU):
    """Write one measured run into the tree; returns the row as recorded.

    ``envelope`` is what the collector opened and closed (``/start``/``/stop`` for
    the GPU, the meter summary for the CPU), ``row`` the episode row the driver
    already built, ``source`` the collector's own CSV. The written ``<run>.json``
    carries `row`, so the tables are pure projections of the run files and a re-run
    of one episode replaces exactly one row of every table.

    The copy happens before the row is finished because the series adds three
    columns of its own (``samples``, ``peak_power_w`` and the cross-check between
    the two energy figures); an unreadable series leaves them empty instead of
    losing the energy that is already known.
    """
    folder = model_dir(log_folder, model, layout)
    os.makedirs(folder, exist_ok=True)
    json_path, _ = run_paths(log_folder, model, run, layout)

    row = dict(row)
    row["run"] = run
    row["series"] = ""
    if source:
        target = os.path.join(folder, series_name(run, source))
        copied = copy_series(source, target, layout)
        if copied:
            row["series"] = label(copied, log_folder)
    if row["series"]:
        samples, peak, integrated = series_stats(
            os.path.join(log_folder, row["series"]), layout)
        row["samples"] = samples
        # An instrument that reports its own peak (the CPU meter does) knows better
        # than the series: the last sampling interval of a run can be shorter than
        # a full one, and a power computed over it is no peak.
        if row.get("peak_power_w") in ("", None):
            row["peak_power_w"] = peak
        measured = _number(row.get("energy_j"))
        # The integral is rebased to the series' own first row, and every
        # instrument's first row is one sampling interval into the run, so that
        # interval's joules are missing from it by construction. One sample's share
        # is therefore not a disagreement - a bigger one is worth a look.
        slack = measured * max(0.05, 1.25 / max(samples, 1)) if measured else 0
        if measured and integrated != "" and abs(measured - integrated) > slack:
            print(f"      {layout.name}: series says {integrated} J, envelope says "
                  f"{measured} J - check the counter or the sampling")
    else:
        row["samples"] = row.get("samples", "")
        row["peak_power_w"] = row.get("peak_power_w", "")
    row["j_per_point"] = _ratio(row.get("energy_j"), row.get("points"))
    row["j_per_llm_call"] = _ratio(row.get("energy_j"), row.get("llm_calls"))

    payload = OrderedDict((
        ("run", run),
        ("row", OrderedDict((field, row.get(field, "")) for field in layout.fields)),
        ("start", envelope.get("start") or {}),
        ("stop", envelope.get("stop") or {}),
    ))
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return row


# ---------------------------------------------------------------- reading back

def _order(row):
    """Matrix order: model -> task -> level -> phrasing -> repeat."""
    level = str(row.get("level", ""))
    return (str(row.get("model", "")), str(row.get("task", "")),
            LEVEL_ORDER.get(level, 9), level,
            _as_int(row.get("prompt_index")), _as_int(row.get("repeat")))


def episode_rows(log_folder, layout=GPU):
    """Every recorded episode row, in matrix order.

    Read from the per-run JSONs, which are the source of truth: a table can be
    deleted, another model's folder can arrive late, and the answer is still the
    union of the runs that measured something. A corrupt record is reported and
    skipped - one bad file must not make the whole batch unreadable.
    """
    rows = []
    base = root(log_folder, layout)
    if not os.path.isdir(base):
        return rows
    for folder in sorted(os.listdir(base)):
        path = os.path.join(base, folder)
        if not os.path.isdir(path):
            continue
        for name in sorted(os.listdir(path)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(path, name), "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError) as exc:
                print(f"note: cannot read {os.path.join(path, name)} ({exc})")
                continue
            row = payload.get("row") if isinstance(payload, dict) else None
            if isinstance(row, dict) and row.get("run"):
                rows.append(row)
    rows.sort(key=_order)
    return rows


def measured(log_folder, layout=GPU):
    """``{run: row}`` of the runs that already have energy - what ``--resume`` skips.

    A row counts only when the envelope produced a number *and* the episode passed
    the batch's verdict: an episode can own the artefacts of a plain batch run and
    no energy at all, and re-running it is the only way to get its measurement.
    Per layout, because a batch measured with both collectors has two trees and
    ``--resume`` must not skip an episode that only has one of them.
    """
    return {row["run"]: row for row in episode_rows(log_folder, layout)
            if row.get("energy_j") not in ("", None)
            and str(row.get("exit_code")) == "0"}


def cell_rows(rows):
    """``energy_by_cell.csv``: a cell (model x task x level) averaged over its runs.

    Means carry their standard deviation, because a phrasing that costs 0.5x and
    one that costs 2x average to a number that describes neither. ``n`` counts the
    attempts and ``n_ok`` the ones that passed the verdict, so a cell built from
    failures is recognisable instead of merely cheap.
    """
    cells = OrderedDict()
    for row in rows:
        key = (str(row.get("model", "")), str(row.get("task", "")),
               str(row.get("level", "")))
        cells.setdefault(key, []).append(row)

    out = []
    for (model, task, level), group in cells.items():
        energy = [value for value in
                  (_number(row.get("energy_j")) for row in group)
                  if value is not None]
        out.append(OrderedDict((
            ("model", model), ("task", task), ("level", level),
            ("n", len(group)),
            ("n_ok", sum(1 for row in group if str(row.get("exit_code")) == "0")),
            ("energy_j_mean", _mean(energy)),
            ("energy_j_sd", _spread(energy)),
            ("energy_j_min", round(min(energy), 3) if energy else ""),
            ("energy_j_max", round(max(energy), 3) if energy else ""),
            ("net_energy_j_mean",
             _mean([_number(row.get("net_energy_j")) for row in group])),
            ("avg_power_w_mean",
             _mean([_number(row.get("avg_power_w")) for row in group])),
            ("peak_power_w_mean",
             _mean([_number(row.get("peak_power_w")) for row in group])),
            ("episode_time_mean",
             _mean([_number(row.get("episode_time")) for row in group])),
            ("points_mean", _mean([_number(row.get("points")) for row in group])),
            ("completed_rate",
             round(sum(1 for row in group if row.get("completed") is True)
                   / len(group), 3)),
            ("j_per_point_mean",
             _mean([_number(row.get("j_per_point")) for row in group], 4)),
            ("j_per_llm_call_mean",
             _mean([_number(row.get("j_per_llm_call")) for row in group], 4)),
        )))
    return out


def _write_csv(path, fields, rows):
    """Rewrite one CSV from scratch: a table never survives its own data."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields),
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return path


def write_tables(log_folder, layout=GPU):
    """Rewrite the wide table, the per-model copies and the cell table.

    Called after *every* measured episode, so an interrupted batch leaves tables
    that match the runs on disk instead of a header plus whatever was flushed last.
    Returns ``{name: path}`` for the console.
    """
    base = root(log_folder, layout)
    os.makedirs(base, exist_ok=True)
    rows = episode_rows(log_folder, layout)

    paths = {"episodes": _write_csv(os.path.join(base, layout.episodes_csv),
                                    layout.fields, rows),
             "cells": _write_csv(os.path.join(base, layout.cells_csv),
                                 CELL_FIELDS, cell_rows(rows))}

    folders = OrderedDict()
    for row in rows:
        folders.setdefault(str(row.get("model", "")), []).append(row)
    written = []
    for model, group in folders.items():
        folder = model_dir(log_folder, model, layout)
        os.makedirs(folder, exist_ok=True)
        written.append(_write_csv(os.path.join(folder, layout.model_episodes_csv),
                                  layout.fields, group))
    paths["models"] = written
    return paths


def write_samples(log_folder, layout=GPU):
    """Rewrite the long table: every sample of every recorded run.

    Built once at the end of a batch rather than per episode: it is the only table
    that grows with the sampling rate instead of with the matrix, and it is a pure
    projection of the per-run series, so deleting it costs nothing but this call.
    Returns ``(path, rows, skipped)``.
    """
    base = root(log_folder, layout)
    os.makedirs(base, exist_ok=True)
    out = []
    skipped = 0
    for run_row in episode_rows(log_folder, layout):
        series = series_path(log_folder, run_row, layout)
        if not series or not os.path.isfile(series):
            continue
        samples, bad = series_rows(series, layout)
        skipped += bad
        identity = {field: run_row.get(field, "") for field in
                    ("run", "model", "task", "level", "prompt_index", "repeat")}
        for sample in samples:
            out.append(OrderedDict(list(identity.items()) + list(sample.items())))
    path = _write_csv(os.path.join(base, layout.samples_csv),
                      layout.samples_fields, out)
    return path, len(out), skipped


# ---------------------------------------------------------------- baselines

def write_baseline(log_folder, reply, gpu=None, seconds=None, layout=GPU):
    """Append one idle baseline to ``baselines.json`` - provenance for net energy.

    ``net_energy_j`` is only as trustworthy as the idle power subtracted from it,
    so the value, the device and the moment are kept next to the runs it applies to
    instead of living only in the console output of one batch. The device key is
    the layout's own (``gpu``/``cpu``), so the two trees' files read alike.
    """
    base = root(log_folder, layout)
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, layout.baselines_json)
    entry = OrderedDict((
        ("utc", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        (layout.device_key, reply.get(layout.device_key, reply.get("device", gpu))),
        ("baseline_w", reply.get("baseline_w")),
        ("seconds", reply.get("seconds", seconds)),
    ))
    recorded = []
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                recorded = json.load(handle).get("baselines") or []
        except (OSError, ValueError) as exc:
            print(f"note: cannot read {path} ({exc}); starting a new file")
    recorded.append(entry)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"baselines": recorded}, handle, indent=2)
    return path


# ---------------------------------------------------------------- the console

def describe(log_folder, layout=GPU):
    """``{"root", "episodes", "models", "series", "baselines"}``, for the console.

    Cheap enough to print at the end of a batch: it answers "how much evidence is
    actually on disk" without opening a single series file.
    """
    rows = episode_rows(log_folder, layout)
    base = root(log_folder, layout)
    series = 0
    for row in rows:
        path = series_path(log_folder, row, layout)
        if path and os.path.isfile(path):
            series += 1
    models = OrderedDict()
    for row in rows:
        model = str(row.get("model", ""))
        models[model] = models.get(model, 0) + 1
    baselines = 0
    path = os.path.join(base, layout.baselines_json)
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                baselines = len(json.load(handle).get("baselines") or [])
        except (OSError, ValueError):
            baselines = 0
    return {"root": base, "episodes": len(rows), "series": series,
            "models": models, "baselines": baselines}


def main(argv=None):
    """Rebuild the tables of an existing batch folder, one tree at a time.

    Nothing here measures anything: it re-projects the per-run JSONs after the
    tables were deleted, a model folder arrived from another machine, or a run was
    removed by hand. ``python -m instruction_catalogue.gpu_logs <log-folder>``
    rebuilds the GPU tree, ``... --cpu`` the CPU one.
    """
    parser = argparse.ArgumentParser(
        prog="python -m instruction_catalogue.gpu_logs",
        description="Rebuild the energy tables of a measured batch folder from its "
                    "per-run records (the <model>/<run>.json files).")
    parser.add_argument("log_folder", nargs="?", default=".",
                        help="the batch folder, i.e. the --log-folder of the run")
    parser.add_argument("--cpu", action="store_true",
                        help="rebuild the CPU tree (cpu_energy_logs, from "
                             "measure_cpu_energy.py) instead of the GPU one")
    parser.add_argument("--no-samples", action="store_true",
                        help="skip the long sample table (the only table that grows "
                             "with the sampling rate)")
    args = parser.parse_args(argv)

    layout = CPU if args.cpu else GPU
    log_folder = os.path.abspath(args.log_folder)
    rows = episode_rows(log_folder, layout)
    if not rows:
        print(f"nothing to rebuild: no {layout.name} run record under "
              f"{root(log_folder, layout)}")
        return 1
    paths = write_tables(log_folder, layout)
    print(f"episodes: {len(rows)} run(s) -> {paths['episodes']}")
    print(f"cells:    {paths['cells']}")
    for path in paths["models"]:
        print(f"model:    {path}")
    if not args.no_samples:
        path, count, skipped = write_samples(log_folder, layout)
        print(f"samples:  {path} ({count} row(s)"
              + (f", {skipped} unreadable line(s)" if skipped else "") + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
