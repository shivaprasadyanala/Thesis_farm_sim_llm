"""The CPU energy tree: `gpu_logs` with the other `Layout`.

``measure_cpu_energy.py`` measures the energy of the *package* of the machine this
container runs on; this module is where those per-episode records go, next to -
and with exactly the same conventions as - the GPU tree::

    <log-folder>/cpu_energy_logs/
        all_cpu_logs_per_episode_per_model.csv   one row per episode, every model
        all_cpu_samples.csv                      one row per RAPL sample
        energy_by_cell.csv                       mean/sd per model x task x level
        baselines.json                           idle package power, and when taken
        <model>/
            episodes.csv                         that model's rows only
            <run>.json                           meter summary + cell + the row
            <run>.csv                            the RAPL series, as sampled

Nothing is implemented here. `gpu_logs` owns the `Layout`, the tables and the
projections, and every function below is that module's function with `LAYOUT`
(``gpu_logs.CPU``) filled in. Two modules instead of a ``layout=`` keyword at every
call site, because a driver that measures both collectors then reads
``gpu_logs.record(...)`` next to ``cpu_logs.record(...)`` and cannot mix the two
trees up - while the row fields of both stay identical, so the same episode can be
joined across them on ``run``.

What differs from the GPU tree, and why:

* **The root and the file names** (``cpu_energy_logs``, ``all_cpu_*``), so both
  trees can live in one batch folder without a collision.
* **The counter column of the series**: ``energy_uj`` (RAPL's microjoules) instead
  of ``energy_mj`` (NVML's millijoules), and the scale that turns it into joules.
* **``domains``**, the RAPL domains that answered (``package-0``, ``core``,
  ``dram``, ...). A CPU figure without them would not say what was included.
* **The ``method`` values** the rows carry: ``rapl_sysfs_counter``,
  ``perf_stat_energy_pkg`` or ``fake`` - the row says which instrument answered, so
  a simulated row can never be mistaken for a measured one.
"""

import sys

from . import gpu_logs

#: The CPU layout every function below is bound to.
LAYOUT = gpu_logs.CPU

#: Pure helpers of the layout, re-exported so one import is enough.
label = gpu_logs.label
series_name = gpu_logs.series_name
cell_rows = gpu_logs.cell_rows


def root(log_folder):
    """``<log-folder>/cpu_energy_logs``, or the `A_LEMS_CPU_LOGS` override."""
    return gpu_logs.root(log_folder, LAYOUT)


def model_dir(log_folder, model):
    """The model's own folder in the CPU tree."""
    return gpu_logs.model_dir(log_folder, model, LAYOUT)


def run_paths(log_folder, model, run):
    """``(json, csv)`` of one run in the CPU tree."""
    return gpu_logs.run_paths(log_folder, model, run, LAYOUT)


def series_path(log_folder, row):
    """The RAPL series of a recorded run, from the row's own ``series`` column."""
    return gpu_logs.series_path(log_folder, row, LAYOUT)


def series_rows(path):
    """One series as per-sample rows with cumulative ``energy_j``, plus bad lines."""
    return gpu_logs.series_rows(path, LAYOUT)


def series_stats(path):
    """``(samples, peak_power_w, energy_j)`` of a series, zeros when unreadable."""
    return gpu_logs.series_stats(path, LAYOUT)


def record(log_folder, model, run, envelope, row, source=None):
    """Write one measured run into the CPU tree; returns the row as recorded."""
    return gpu_logs.record(log_folder, model, run, envelope, row, source=source,
                           layout=LAYOUT)


def episode_rows(log_folder):
    """Every recorded CPU row, in matrix order (read from the per-run JSONs)."""
    return gpu_logs.episode_rows(log_folder, LAYOUT)


def measured(log_folder):
    """``{run: row}`` of the runs that already have a CPU energy - what resume skips."""
    return gpu_logs.measured(log_folder, LAYOUT)


def write_tables(log_folder):
    """Rewrite the wide table, the per-model copies and the cell table."""
    return gpu_logs.write_tables(log_folder, LAYOUT)


def write_samples(log_folder):
    """Rewrite ``all_cpu_samples.csv``; returns ``(path, rows, skipped)``."""
    return gpu_logs.write_samples(log_folder, LAYOUT)


def write_baseline(log_folder, reply, seconds=None):
    """Append one idle package baseline to ``baselines.json``."""
    return gpu_logs.write_baseline(log_folder, reply, seconds=seconds, layout=LAYOUT)


def describe(log_folder):
    """What is on disk in the CPU tree, for the console."""
    return gpu_logs.describe(log_folder, LAYOUT)


def main(argv=None):
    """``python -m instruction_catalogue.cpu_logs <log-folder>`` - rebuild the tree."""
    return gpu_logs.main(["--cpu"] + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
