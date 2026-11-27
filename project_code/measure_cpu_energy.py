"""CPU package energy of one command, measured where the command runs.

The GPU has an agent on the host (``host_gpu_agent_nvml.py``) because the container
cannot see the card's counters. The CPU is the opposite: the counter of the package
is a file in ``/sys`` of *this* machine, so the measurement belongs inside the
container, around the very subprocess that plays the episode::

    package energy  <-  /sys/class/powercap/intel-rapl:*:*/energy_uj   (RAPL)
                    or  perf stat -a -e power/energy-pkg/              (PMU)

Both are cumulative counters, so the physics is a difference: ``(last - first)``
microjoules over the window the command ran, and the power of each sampling
interval is that interval's difference divided by its duration. Nothing is
estimated from CPU time x TDP - a number without an instrument is worse than a
missing one.

The ladder
----------
`probe` tries the methods in order and reports the first that works:

============== ==================================  =============================
method         instrument                          sample series / peak power
============== ==================================  =============================
rapl_sysfs     ``/sys/class/powercap`` counters    yes: one row per interval,
                                                   with the interval's power
perf_stat      one ``power/energy-pkg/`` count      no: one number, no peak
fake           a simulated package (``SIMULATED``)  yes
============== ==================================  =============================

``fake`` is **never** chosen automatically: it exists so the pipeline can be
rehearsed where there is no counter (a Windows workstation, a CI runner), and it
marks every row with ``method=fake`` and every message with ``SIMULATED`` so it
cannot slip into a table unnoticed. When nothing works, `probe` raises
`RefusalError` naming the two fixes: pass the counters in, or add the capability
perf needs.

What is measured, and what is not
---------------------------------
``energy-pkg`` is the **whole package**: the cores, the uncore and (on the RAPL
domains this module reports separately) the memory controller. It therefore
includes the farm simulator, the LLM client and the driver itself - not only the
episode's own computation. That is a property of the instrument, not a bug:
``net_energy_j`` (energy above an idle baseline) is the marginal figure the episode
can be blamed for, and ``energy_by_domain_j`` says which domains answered.

``peak_power_w`` is the highest *sampling interval*, not an instantaneous maximum,
and an episode shorter than one interval has no peak at all rather than a spurious
one.

Requirements
------------
Either the counters are visible::

    docker run -v /sys/class/powercap:/sys/class/powercap:ro ...

or perf is allowed to read the PMU (Docker >= 25, kernel >= 5.8)::

    docker run --cap-add=PERFMON ...      # perf_event_paranoid <= 1

Environment:

    A_LEMS_CPU_METHOD     auto (default) | rapl | perf | fake
    A_LEMS_CPU_DOMAINS    package (default), core, dram, uncore, or all
    A_LEMS_CPU_SOCKET     all (default) or one socket index
    A_LEMS_CPU_SAMPLE_MS  RAPL sampling interval, default 500
    A_LEMS_CPU_BASELINE_S idle baseline before a measured batch, default 10

Usage::

    python measure_cpu_energy.py --probe
    python measure_cpu_energy.py -- sleep 10
    python measure_cpu_energy.py --out /tmp/run.csv -- sleep 30
    A_LEMS_CPU_METHOD=fake python measure_cpu_energy.py -- sleep 5

A simulated and a real measurement have the same shape - only the ``method`` every
summary carries differs - so the driver and its tables can be exercised without a
counter and then re-run with one.
"""

import argparse
import contextlib
import csv
import glob
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone

# ---------------------------------------------------------------- settings

#: Method to use: ``auto`` walks the ladder, the others force one.
ENV_METHOD = "A_LEMS_CPU_METHOD"

#: Which RAPL domains to read: ``package`` (default, includes core/uncore/dram),
#: a comma-separated list of names, or ``all``.
ENV_DOMAINS = "A_LEMS_CPU_DOMAINS"

#: Which socket to read: ``all`` (default) or one package index.
ENV_SOCKET = "A_LEMS_CPU_SOCKET"

#: The sampling interval of the RAPL counter, in milliseconds.
ENV_SAMPLE_MS = "A_LEMS_CPU_SAMPLE_MS"

#: Idle baseline before a measured batch, in seconds (0 turns it off).
ENV_BASELINE_S = "A_LEMS_CPU_BASELINE_S"

#: Where the sysfs counters live (``A_LEMS_RAPL_ROOT`` moves it, e.g. to a bind
#: mount of a host's tree, which is how they are passed into a container).
RAPL_ROOT = os.environ.get("A_LEMS_RAPL_ROOT", "/sys/class/powercap")

#: Values of the ``method`` column. The driver's rows carry them unchanged, so a
#: table always says which instrument produced a number.
RAPL = "rapl_sysfs_counter"
PERF = "perf_stat_energy_pkg"
FAKE = "fake"

METHODS = ("auto", "rapl", "perf", "fake")

DEFAULT_DOMAINS = ("package",)
DEFAULT_SAMPLE_MS = 500.0
DEFAULT_BASELINE_S = 10.0

#: The simulated package: idle and busy watts, and the counter it starts from (a
#: real counter has been running since boot, so a plausible offset is not zero).
FAKE_IDLE_W = 9.0
FAKE_BUSY_W = 47.0
FAKE_EPOCH_UJ = 1.0e12

#: ``intel-rapl:0`` is a package, ``intel-rapl:0:1`` one of its domains; the AMD
#: driver uses the same class name, so one pattern covers both vendors.
_RAPL_DIR = re.compile(r"^(?P<driver>[^:]+):(?P<socket>\d+)(?::(?P<domain>\d+))?$")

#: perf's report lines: ``1,234.56 Joules power/energy-pkg/`` and the elapsed time.
_PERF_ENERGY = re.compile(r"([\d,]+(?:\.\d+)?)\s+Joules\s+power/energy-pkg/")
_PERF_ELAPSED = re.compile(r"([\d,]+(?:\.\d+)?)\s+seconds time elapsed")

#: The idle power the last `baseline` call measured, subtracted from every later
#: envelope - exactly the role the agent's own baseline plays for the GPU.
BASELINE_W = None


class RefusalError(RuntimeError):
    """No instrument here can measure the package: the episode must not run.

    A separate exception because this is not a failure of the workload or of the
    batch: it is the measurement being impossible, and the caller's answer is to
    stop and fix the container, not to skip an episode and call it measured.
    """


# ---------------------------------------------------------------- the environment


def _env_number(name, default):
    """A non-negative float from the environment, or `default` when unusable."""
    text = os.environ.get(name)
    if text in (None, ""):
        return default
    try:
        value = float(text)
    except ValueError:
        print(f"note: {name}={text!r} is not a number - using {default:g}")
        return default
    return value if value >= 0 else default


def sample_interval():
    """The RAPL sampling interval in seconds (`A_LEMS_CPU_SAMPLE_MS`, >= 0.1 s)."""
    seconds = _env_number(ENV_SAMPLE_MS, DEFAULT_SAMPLE_MS) / 1000.0
    return max(seconds, 0.1)


def baseline_seconds():
    """The idle baseline length in seconds (`A_LEMS_CPU_BASELINE_S`, 0 = off)."""
    return _env_number(ENV_BASELINE_S, DEFAULT_BASELINE_S)


def _requested_domains():
    """The domain names `A_LEMS_CPU_DOMAINS` asks for, as a tuple."""
    text = (os.environ.get(ENV_DOMAINS) or "").strip().lower()
    if not text:
        return DEFAULT_DOMAINS
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    return names or DEFAULT_DOMAINS


# ---------------------------------------------------------------- the counters

def _read_text(path):
    """The stripped content of a small sysfs file, or ``None`` when unreadable."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _read_uj(path):
    """One counter reading in microjoules, or ``None`` when unreadable."""
    try:
        return int(_read_text(path))
    except (TypeError, ValueError):
        return None


def rapl_entries():
    """Every readable RAPL counter under `RAPL_ROOT`, packages first.

    A counter counts as readable only when ``energy_uj`` can actually be read: the
    permission bit is the interesting half of "is RAPL available here" (root only
    on most distributions), and a file that exists but answers EACCES must be
    reported at the probe, not discovered at the first sample of the first episode.
    """
    entries = []
    for path in sorted(glob.glob(os.path.join(RAPL_ROOT, "*-rapl:*"))):
        match = _RAPL_DIR.match(os.path.basename(path))
        if not match:
            continue
        counter = os.path.join(path, "energy_uj")
        raw = _read_uj(counter)
        if raw is None:
            continue
        name = _read_text(os.path.join(path, "name")) or os.path.basename(path)
        socket = int(match.group("socket"))
        kind = "package" if match.group("domain") is None else "domain"
        entries.append({
            "path": counter,
            # Unique per counter: two sockets both call their children "core".
            "id": name if kind == "package" else f"{name}@{socket}",
            "name": name,
            "kind": kind,
            "socket": socket,
            # A 32-bit counter wraps every ~71 minutes; the file says by how much.
            "max_range": _read_uj(os.path.join(path, "max_energy_range_uj")) or 2 ** 32,
            "raw": raw,
        })
    entries.sort(key=lambda entry: (entry["kind"] != "package", entry["socket"],
                                    entry["id"]))
    return entries


def select_entries(entries, domains=None, socket=None):
    """The entries `A_LEMS_CPU_DOMAINS`/`A_LEMS_CPU_SOCKET` ask for.

    ``package`` is the useful default because it *is* the whole package (cores plus
    uncore plus memory controller); ``core``/``dram`` are for a breakdown and are
    reported next to it, never added to it.
    """
    wanted = tuple(domains) if domains else _requested_domains()
    wanted_socket = (socket or os.environ.get(ENV_SOCKET) or "all").strip().lower()
    everything = "all" in wanted
    selected = []
    for entry in entries:
        if wanted_socket not in ("all", "", "*") and \
                str(entry["socket"]) != wanted_socket:
            continue
        if entry["kind"] == "package":
            if everything or "package" in wanted:
                selected.append(entry)
        elif everything or entry["name"] in wanted:
            selected.append(entry)
    return selected



# ---------------------------------------------------------------- the probe

def _number(text):
    """A float from a perf report cell (thousands separators allowed)."""
    try:
        return float(str(text).replace(",", ""))
    except (TypeError, ValueError):
        return None


def perf_energy(report):
    """The package energy of a perf report in Joules, or ``None`` if it has none."""
    match = _PERF_ENERGY.search(report or "")
    return _number(match.group(1)) if match else None


def perf_elapsed(report):
    """The wall time perf measured, or ``None``."""
    match = _PERF_ELAPSED.search(report or "")
    return _number(match.group(1)) if match else None


def perf_probe():
    """Does ``perf stat -a -e power/energy-pkg/`` work here? ``(ok, detail)``.

    The only way to know is to try: whether the event exists is a property of the
    CPU, whether perf may read it one of ``perf_event_paranoid`` and the container's
    capabilities, and a failed attempt costs a rounding error of a joule. ``true``
    is the workload because the measurement, not the command, is under test.
    """
    if shutil.which("perf") is None:
        return False, "perf is not installed (apt-get install linux-perf)"
    try:
        result = subprocess.run(
            ["perf", "stat", "-a", "-e", "power/energy-pkg/", "--", "true"],
            capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    report = (result.stderr or "") + (result.stdout or "")
    energy = perf_energy(report)
    if result.returncode == 0 and energy is not None:
        return True, f"{energy:.4f} J for `true` (event power/energy-pkg/)"
    for line in report.splitlines():
        if line.strip() and not line.startswith((" ", "\t")):
            return False, line.strip()
    return False, f"perf exited {result.returncode} without a Joules line"


def _refusal_text(notes):
    """The message of a refusal: what is missing, and the two ways to fix it."""
    lines = ["this container cannot measure CPU package energy:"]
    lines += [f"  - {note}" for note in notes]
    lines += [
        "two ways to fix it, both on the host:",
        "  1. pass the RAPL counters in - needs no capability:",
        "       docker run ... -v /sys/class/powercap:/sys/class/powercap:ro",
        "  2. use the PMU instead - needs the capability (Docker >= 25):",
        "       docker run ... --cap-add=PERFMON      (perf_event_paranoid <= 1)",
        "nothing is estimated from CPU time x TDP: a number without an instrument "
        "is worse than a missing one.",
        f"to rehearse the pipeline anyway: {ENV_METHOD}=fake - every row is then "
        f"marked SIMULATED and must not enter a table.",
    ]
    return "\n".join(lines)


def probe(method=None):
    """Which instrument this container can measure the package with.

    Walks the ladder and returns the first method that works, as a dict::

        {"method": "rapl_sysfs_counter", "detail": "3 counter(s) under ...",
         "domains": ["package-0", "package-0@0/core"], "interval_s": 0.5,
         "entries": [...], "simulated": False}

    ``method`` (or `ENV_METHOD`) forces one rung: ``rapl`` and ``perf`` never fall
    through to another instrument, because a batch asked for a specific one and a
    silent substitution would put a different quantity in the same column. ``fake``
    is only ever reached when it is asked for by name - see the module docstring.

    Raises `RefusalError` when no rung works, with the fixes in the message.
    """
    forced = (method or os.environ.get(ENV_METHOD) or "auto").strip().lower()
    if forced in ("", "sysfs", "rapl_sysfs", "rapl_sysfs_counter"):
        forced = "auto" if forced == "" else "rapl"
    if forced in ("perf_stat", "perf_stat_energy_pkg"):
        forced = "perf"
    if forced not in METHODS:
        raise RefusalError(f"{ENV_METHOD}={forced!r} is not one of "
                           f"{', '.join(METHODS)}")

    notes = []
    if forced in ("auto", "rapl"):
        entries = rapl_entries()
        selected = select_entries(entries)
        if selected:
            return {"method": RAPL, "simulated": False,
                    "entries": selected, "interval_s": sample_interval(),
                    "domains": [entry["id"] for entry in selected],
                    "detail": f"{len(selected)} counter(s) under {RAPL_ROOT}"
                              + ("" if len(selected) == len(entries)
                                 else f" ({len(entries)} readable, filtered by "
                                      f"{ENV_DOMAINS}/{ENV_SOCKET})")}
        notes.append(f"no readable RAPL counter under {RAPL_ROOT} "
                     f"(expected *-rapl:*/energy_uj for "
                     f"{', '.join(_requested_domains())})")
    if forced in ("auto", "perf"):
        ok, detail = perf_probe()
        if ok:
            return {"method": PERF, "simulated": False, "entries": [],
                    "interval_s": None, "domains": ["power/energy-pkg/"],
                    "detail": detail}
        notes.append(f"perf cannot count package energy here: {detail}")
    if forced == "fake":
        return {"method": FAKE, "simulated": True, "entries": [],
                "interval_s": sample_interval(),
                "domains": ["package-0 (simulated)"],
                "detail": f"SIMULATED package: {FAKE_IDLE_W:.0f} W idle, "
                          f"{FAKE_BUSY_W:.0f} W while a command runs"}
    raise RefusalError(_refusal_text(notes))



# ---------------------------------------------------------------- the sources

class Source:
    """A cumulative counter: one ``read()`` returns microjoules since the start.

    Both real instruments are "a number that only grows", so the whole difference
    between them lives in the read: sysfs gives an integer per domain with a wrap
    point, and the fake package integrates a known wattage over the clock.
    """

    def read(self):
        """``{counter id: microjoules since this source's first read}``."""
        raise NotImplementedError


class RaplSource(Source):
    """The sysfs counters, accumulated with wrap correction.

    ``energy_uj`` is an unsigned 32-bit microjoule counter on most packages: it
    wraps every ~71 minutes, which a 30 s episode would only notice by luck. The
    wrap point is read from ``max_energy_range_uj`` and a negative difference is
    therefore read as "plus one range", not as a counter reset - a reset would be
    a loss of at most one interval, a mis-read wrap a loss of everything.
    """

    def __init__(self, entries):
        self.entries = list(entries)
        self.totals = OrderedDict((entry["id"], 0) for entry in self.entries)
        self.last = {entry["id"]: entry["raw"] for entry in self.entries}
        self._lock = threading.Lock()

    def read(self):
        with self._lock:
            for entry in self.entries:
                raw = _read_uj(entry["path"])
                if raw is None:
                    continue        # a domain that vanished keeps its last total
                delta = raw - self.last[entry["id"]]
                if delta < 0:
                    delta += entry["max_range"]
                self.totals[entry["id"]] += delta
                self.last[entry["id"]] = raw
            return dict(self.totals)


class FakeSource(Source):
    """A package that idles at `FAKE_IDLE_W` and draws `FAKE_BUSY_W` while it runs.

    Deterministic (no jitter) so a rehearsal can assert on the numbers, and
    clock-driven so the series has the shape of a real one: the energy accumulated
    between two reads is the wattage of that stretch times its duration.
    """

    def __init__(self, idle_w=FAKE_IDLE_W, busy_w=FAKE_BUSY_W, name="package-0"):
        self.idle_w, self.busy_w, self.name = idle_w, busy_w, name
        self.busy = False
        self._energy_uj = 0.0
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def _advance(self):
        """Add the energy of the stretch since the last read, at the current draw."""
        now = time.monotonic()
        watts = self.busy_w if self.busy else self.idle_w
        self._energy_uj += watts * (now - self._last) * 1e6
        self._last = now

    def read(self):
        with self._lock:
            self._advance()
            return {self.name: int(FAKE_EPOCH_UJ + self._energy_uj)}

    def set_busy(self, busy):
        """Switch the simulated load; the stretch so far is billed at the old draw."""
        with self._lock:
            self._advance()
            self.busy = bool(busy)


def _source_for(info):
    """The `Source` of a `probe` result, or ``None`` for a method that has none.

    ``perf`` counts a whole run in one go and cannot be sampled, so it has no
    source: the meter then has no series and no interval power, which the tables
    show as an empty cell rather than a zero.
    """
    if info["method"] == RAPL:
        return RaplSource(info["entries"])
    if info["method"] == FAKE:
        return FakeSource()
    return None


def _kill_tree(process):
    """Kill a workload and everything it started.

    With ``perf`` the measured command is *perf's* child, so killing perf alone
    would leave the episode running unmeasured - and, worse, leave it holding the
    GPU or the log folder while the driver moves on. A process group makes the
    timeout mean the same thing as it does without a meter around it.
    """
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(process.pid),
                      getattr(signal, "SIGKILL", signal.SIGTERM))
        except OSError:
            pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass



# ---------------------------------------------------------------- the envelope

def _utc():
    """ISO-8601 UTC, second resolution - the format the GPU agent's rows use."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _column(name):
    """A counter id as a CSV column: ``core@0`` -> ``core_0``."""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_")


class Envelope:
    """One measurement: a package counter being sampled, and a command inside it.

    The object the driver holds around one episode. `start` takes the first reading
    and starts the sampler, `run` executes the workload, `stop` takes the last
    reading, closes the series and produces the `summary` every table is built
    from. `stop` is idempotent, because a crashing, timed-out or interrupted
    episode must still account for the energy it consumed up to that point.

    The summary is the CPU counterpart of the GPU agent's ``/stop`` reply: the same
    keys (``energy_j``, ``avg_power_w``, ``duration_s``, ``method``,
    ``net_energy_j``, ``baseline_w``) plus the two the package has and a card does
    not (``domains``, ``energy_by_domain_j``).
    """

    def __init__(self, csv_path=None, method=None, baseline_w=None):
        self.info = probe(method)
        self.method = self.info["method"]
        self.domains = list(self.info["domains"])
        self.interval_s = self.info["interval_s"]
        self.simulated = self.info["simulated"]
        self.csv_path = csv_path
        #: Idle power to subtract for ``net_energy_j``; `baseline` fills it in.
        self.baseline_w = baseline_w
        self.summary = None

        self._source = _source_for(self.info)
        self._origin = None          # the first reading, in absolute microjoules
        self._rows = []
        self._peak = None
        self._last_power = None
        self._total_uj = 0
        self._energy_by_domain = OrderedDict()
        self._prev_uj = None
        self._prev_time = None
        self._start_mono = None
        self._start_utc = None
        self._stop_utc = None

        self._handle = None
        self._writer = None
        self._perf = {}
        self._stop_event = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._started = False
        self._ran = False

    # -- what the driver prints

    @property
    def simulated_label(self):
        """``SIMULATED`` or ``""`` - a fake number is never printed unlabelled."""
        return "SIMULATED" if self.simulated else ""

    @property
    def device(self):
        """``package-0`` (or ``package-0@1``) for a release line."""
        return "+".join(self.domains) if self.domains else "-"

    def start_info(self):
        """What was opened, for the ``start`` block of the run's JSON."""
        return OrderedDict((
            ("method", self.method),
            ("domains", self.domains),
            ("interval_s", self.interval_s if self.interval_s else ""),
            ("simulated", self.simulated),
            ("csv", self.csv_path or ""),
            ("start_utc", self._start_utc or ""),
            ("detail", self.info.get("detail", "")),
        ))


    # -- the sampling

    def _relative(self, values):
        """Counter values as microjoules since the envelope's first reading."""
        if self._origin is None:
            self._origin = dict(values)
        return OrderedDict((name, value - self._origin.get(name, value))
                           for name, value in values.items())

    def _headline(self, values):
        """The package total: the packages if any, else everything selected.

        A package domain already contains its ``core``/``dram`` children, so adding
        them would count the same joules twice; a run that selected only ``core``
        has nothing but cores to report.
        """
        packages = [entry["id"] for entry in self.info["entries"]
                    if entry["kind"] == "package"]
        names = [name for name in (packages or list(values)) if name in values]
        return sum(values[name] for name in names)

    def _series_fields(self):
        """The CSV columns: the headline counter, then one per domain."""
        return (["unix_time_s", "utc", "energy_uj", "power_w"]
                + ["energy_uj_" + _column(entry["id"])
                   for entry in self.info["entries"]])

    def _open_series(self):
        """Create the series and its header before the first interval is taken."""
        folder = os.path.dirname(os.path.abspath(self.csv_path))
        os.makedirs(folder, exist_ok=True)
        self._handle = open(self.csv_path, "w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle,
                                      fieldnames=self._series_fields(),
                                      extrasaction="ignore")
        self._writer.writeheader()
        self._handle.flush()

    def start(self):
        """Take the first reading and start sampling; returns ``self``."""
        if self._started:
            return self
        self._started = True
        self._start_utc = _utc()
        if self._source is not None:
            self._prev_uj = self._headline(self._relative(self._source.read()))
            self._prev_time = self._start_mono = time.monotonic()
            if self.csv_path:
                self._open_series()
            self._thread = threading.Thread(target=self._loop, daemon=True,
                                            name=f"cpu-energy-{self.method}")
            self._thread.start()
        else:
            self._prev_time = self._start_mono = time.monotonic()
        return self

    def _loop(self):
        """One sample per interval, for as long as the envelope is open."""
        while not self._stop_event.wait(self.interval_s):
            self._sample()

    def _sample(self):
        """Read the counter, append one row, and keep the interval's peak power."""
        now = time.monotonic()
        try:
            values = self._relative(self._source.read())
        except Exception as exc:      # a vanished counter must not kill the batch
            print(f"cpu: cannot read the counter ({exc})")
            return
        total_uj = self._headline(values)
        with self._lock:
            elapsed = now - self._prev_time if self._prev_time is not None else 0.0
            delta_uj = max(total_uj - (self._prev_uj or 0), 0)
            power = round((delta_uj * 1e-6) / elapsed, 3) if elapsed > 0 else ""
            # The last interval of a run can be a sliver: its rate would be noise no
            # meter measured, so the last honest rate is carried forward and the
            # peak ignores it. Its *energy* still counts - that is what the counter
            # measured.
            measured = elapsed >= 0.25 * self.interval_s
            if not measured and self._last_power is not None:
                power = self._last_power
            if power != "":
                self._last_power = power
                if measured:
                    self._peak = (power if self._peak is None
                                  else max(self._peak, power))
            self._prev_uj, self._prev_time = total_uj, now
            self._total_uj = total_uj
            self._energy_by_domain = OrderedDict(
                (name, round(uj * 1e-6, 4)) for name, uj in values.items())
            row = OrderedDict((("unix_time_s", round(time.time(), 3)),
                               ("utc", _utc()),
                               ("energy_uj", total_uj),
                               ("power_w", power)))
            for name, uj in values.items():
                row["energy_uj_" + _column(name)] = uj
            self._rows.append(row)
            if self._writer is not None:
                self._writer.writerow(row)
                self._handle.flush()

    @property
    def rows(self):
        """The samples taken so far (for a caller that wants them in memory)."""
        with self._lock:
            return [dict(row) for row in self._rows]


    # -- the workload

    def run(self, command, cwd=None, timeout=None):
        """Run one workload inside the envelope and return its exit code.

        One envelope measures one workload: a second call would silently attribute
        two commands to one name. A timeout kills the workload *and its children*
        and comes back as ``-1``, the code the driver's own ``subprocess.run``
        produces; an OSError (no such command) is ``-1`` too - neither is a code a
        model produced, and neither may be mistaken for one.
        """
        if self._ran:
            raise RuntimeError("this envelope has already run a command: one "
                               "envelope measures one workload")
        command = [str(part) for part in command]
        if not command:
            raise ValueError("No workload command provided.")
        self._ran = True
        fake = self._source if isinstance(self._source, FakeSource) else None
        if fake is not None:
            fake.set_busy(True)
        try:
            if self.method == PERF:
                return self._run_perf(command, cwd, timeout)
            return self._run_inline(command, cwd, timeout)
        finally:
            if fake is not None:
                fake.set_busy(False)

    def _run_inline(self, command, cwd, timeout):
        """The plain path: the workload is our child, the sampler is a thread."""
        try:
            return subprocess.run(command, cwd=cwd,
                                  timeout=timeout or None).returncode
        except subprocess.TimeoutExpired:
            print(f"cpu: the workload exceeded {timeout:g}s and was killed")
            return -1
        except OSError as exc:
            print(f"cpu: cannot start the workload ({exc})")
            return -1

    def _run_perf(self, command, cwd, timeout):
        """The perf path: perf is the parent, so it owns the workload's process group.

        ``perf stat`` measures a whole command and answers with one number, which is
        why this method has no series. It also means the exit code, the wall time
        and the timeout all belong to perf: the report is the measurement, and a
        timeout has to kill the group or the episode would outlive its own
        envelope.
        """
        handle, report = tempfile.mkstemp(prefix="perf_energy_", suffix=".txt")
        os.close(handle)
        perf = ["perf", "stat", "-a", "-e", "power/energy-pkg/",
                "-o", report, "--"] + command
        started = time.monotonic()
        text = ""
        try:
            options = {"cwd": cwd}
            if os.name == "posix":
                options["start_new_session"] = True
            process = subprocess.Popen(perf, **options)
            try:
                code = process.wait(timeout=timeout or None)
            except subprocess.TimeoutExpired:
                print(f"cpu: the workload exceeded {timeout:g}s and was killed "
                      f"with perf, which is its parent")
                _kill_tree(process)
                code = -1
            self._perf["duration_s"] = time.monotonic() - started
            text = _read_text(report) or ""
        except OSError as exc:
            print(f"cpu: cannot start perf ({exc})")
            return -1
        finally:
            try:
                os.unlink(report)
            except OSError:
                pass
        energy = perf_energy(text)
        if energy is None:
            print("cpu: perf produced no power/energy-pkg/ figure - this episode "
                  "has no energy; the report was:")
            print(text or "  (empty report)")
            self._perf["energy_j"] = None
        else:
            self._perf["energy_j"] = energy
            elapsed = perf_elapsed(text)
            if elapsed:
                self._perf["duration_s"] = elapsed
        return code


    # -- closing

    def stop(self):
        """Close the envelope: last reading, summary, and the CSV handle."""
        if self.summary is not None:
            return self.summary
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 5.0)
            self._thread = None
        if self._source is not None and self._prev_uj is not None:
            self._sample()
        end = time.monotonic()
        self._stop_utc = _utc()

        if self._source is not None:
            duration = max(end - self._start_mono, 0.0) if self._start_mono else 0.0
            energy_j = self._total_uj * 1e-6
            peak = self._peak
            samples = len(self._rows)
        else:
            duration = self._perf.get("duration_s") or (
                max(end - self._start_mono, 0.0) if self._start_mono else 0.0)
            energy_j = self._perf.get("energy_j")
            peak = None
            samples = ""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._writer = None

        baseline = self.baseline_w if self.baseline_w is not None else BASELINE_W
        number = energy_j if isinstance(energy_j, (int, float)) else None
        net = (round(number - baseline * duration, 4)
               if number is not None and baseline else "")
        self.summary = OrderedDict((
            ("method", self.method),
            ("energy_j", round(number, 4) if number is not None else ""),
            ("net_energy_j", net),
            ("avg_power_w", round(number / duration, 2)
             if number is not None and duration > 0 else ""),
            ("peak_power_w", peak if peak is not None else ""),
            ("duration_s", round(duration, 3)),
            ("baseline_w", baseline if baseline else ""),
            ("samples", samples),
            ("domains", "+".join(self.domains)),
            ("energy_by_domain_j", dict(self._energy_by_domain)),
            ("interval_s", self.interval_s if self.interval_s else ""),
            ("simulated", self.simulated),
            ("start_utc", self._start_utc or ""),
            ("stop_utc", self._stop_utc),
            ("csv", self.csv_path or ""),
        ))
        return self.summary

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
        return False



# ---------------------------------------------------------------- the API

@contextlib.contextmanager
def meter(csv_path=None, method=None):
    """An open envelope: sample the package while a command runs inside it.

    ``csv_path`` is where the series goes - the driver points it at the run's own
    name in the CPU tree, and the file is written while the episode runs so a
    killed batch keeps the samples it took. ``None`` keeps the samples in memory,
    which is what the standalone command line and the idle baseline need.

    One context manager, one envelope, around exactly the subprocess the GPU
    envelope also spans - which is why the two measurements of an episode can share
    its ``run`` name and be added up.

    Raises `RefusalError` (from the probe) before anything is measured.
    """
    envelope = Envelope(csv_path=csv_path, method=method)
    envelope.start()
    try:
        yield envelope
    finally:
        envelope.stop()


def baseline(seconds=None, method=None):
    """Idle package power over `seconds`, used as ``baseline_w`` for later runs.

    Returns a dict shaped like the GPU agent's ``/baseline`` reply
    (``baseline_w``, ``seconds``, ``method``) with ``device="cpu"``, or ``None``
    when it is switched off (``A_LEMS_CPU_BASELINE_S=0``).

    The value is also remembered module-wide, so every following `meter` reports
    ``net_energy_j`` without the driver threading it through - the role the host
    agent's own baseline plays for the GPU. A baseline is not itself net of a
    baseline, so its own measurement starts from zero.
    """
    global BASELINE_W
    seconds = baseline_seconds() if seconds is None else float(seconds)
    if seconds <= 0:
        print("baseline: off - energy stays gross draw")
        return None
    BASELINE_W = None
    with meter(None, method=method) as envelope:
        if envelope.method == PERF:
            # perf measures a command, so the idle window has to be one.
            envelope.run(["sleep", str(int(max(1, round(seconds))))])
        else:
            time.sleep(seconds)
    summary = envelope.summary or {}
    BASELINE_W = summary.get("avg_power_w") or None
    return OrderedDict((("device", "cpu"),
                        ("baseline_w", BASELINE_W),
                        ("seconds", seconds),
                        ("method", summary.get("method", "")),
                        ("domains", summary.get("domains", "")),
                        ("simulated", summary.get("simulated", False))))


def measure_command(command, method=None):
    """One command, its package energy, one dict - the module's old entry point.

    ``meter`` + ``run`` + ``summary`` in one call, kept because it is the shortest
    way to answer "what did this cost" and the shape ad-hoc scripts already use. No
    series is written: there is no batch folder to name it after.
    """
    with meter(None, method=method) as envelope:
        code = envelope.run(command)
    summary = envelope.summary or {}
    return {"cpu_package_energy_j": summary.get("energy_j", ""),
            "duration_seconds": summary.get("duration_s", ""),
            "average_package_power_w": summary.get("avg_power_w", ""),
            "method": summary.get("method", ""),
            "workload_exit_code": code}



# ---------------------------------------------------------------- command line

def _fixed(value, digits):
    """``"{:.Nf}"`` of a number, or ``-`` for the empty cells of a failed run."""
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"


def main(argv=None):
    """``python measure_cpu_energy.py [--probe] [--out CSV] [-- CMD ...]``."""
    parser = argparse.ArgumentParser(
        prog="measure_cpu_energy.py",
        description="Measure the CPU package energy of one command with this "
                    "machine's RAPL counters (or perf, or a simulated counter).")
    parser.add_argument("--probe", action="store_true",
                        help="print which method works here, and stop")
    parser.add_argument("--out", default=None,
                        help="write the per-interval series to this CSV")
    parser.add_argument("--seconds", type=float, default=None,
                        help="take an idle baseline of this many seconds first, "
                             "so the measurement also reports net energy")
    parser.add_argument("--method", default=None, choices=("rapl", "perf", "fake"),
                        help="force one method instead of walking the ladder")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="the workload, after -- (default: sleep 4)")
    args = parser.parse_args(argv)

    if args.probe:
        try:
            info = probe(args.method)
        except RefusalError as exc:
            print(f"error: {exc}")
            return 3
        print(f"method:   {info['method']}"
              + ("  (SIMULATED)" if info["simulated"] else ""))
        print(f"domains:  {', '.join(info['domains']) or '-'}")
        print(f"detail:   {info['detail']}")
        if info["interval_s"]:
            print(f"interval: {info['interval_s']:g} s")
        return 0

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        command = ["sleep", "4"]

    try:
        if args.seconds is not None:
            reply = baseline(args.seconds, method=args.method)
            if reply:
                print(f"baseline: {_fixed(reply['baseline_w'], 2)} W idle over "
                      f"{reply['seconds']:g} s ({reply['method']})")
        with meter(args.out, method=args.method) as envelope:
            code = envelope.run(command)
        summary = envelope.summary or {}
    except RefusalError as exc:
        print(f"error: {exc}")
        return 3

    # The block this module has always printed comes first, so a script that parses
    # it keeps working; the provenance lines after it are what a table needs.
    print("\n===== CPU ENERGY RESULTS =====")
    if summary.get("simulated"):
        print("SIMULATED - the numbers below are not a measurement")
    print(f"CPU package energy: {_fixed(summary.get('energy_j'), 3)} J")
    print(f"Duration: {_fixed(summary.get('duration_s'), 3)} seconds")
    print(f"Average package power: {_fixed(summary.get('avg_power_w'), 2)} W")
    print(f"Workload exit code: {code}")
    print(f"Method: {summary.get('method')} ({summary.get('domains')})")
    if summary.get("samples"):
        print(f"Samples: {summary['samples']} at {summary['interval_s']:g} s, "
              f"peak interval power {_fixed(summary.get('peak_power_w'), 2)} W")
    if summary.get("net_energy_j") not in ("", None):
        print(f"Net energy: {_fixed(summary['net_energy_j'], 3)} J above a "
              f"{_fixed(summary.get('baseline_w'), 2)} W idle baseline")
    if args.out and summary.get("samples"):
        print(f"Series: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

