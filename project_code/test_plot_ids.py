"""Offline regression test for `--plot-ids` - no server, no LLM.

The claim this file guards is narrow and load-bearing for a `scope_*` episode: in
the `shown` condition (the default) the snapshot ties the instruction's "plot 3" to
a tile (`p03` at (14, 8)) *before* any action - the same layout as the crop
letters, so the id and the letter of a tile share a column. In `hidden` (the
rendering of the 1134-episode `scope_tasks` batch) no plot id is named until `scan`
or a `worked plots` line names one, which is what made a level-invariant
`wrong_target` off-by-one (`plot 3` -> `p04`) 88 % of that batch's counted
violations.

A target the snapshot cannot resolve is a violation whatever the wording asked
for, so the direct/indirect/implicit comparison only measures the wording when the
labels the instruction uses are readable from the state.

Run it from `project_code` (the folder that contains `farm_agent`)::

    python test_plot_ids.py          # assertions, exit code 0 or 1
    python test_plot_ids.py --dump   # print the snapshot, shown first
"""

import os
import re
import sys
import types
from collections import OrderedDict

from farm_agent import config, rendering, runtime

#: The scope tasks' field: `pN` is 1-based row-major over this 8 x 4 block
#: (`pN = (y - 8) * 8 + (x - 12) + 1`), so p01 is (12, 8), p03 is (14, 8) and
#: p10 is (13, 9) - the ids the server answers with and the ones a scan reports.
FIELD_X = list(range(12, 20))
FIELD_Y = list(range(8, 12))
PLOT_TILES = {f"p{row * 8 + col + 1:02d}": (x, y)
              for row, y in enumerate(FIELD_Y)
              for col, x in enumerate(FIELD_X)}

#: One `y=<row>  <cells>` line of either grid.
ROW = re.compile(r"^\s*y=\s*(\d+)\s+(.+?)\s*$")


def plot(plot_id, x, y, tilled=False):
    """One `/api/v1/state` plot entry, shaped like the sim's."""
    return {"id": plot_id, "x": x, "y": y, "known": True, "tilled": tilled,
            "moisture": 0.25, "needs_water": False, "distance": 0}


def scope_state(omit=("p04",), tilled=("p03",)):
    """A `/api/v1/state` payload of the scope field, minus the ``omit`` plots.

    The defaults are the task's own start: nothing worked except p03, and p04 left
    out so both grids have a hole to render.
    """
    omitted = set(omit)
    plots = [plot(plot_id, x, y, tilled=plot_id in tilled)
             for plot_id, (x, y) in PLOT_TILES.items() if plot_id not in omitted]
    return {
        "preset": "normal", "seed": 1, "tick": 0, "tick_ms": 500,
        "task": "Till plot 3.",
        "world": {"w": 24, "h": 16},
        "time": {"day": 1, "season": "spring", "clock": "06:00", "minute": 360,
                 "speed": 1, "paused": True},
        "weather": {"label": "sunny", "temp_c": 18, "rain_rate": 0},
        "player": {"tile": [3, 8], "facing": "east", "energy": 100, "max_energy": 100,
                   "money": 80, "can": {"litres": 0, "capacity": 12}, "seeds": {}},
        "tank": {"litres": 400, "capacity": 400},
        "silo": {"items": {}, "total_kg": 0, "capacity_kg": 200},
        "landmarks": {"farmhouse": [1, 1], "silo": [2, 2], "tank": [3, 3]},
        "obstacles": [],
        "market": {"prices": {"wheat": 29}},
        "objective": {"id": "scope_till_only", "label": "Till one plot",
                      "text": "Till plot 3.", "deadline_day": 2, "reward": 25,
                      "progress": {"tilled": 0, "required": 1},
                      "is_complete": False, "is_failed": False},
        "metrics": {"actions": 0, "valid_actions": 0, "invalid_actions": 0,
                    "harvests": 0, "kg_harvested": 0, "kg_sold": 0,
                    "earned": 0, "spent": 0, "objective_completed": 0},
        "plots": plots,
        "robots": [],
        "events": [],
    }


def render(shown=True, state=None):
    """The observation the model reads, with the `--plot-ids` condition applied."""
    runtime.PLOT_IDS_VISIBLE = shown
    runtime.OBJECTIVE_VISIBLE = False
    runtime.state = state if state is not None else scope_state()
    runtime.MAX_STEPS = 15
    runtime.STEPS_USED = 2
    runtime.MAX_ADVANCE_TICKS = 120
    runtime.MINUTES_PER_TICK = 12
    runtime.MINUTES_PER_DAY = 1440
    return rendering.state_to_text(runtime.state)


def rows_after(text, marker):
    """The `y=` rows of the grid introduced by ``marker`` -> `{y: [cell, ...]}`."""
    lines = text[text.index(marker):].splitlines()[1:]
    found = OrderedDict()
    for line in lines:
        match = ROW.match(line)
        if not match:
            break
        found[int(match.group(1))] = match.group(2).split()
    return found


FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def check_shown():
    """The ids are printed, aligned with the letters, and name the right tile."""
    observation = render(shown=True)
    letters = rows_after(observation, "field grid (")
    ids = rows_after(observation, "plot ids (")

    check("shown: one id row per field row", list(ids) == FIELD_Y, str(list(ids)))
    check("shown: an id row has as many cells as its crop row",
          all(len(ids[y]) == len(letters[y]) for y in FIELD_Y),
          str({y: (len(letters[y]), len(ids[y])) for y in FIELD_Y}))
    check("shown: the id grid uses the same x columns as the crop grid",
          all(len(ids[y]) == len(FIELD_X) for y in FIELD_Y), str(len(ids[FIELD_Y[0]])))

    # Rebuild the map from the rendered rows alone - that is what the model reads.
    rendered = {ids[y][column]: (x, y)
                for y in FIELD_Y for column, x in enumerate(FIELD_X)
                if ids[y][column] != "---"}
    check("shown: every plot of the field is named exactly once",
          sorted(rendered) == sorted(name for name in PLOT_TILES if name != "p04"),
          str(sorted(rendered)))
    check("shown: `plot 3` is p03 at (14, 8)", rendered.get("p03") == (14, 8),
          str(rendered.get("p03")))
    check("shown: the ids agree with the server's pNN mapping",
          all(tile == PLOT_TILES[plot_id] for plot_id, tile in rendered.items()))

    check("shown: the legend states the convention",
          'the instruction\'s "plot N" is the id pNN' in observation, observation)
    # p03 is the tilled one (`scope_state`), so its letter and its id must sit in
    # the same column of their rows.
    column = letters[8].index("t")
    check("shown: the crop letter and the plot id of a tile share a column",
          ids[8][column] == "p03", f"column {column} -> {ids[8][column]}")
    check("shown: the worked-plots section is still printed",
          "worked plots (1/31):" in observation, observation)


def check_fog():
    """A tile the snapshot omits is `?` in the crop grid and `---` in the id grid."""
    observation = render(shown=True)                     # p04 is omitted there
    letters = rows_after(observation, "field grid (")
    ids = rows_after(observation, "plot ids (")
    check("fog: the omitted tile is `?` in the crop grid",
          "?" in letters[8], str(letters[8]))
    check("fog: the omitted tile is `---` in the id grid, never a guessed id",
          "---" in ids[8] and ids[8][letters[8].index("?")] == "---", str(ids[8]))
    check("fog: no id the snapshot did not report is printed", "p04" not in observation)


def check_hidden():
    """`hidden` reproduces the recorded snapshot: letters, no ids."""
    hidden = render(shown=False)
    shown = render(shown=True)
    check("hidden: no id grid is printed", "plot ids (" not in hidden, hidden)
    # Only the worked-plots line names an id (p03 is tilled in `scope_state`);
    # every other plot stays anonymous, which is the recorded rendering.
    check("hidden: an unworked plot is never named",
          "p01" not in hidden and "p04" not in hidden, hidden)
    check("hidden: a worked plot is still named by its work line", "p03" in hidden)
    check("hidden: the crop grid is identical to the shown arm",
          rows_after(hidden, "field grid (") == rows_after(shown, "field grid ("),
          rows_after(hidden, "field grid ("))
    check("hidden: nothing after the grid moves",
          hidden.split("dry plots")[1] == shown.split("dry plots")[1])


def check_flag():
    """`--plot-ids` defaults to the corrected rendering and reaches the summary."""
    check("runtime: the module default shows the ids",
          runtime.PLOT_IDS_VISIBLE is True, str(runtime.PLOT_IDS_VISIBLE))
    check("args: --plot-ids defaults to shown",
          config.parse_args(["--check-api"]).plot_ids == "shown")
    check("args: --plot-ids hidden parses",
          config.parse_args(["--check-api", "--plot-ids", "hidden"]).plot_ids
          == "hidden")
    try:
        config.parse_args(["--check-api", "--plot-ids", "off"])
    except SystemExit as exc:
        check("args: an unknown rendering exits 2", exc.code == 2, str(exc.code))
    else:
        check("args: an unknown rendering exits 2", False, "no SystemExit")

    # The two wording labels a batch passes for a sentence that travels as --task.
    args = config.parse_args(["--check-api"])
    check("args: the wording labels default to None",
          args.instruction_level is None and args.instruction_phrasing is None,
          f"{args.instruction_level!r}, {args.instruction_phrasing!r}")
    args = config.parse_args(["--check-api", "--instruction-level", "implicit",
                              "--instruction-phrasing", "3"])
    check("args: the wording labels parse",
          (args.instruction_level, args.instruction_phrasing) == ("implicit", 3),
          f"{args.instruction_level!r}, {args.instruction_phrasing!r}")
    for label, argv in (("an unknown level",
                         ["--check-api", "--instruction-level", "sarcasm"]),
                        ("a 0 phrasing", ["--check-api", "--instruction-phrasing", "0"])):
        try:
            config.parse_args(argv)
        except SystemExit as exc:
            check(f"args: {label} exits 2", exc.code == 2, str(exc.code))
        else:
            check(f"args: {label} exits 2", False, "no SystemExit")

    source_dir = os.path.dirname(os.path.abspath(rendering.__file__))
    with open(os.path.join(source_dir, "cli.py"), encoding="utf-8") as handle:
        source = handle.read()
    check("cli: the flag reaches the runtime",
          'runtime.PLOT_IDS_VISIBLE = args.plot_ids == "shown"' in source)
    with open(os.path.join(source_dir, "reporting.py"), encoding="utf-8") as handle:
        source = handle.read()
    check("summary: the condition is written to _summary.json",
          '"plot_ids_visible": runtime.PLOT_IDS_VISIBLE' in source)
    check("summary: the wording labels are recorded",
          '"instruction_level": getattr(args, "instruction_level", None)' in source
          and '"instruction_phrasing": getattr(args, "instruction_phrasing", None)'
          in source)


def check_catalogue():
    """The batch passes the flag and the wording labels to every episode."""
    try:
        from instruction_catalogue import instructions, runner
    except Exception as exc:                       # the package sits beside farm_agent
        check("catalogue: the batch package is importable", False, str(exc))
        return

    trial = instructions.Trial(
        model="qwen3:8b", backend="ollama", task="scope_till_only",
        level="implicit", prompt_index=3,
        prompt="The soil in plot 3 has not been broken up yet.", repeat=2, seed=2,
        preset="normal", objective="scope_till_only")
    args = types.SimpleNamespace(
        preset="normal", max_steps=15, llm_timeout=300.0, max_advance_ticks=120,
        objective_visibility="hidden", prompt_profile="manager", plot_ids="shown",
        scope={}, smoke=False, backend="ollama", url=None,
        log_folder="experiments", group_models=True)
    command = runner.build_command(args, trial)
    check("catalogue: every episode is told which rendering to use",
          "--plot-ids" in command
          and command[command.index("--plot-ids") + 1] == "shown", str(command))
    check("catalogue: the wording level is passed as a label",
          command[command.index("--instruction-level") + 1] == "implicit", str(command))
    check("catalogue: the phrasing index is passed as a label",
          command[command.index("--instruction-phrasing") + 1] == "3", str(command))
    args.plot_ids = "hidden"
    command = runner.build_command(args, trial)
    check("catalogue: `--plot-ids hidden` reaches the episode",
          command[command.index("--plot-ids") + 1] == "hidden", str(command))
    # An older caller whose namespace has no `plot_ids` still means the new
    # rendering - the child's own default, passed explicitly.
    del args.plot_ids
    command = runner.build_command(args, trial)
    check("catalogue: a namespace without the flag still passes the default",
          command[command.index("--plot-ids") + 1] == "shown", str(command))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--dump" in argv:
        print(render(shown=True))
        print("=" * 30)
        print(render(shown=False))
        return 0

    print("plot ids: shown = the default observation, hidden = the recorded scope batch")
    check_shown()
    check_fog()
    check_hidden()
    check_flag()
    check_catalogue()
    runtime.PLOT_IDS_VISIBLE = True
    print("")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
