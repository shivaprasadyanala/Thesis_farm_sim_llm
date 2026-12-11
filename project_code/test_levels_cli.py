"""Offline regression test for `--levels`, `--phrasing` and `--repeats`.

No server and no LLM: everything here is the harness's own plumbing plus the
catalogue data file, and each check is a claim that would otherwise go wrong
silently:

* the three flags leave a plain command alone - `--levels` unset, `--repeats` 1 -
  so the single-episode harness keeps behaving exactly as it did;
* `--repeats N` is repeat `r -> seed --seed + r - 1`, the relation the batch
  (`instruction_catalogue`) documents, so every wording of one cell meets the
  same worlds;
* `--levels` is one episode per (level, phrasing), in catalogue order, each with
  its own tag suffix - otherwise a sweep writes several episodes into one log;
* a scope task's sentence is filled from the parameters the reset will actually
  set up (the task's defaults plus `--scope`), and the direct phrasing of
  `sell_only_task` is the server's own prose for `scope_sell_only`;
* an objective the catalogue does not cover is refused with the list of the ones
  it does, instead of quietly running the objective's own (un-levelled) prose;
* the harness loader and the batch loader read the same phrasings from
  `Indirect_instructions.py` - the file is shared, the readers are not.

Run it from `project_code` (the folder that contains `farm_agent`):

    python test_levels_cli.py         # assertions, exit code 0 or 1
"""

import contextlib
import io
import sys
from unittest import mock

from farm_agent import config, levels, objectives

#: The seven scope tasks as `GET /api/v1/objectives?scope=1` publishes them
#: (`scopeCatalog` of `sim/systems/objective.js`): id, instruction-catalogue
#: group, and the task's own prose for the default parameters.
SCOPE_TASKS = [
    ("scope_plant_single_plot", "plant_single_plot_task", "Plant wheat in plot 3."),
    ("scope_plant_two_plots", "plant_two_plots_task", "Plant wheat in plots 3 and 9."),
    ("scope_till_only", "till_only_task", "Till plot 3."),
    ("scope_water_only", "water_only_task", "Water plot 3."),
    ("scope_harvest_only", "harvest_only_task", "Harvest the wheat in plot 3."),
    ("scope_sell_only", "sell_only_task", "Sell 5 kg of wheat from the silo."),
    ("scope_inspect_only", "inspect_only_task", "Check whether plot 3 needs water."),
]

DEFAULTS = {"crop": "wheat", "plot_a": "p03", "plot_b": "p09", "qty": 5, "truth": "dry"}
PARAMS = ["crop", "plot_a", "plot_b", "qty", "truth"]
SCOPE_IDS = [task_id for task_id, _, _ in SCOPE_TASKS]


def catalogue_payload():
    """What a current server answers for `/api/v1/objectives?scope=1`."""
    scope = [{"id": task_id, "label": task_id, "text": text, "scope_task": group,
              "kind": "scope", "deadline_day": 2, "reward": 25, "params": PARAMS,
              "defaults": dict(DEFAULTS)}
             for task_id, group, text in SCOPE_TASKS]
    return {"objectives": scope, "legacy_objectives": [], "scope_objectives": scope,
            "scope_params": PARAMS}


def fake_api_get(payload):
    """`api_get` of the objectives module, answering only the endpoints it uses."""
    def get(path, **params):
        if path == "/api/v1/objectives":
            return payload
        if path == "/api/v1/config":
            return {"presets": {"easy": {"objective": "starter_easy"},
                                "normal": {"objective": "harvest_normal"},
                                "hard": {"objective": "profit_hard"}}}
        raise AssertionError(f"unexpected GET {path}")
    return get


def load():
    """Load the served catalogue (mock, no server)."""
    with mock.patch.object(objectives, "api_get", fake_api_get(catalogue_payload())):
        objectives.load_objective_catalogue()


def parse(*argv):
    """`parse_args` of a command that needs no server (`--model` is given)."""
    return config.parse_args(["--model", "qwen3:8b"] + list(argv))


def parse_refused(*argv):
    """`(exit code, stderr)` of a command argparse refuses."""
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        try:
            parse(*argv)
        except SystemExit as exc:
            return exc.code, stderr.getvalue()
    return None, ""


def plan(*argv, jobs=None):
    """`(runs, stdout)` of `levels.plan_runs` for a parsed command."""
    args = parse(*argv)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        runs = levels.plan_runs(args, jobs if jobs is not None else
                                objectives.expand_objective(args))
    return runs, buffer.getvalue()


FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def check_flags():
    """The three flags parse, default to 'no matrix', and refuse nonsense."""
    args = parse()
    check("flags: --repeats defaults to 1", args.repeats == 1, args.repeats)
    check("flags: --levels defaults to no sweep", args.levels is None, args.levels)
    check("flags: --phrasing defaults to the first", args.phrasing == "1", args.phrasing)
    code, err = parse_refused("--repeats", "0")
    check("flags: --repeats 0 is refused (exit 2)", code == 2, code)
    check("flags: ... and says why", "--repeats must be >= 1" in err, err.strip())
    code, err = parse_refused("--phrasing", "all")
    check("flags: --phrasing without --levels is refused", code == 2, code)
    check("flags: ... and names --levels", "--phrasing only applies with --levels" in err,
          err.strip())
    code, err = parse_refused("--levels", "direct", "--task", "Till plot 3.")
    check("flags: --levels + --task is refused", code == 2, code)
    check("flags: ... because both name the instruction", "cannot be combined" in err,
          err.strip())
    check("flags: --level is an alias of --levels",
          parse("--level", "implicit").levels == "implicit")
    args = parse("--levels", "direct,implicit", "--repeats", "2", "--phrasing", "1,3")
    check("flags: a matrix command parses",
          (args.levels, args.repeats, args.phrasing) == ("direct,implicit", 2, "1,3"),
          (args.levels, args.repeats, args.phrasing))


def check_resolve_levels():
    """`--levels` expands to the catalogue's order, typos are refused by name."""
    check("levels: all", levels.resolve_levels("all") == ["direct", "indirect", "implicit"],
          levels.resolve_levels("all"))
    check("levels: nothing means all", levels.resolve_levels(None) == list(levels.LEVELS))
    check("levels: catalogue order, not the flag's order",
          levels.resolve_levels("implicit,direct") == ["direct", "implicit"],
          levels.resolve_levels("implicit,direct"))
    check("levels: case and duplicates collapse",
          levels.resolve_levels("Direct, direct") == ["direct"])
    try:
        levels.resolve_levels("nonsense")
        raised = ""
    except levels.LevelError as exc:
        raised = str(exc)
    check("levels: an unknown level is named", "unknown level(s) ['nonsense']" in raised, raised)
    check("levels: ... next to the known ones", "direct, indirect, implicit" in raised)


def check_resolve_phrasings():
    """`--phrasing` selects 1-based phrasings, `all` takes the level's list."""
    check("phrasing: the default is the first", levels.resolve_phrasings("1", 3) == [1])
    check("phrasing: all", levels.resolve_phrasings("all", 3) == [1, 2, 3])
    check("phrasing: a list keeps catalogue order", levels.resolve_phrasings("3,2", 3) == [2, 3])
    for spec, expect in (("0", "out of range"), ("4", "out of range"),
                         ("x", "not a number")):
        try:
            levels.resolve_phrasings(spec, 3, "direct")
            raised = ""
        except levels.LevelError as exc:
            raised = str(exc)
        check(f"phrasing: {spec!r} is refused ({expect})", expect in raised, raised)


def check_catalogue():
    """The data file carries the 3 farm groups and the 7 scope groups, all levels."""
    catalogue = levels.load_instructions()
    check("catalogue: three farm task groups", list(catalogue.legacy) == [
        "plant_crop_water_task", "harvest_crop_task", "harvest_crop_earn_money_task"],
        list(catalogue.legacy))
    check("catalogue: seven scope task groups",
          list(catalogue.scope) == [group for _, group, _ in SCOPE_TASKS],
          list(catalogue.scope))
    complete = all(set(entry) == set(levels.LEVELS) and all(prompts for prompts in entry.values())
                   for entry in list(catalogue.legacy.values()) + list(catalogue.scope.values()))
    check("catalogue: every group carries all three levels, non-empty", complete)
    # The harness cannot import the batch (the batch depends on the harness), so
    # the file has two readers. They must not drift apart.
    from instruction_catalogue import instructions as batch
    batch_catalogue = batch.load_catalogue()
    check("catalogue: the harness and the batch read the same farm phrasings",
          {group: dict(entry) for group, entry in batch_catalogue.items()} ==
          {group: dict(entry) for group, entry in catalogue.legacy.items()})


def check_groups():
    """Every objective finds the catalogue group the server names for it."""
    check("groups: each scope task resolves to its published group",
          all(levels.group_for_objective(task_id) == group
              for task_id, group, _ in SCOPE_TASKS))
    check("groups: a farm objective resolves to its task group",
          levels.group_for_objective("harvest_normal") == "harvest_crop_task",
          levels.group_for_objective("harvest_normal"))


def check_prompt_formatting():
    """A scope task's sentence carries the crop/plot/qty the reset will set up."""
    check("format: the server's plot id is spelled out",
          levels.plot_label("p03") == "plot 3", levels.plot_label("p03"))
    check("format: two digits survive", levels.plot_label("p12") == "plot 12")
    check("format: an already-written label is left alone",
          levels.plot_label("plot 3") == "plot 3")

    prompts = levels.prompts_for("scope_sell_only")
    check("format: the direct phrasing is the server's own prose",
          prompts["direct"][0] == "Sell 5 kg of wheat from the silo.", prompts["direct"][0])
    moved = levels.prompts_for("scope_sell_only", {"crop": "corn", "qty": 3})
    check("format: --scope moves the sentence with the task",
          moved["direct"][0] == "Sell 3 kg of corn from the silo.", moved["direct"][0])
    check("format: every level of the group is filled in",
          all("{" not in prompt for level in prompts.values() for prompt in level))
    planted = levels.prompts_for("scope_plant_single_plot", {"plot_a": "p07"})
    check("format: an overridden plot is the one named",
          planted["direct"][0] == "Plant wheat in plot 7.", planted["direct"][0])
    farm = levels.prompts_for("harvest_normal")
    check("format: a farm objective uses its own group",
          farm["direct"][0] == "Harvest three crops by the end of day 10.", farm["direct"][0])

    try:
        levels.prompts_for("sell_only")
        raised = ""
    except levels.LevelError as exc:
        raised = str(exc)
    check("format: an objective without a group is refused",
          "not covered by the instruction catalogue" in raised, raised)
    check("format: ... next to the objectives that have one",
          "harvest_normal" in raised and "scope_sell_only" in raised, raised)


def check_plan_runs():
    """The plan: one run per (task, level, phrasing, repeat), repeats paired by seed."""
    runs, out = plan("--objective", "scope_sell_only")
    check("plan: a plain command is still one run", len(runs) == 1, len(runs))
    check("plan: ... with today's tag and no level",
          (runs[0].suffix, runs[0].level, runs[0].task) == ("", None, None),
          (runs[0].suffix, runs[0].level, runs[0].task))
    check("plan: ... and no plan line", out.strip() == "", out.strip())

    runs, _ = plan("--objective", "scope_sell_only", "--repeats", "3", "--seed", "5")
    check("plan: --repeats 3 is three episodes", len(runs) == 3, len(runs))
    check("plan: repeat r runs seed --seed + r - 1",
          [run.seed for run in runs] == [5, 6, 7], [run.seed for run in runs])
    check("plan: ... and nothing else",
          [run.suffix for run in runs] == ["_r1", "_r2", "_r3"],
          [run.suffix for run in runs])

    runs, out = plan("--objective", "scope_sell_only", "--levels", "all", "--repeats", "2")
    check("plan: 3 levels x 1 phrasing x 2 repeats", len(runs) == 6, len(runs))
    check("plan: levels keep the catalogue's order",
          [run.level for run in runs] ==
          ["direct"] * 2 + ["indirect"] * 2 + ["implicit"] * 2,
          [run.level for run in runs])
    check("plan: repeats are paired across the levels - same worlds, one wording",
          [run.seed for run in runs] == [1, 2, 1, 2, 1, 2],
          [run.seed for run in runs])
    check("plan: every level asks with its own sentence",
          len({runs[index].task for index in (0, 2, 4)}) == 3,
          [runs[index].task for index in (0, 2, 4)])
    check("plan: ... which is the level's first phrasing",
          runs[0].task == "Sell 5 kg of wheat from the silo.", runs[0].task)
    check("plan: tags name the objective, the level and the repeat",
          runs[0].suffix == "_scope_sell_only_direct_p1_r1", runs[0].suffix)
    check("plan: the matrix is announced once", "episodes planned: 6" in out, out.strip())

    runs, _ = plan("--objective", "scope_till_only", "--levels", "direct",
                   "--phrasing", "all")
    check("plan: --phrasing all is every phrasing of the level", len(runs) == 3, len(runs))
    check("plan: ... in catalogue order",
          [run.task for run in runs] ==
          ["Till plot 3.", "Till the soil in plot 3.",
           "Turn over the soil of plot 3 by tilling it."],
          [run.task for run in runs])
    check("plan: ... numbered from 1 in the tag",
          [run.suffix for run in runs] ==
          ["_scope_till_only_direct_p1", "_scope_till_only_direct_p2",
           "_scope_till_only_direct_p3"],
          [run.suffix for run in runs])

    runs, _ = plan("--objective", "all", "--levels", "indirect")
    check("plan: --objective all x one level is one run per task",
          len(runs) == len(SCOPE_IDS), len(runs))
    check("plan: ... each phrased from its own group",
          [run.objective for run in runs] == SCOPE_IDS, [run.objective for run in runs])
    check("plan: ... tagged per task and level",
          runs[5].suffix == "_scope_sell_only_indirect_p1", runs[5].suffix)
    check("plan: ... on one shared seed while there are no repeats",
          {run.seed for run in runs} == {1}, {run.seed for run in runs})

    runs, _ = plan("--preset", "normal", "--levels", "implicit", jobs=[None])
    check("plan: --levels without --objective phrases the preset's objective",
          runs[0].objective == "harvest_normal", runs[0].objective)
    check("plan: ... in that objective's implicit wording",
          "three crops" in runs[0].task, runs[0].task)

    runs, out = plan("--objective", "scope_sell_only", "--levels", "all",
                     "--phrasing", "9")
    check("plan: a phrasing out of range runs nothing", runs == [], runs)
    check("plan: ... and says why", "out of range" in out, out.strip())

    runs, out = plan("--objective", "sell_only", "--levels", "all")
    check("plan: an objective without catalogue sentences runs nothing", runs == [], runs)
    check("plan: ... naming the covered objectives",
          "not covered by the instruction catalogue" in out, out.strip())

    # The artefact name is `{model}_{preset}_seed{seed}{tag}`: two episodes that
    # agree on seed and tag would overwrite each other's log and summary, which is
    # exactly what a full matrix would do if the level stayed out of the tag.
    runs, _ = plan("--objective", "all", "--levels", "all", "--phrasing", "all",
                   "--repeats", "3", "--tag", "_full")
    check("plan: 7 tasks x 3 levels x 3 phrasings x 3 repeats",
          len(runs) == 7 * 3 * 3 * 3, len(runs))
    stems = [f"qwen3:8b_easy_seed{run.seed}_full{run.suffix}" for run in runs]
    check("plan: no two episodes share an artefact name",
          len(set(stems)) == len(stems), len(set(stems)))


def main():
    print("levels CLI: --levels, --phrasing, --repeats")
    load()
    check_flags()
    check_resolve_levels()
    check_resolve_phrasings()
    check_catalogue()
    check_groups()
    check_prompt_formatting()
    check_plan_runs()
    print("")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
