"""Offline regression test for `--scope`, `--objective all` and the step budget.

No server and no LLM: everything here is the harness's own plumbing, and each
check is a claim that was wrong (or that could silently go wrong) while the
scope tasks were being wired up:

* `--scope` is optional - every parameter has a default on the task, so
  `--objective scope_sell_only` alone must be a complete command, and the reset
  payload must carry only the keys the caller actually overrode (the server
  merges them over its own defaults);
* `--objective all` expands to exactly the scope tasks the server publishes, so
  the seven `scope_tasks` groups of `Indirect_instructions.py` are one command;
* a `scope_*` episode runs with the short step budget unless `--max-steps` says
  otherwise, and a farm objective keeps the 60 it has always had;
* a 400 `BAD_SCOPE` reset is reported with the server's own reason (exit 4)
  instead of a bare `HTTPError`, so nothing is silently scored;
* `resolve_task` treats a scope task's prose as its instruction instead of
  warning about the missing `--task` on all seven episodes of a sweep.

Run it from `project_code` (the folder that contains `farm_agent`):

    python test_scope_cli.py          # assertions, exit code 0 or 1
"""

import contextlib
import io
import json
import sys
import types
from unittest import mock

import requests

from farm_agent import config, episode, objectives, runtime

#: The seven scope tasks as `GET /api/v1/objectives?scope=1` publishes them
#: (`scopeCatalog` of `sim/systems/objective.js`): one entry per task, with the
#: instruction-catalogue group and the parameter defaults the harness notes quote.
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

LEGACY = [
    {"id": "starter_easy", "label": "Starter", "text": "Plant 2 crops and keep them watered.",
     "deadline_day": 4, "reward": 40},
    {"id": "harvest_normal", "label": "Harvest", "text": "Harvest 3 crops before day 10.",
     "deadline_day": 10, "reward": 60},
    {"id": "profit_hard", "label": "Profit", "text": "Earn $150 before day 18.",
     "deadline_day": 18, "reward": 100},
]

SCOPE = [{"id": task_id, "label": task_id, "text": text, "scope_task": group, "kind": "scope",
          "deadline_day": 2, "reward": 25, "params": PARAMS, "defaults": dict(DEFAULTS)}
         for task_id, group, text in SCOPE_TASKS]


def catalogue_payload():
    """What a current server answers for `/api/v1/objectives?scope=1`."""
    return {"objectives": LEGACY + SCOPE, "legacy_objectives": list(LEGACY),
            "scope_objectives": SCOPE, "scope_params": PARAMS}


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


def load(payload=None):
    """Load `payload` as the served catalogue (the current one when omitted)."""
    with mock.patch.object(objectives, "api_get", fake_api_get(payload or catalogue_payload())):
        objectives.load_objective_catalogue()


def scope_state(objective_id="scope_sell_only", text="Sell 5 kg of wheat from the silo."):
    """A `/api/v1/state` payload shaped like a scope episode's."""
    return {
        "preset": "easy", "seed": 1, "tick": 0, "task": text,
        "time": {"paused": True, "day": 1},
        "player": {"tile": [3, 5]},
        "objective": {"id": objective_id, "text": text, "is_complete": False,
                      "is_failed": False, "deadline_day": 2, "reward": 25,
                      "scope": dict(DEFAULTS), "expect": {"needs_water": True}},
    }


def http_error(status, payload):
    """The `requests.HTTPError` `raise_for_status` throws, with the body attached."""
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    return requests.HTTPError(f"{status} Client Error", response=response)


def run_quietly(func, *args, **kwargs):
    """`func(*args)`, and the text it printed (the per-episode notes)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = func(*args, **kwargs)
    return result, buffer.getvalue()


FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def check_parse_scope_params():
    """`--scope` is repeatable, comma separated, and rejects a bare key."""
    check("scope: repeated flags merge",
          config.parse_scope_params(["crop=wheat", "qty=5"]) == {"crop": "wheat", "qty": "5"})
    check("scope: one flag may carry several pairs",
          config.parse_scope_params(["crop=corn,qty=8"]) == {"crop": "corn", "qty": "8"})
    check("scope: spaces around key and value are stripped",
          config.parse_scope_params([" plot_a = plot 3 "]) == {"plot_a": "plot 3"})
    check("scope: no flag is an empty override", config.parse_scope_params(None) == {})
    try:
        config.parse_scope_params(["qty"])
    except ValueError as exc:
        check("scope: a bare key raises with the expected form", "KEY=VALUE" in str(exc), str(exc))
    else:
        check("scope: a bare key raises with the expected form", False, "no ValueError")


def check_parse_args():
    """The flags are optional; only a malformed `--scope` is a usage error."""
    args = config.parse_args(["--check-api"])
    check("args: --max-steps defaults to None (resolved per objective)",
          args.max_steps is None, str(args.max_steps))
    check("args: --scope defaults to an empty override", args.scope == {}, str(args.scope))

    args = config.parse_args(["--check-api", "--objective", "all",
                              "--scope", "crop=corn,qty=5", "--scope", "truth=moist"])
    check("args: --scope reaches args as a dict",
          args.scope == {"crop": "corn", "qty": "5", "truth": "moist"}, str(args.scope))
    check("args: --scope-params is the same flag",
          config.parse_args(["--check-api", "--scope-params", "qty=3"]).scope == {"qty": "3"})

    for label, argv in (("a malformed --scope", ["--check-api", "--scope", "qty"]),
                        ("--max-steps 0", ["--check-api", "--max-steps", "0"])):
        try:
            config.parse_args(argv)
        except SystemExit as exc:
            check(f"args: {label} exits 2", exc.code == 2, str(exc.code))
        else:
            check(f"args: {label} exits 2", False, "no SystemExit")


def check_max_steps():
    """An explicit budget wins; otherwise the objective kind decides."""
    check("budget: a farm objective keeps 60",
          config.resolve_max_steps(None, False) == config.DEFAULT_MAX_STEPS == 60)
    check("budget: a scope task gets 15",
          config.resolve_max_steps(None, True) == config.SCOPE_MAX_STEPS == 15)
    check("budget: an explicit --max-steps wins for a scope task",
          config.resolve_max_steps(3, True) == 3)
    check("budget: an explicit --max-steps wins for a farm objective",
          config.resolve_max_steps(12, False) == 12)


def check_catalogue():
    """The scope half of the catalogue and the `all` sweep."""
    load()
    check("catalogue: the seven scope tasks are published", objectives.scope_ids() == SCOPE_IDS,
          str(objectives.scope_ids()))
    check("catalogue: the parameter vocabulary is published", runtime.scope_params == PARAMS,
          str(runtime.scope_params))
    check("catalogue: the legacy objectives stay separate",
          [entry["id"] for entry in runtime.legacy_objectives] ==
          ["starter_easy", "harvest_normal", "profit_hard"])

    check("all: expands to every scope task, in catalogue order",
          objectives.expand_objective(types.SimpleNamespace(objective="all")) == SCOPE_IDS)
    check("all: the keyword is case-insensitive",
          objectives.expand_objective(types.SimpleNamespace(objective="ALL")) == SCOPE_IDS)
    check("all: a single id stays one job",
          objectives.expand_objective(types.SimpleNamespace(objective="scope_till_only"))
          == ["scope_till_only"])
    check("all: no --objective stays the preset default",
          objectives.expand_objective(types.SimpleNamespace(objective=None)) == [None])

    check("validate: `all` is accepted", objectives.validate_objective(
        types.SimpleNamespace(objective="all")) == 0)
    check("validate: a scope id is accepted", objectives.validate_objective(
        types.SimpleNamespace(objective="scope_inspect_only")) == 0)
    check("validate: a typo is still rejected", objectives.validate_objective(
        types.SimpleNamespace(objective="scope_nope")) == 2)


def check_scope_notes():
    """The resolved parameters a run prints, and the `--scope` vocabulary guard."""
    check("scope: the task's own defaults fill the gaps",
          objectives.resolved_scope("scope_sell_only") == DEFAULTS,
          str(objectives.resolved_scope("scope_sell_only")))
    check("scope: an override replaces only its own key",
          objectives.resolved_scope("scope_sell_only", {"crop": "corn"})
          == dict(DEFAULTS, crop="corn"))
    check("scope: the note names the group the task answers",
          objectives.describe_scope("scope_sell_only").endswith("sell_only_task")
          and "crop=wheat" in objectives.describe_scope("scope_sell_only"),
          objectives.describe_scope("scope_sell_only"))
    check("scope: a known parameter passes validation",
          objectives.validate_scope_params(types.SimpleNamespace(scope={"crop": "corn"})) == 0)
    result, printed = run_quietly(objectives.validate_scope_params,
                                  types.SimpleNamespace(scope={"crop_b": "corn"}))
    check("scope: an unknown parameter is rejected before the reset", result == 2, str(result))
    check("scope: the rejection lists the parameters the server knows",
          "crop, plot_a, plot_b, qty, truth" in printed, printed)


def check_old_server():
    """A server without the scope tasks must not silently sweep nothing."""
    load({"objectives": list(LEGACY)})
    check("old server: no scope tasks are published", objectives.scope_ids() == [])
    check("old server: `all` expands to nothing", objectives.expand_objective(
        types.SimpleNamespace(objective="all")) == [])
    check("old server: `all` is rejected instead of scoring starter_easy",
          objectives.validate_objective(types.SimpleNamespace(objective="all")) == 2)
    load()


def check_reset_payload():
    """`scope` travels with the reset, and only for a scope objective."""
    load()
    captured = {}

    def fake_post(path, payload, include_state=False):
        captured.update({"path": path, "payload": payload})
        return {"episode": 1, "preset": "easy", "seed": 1, "state": scope_state()}

    args = types.SimpleNamespace(no_reset=False, preset="easy", seed=1,
                                 objective="scope_sell_only", task=None,
                                 scope={"crop": "corn", "qty": "8"})
    with mock.patch.object(episode, "api_post", fake_post):
        _, printed = run_quietly(episode.prepare_episode, args)
    payload = captured["payload"]
    check("reset: the objective is sent", payload.get("objective") == "scope_sell_only",
          str(payload))
    check("reset: only the --scope overrides are sent",
          payload.get("scope") == {"crop": "corn", "qty": "8"}, str(payload))
    check("reset: no task key without --task",
          "task" not in payload and payload.get("preset") == "easy", str(payload))
    check("reset: the episode's objective is verified", "objective verified" in printed, printed)

    # A farm objective must not carry a scope payload: the server would ignore it,
    # but a summary claiming a harvest was set up with `crop=corn` would be a lie.
    captured.clear()
    args = types.SimpleNamespace(no_reset=False, preset="easy", seed=1,
                                 objective="harvest_normal", task=None, scope={"crop": "corn"})
    with mock.patch.object(episode, "api_post", fake_post):
        with mock.patch.object(episode, "verify_episode_objective", lambda a: 0):
            run_quietly(episode.prepare_episode, args)
    check("reset: a farm objective carries no scope payload",
          "scope" not in captured["payload"], str(captured["payload"]))

    # Without `--objective` the goal is the preset's, so nothing names it either.
    captured.clear()
    args = types.SimpleNamespace(no_reset=False, preset="easy", seed=1,
                                 objective=None, task="Grow something.", scope={})
    with mock.patch.object(episode, "api_post", fake_post):
        with mock.patch.object(episode, "verify_episode_objective", lambda a: 0):
            run_quietly(episode.prepare_episode, args)
    check("reset: --task is still sent when given",
          captured["payload"].get("task") == "Grow something." and
          "objective" not in captured["payload"], str(captured["payload"]))


def check_bad_scope():
    """A refused set-up is reported with the server's own reason, as exit 4."""
    load()

    def broken_post(path, payload, include_state=False):
        raise http_error(400, {"ok": False, "reason": "BAD_SCOPE",
                               "message": "unknown crop: 'cornb'",
                               "scope": {"crop": "cornb"}})

    args = types.SimpleNamespace(no_reset=False, preset="easy", seed=1,
                                 objective="scope_sell_only", task=None,
                                 scope={"crop": "cornb"})
    buffer = io.StringIO()
    try:
        with mock.patch.object(episode, "api_post", broken_post):
            with contextlib.redirect_stdout(buffer):
                episode.prepare_episode(args)
    except SystemExit as exc:
        check("bad scope: the run stops with exit 4", exc.code == 4, str(exc.code))
    else:
        check("bad scope: the run stops with exit 4", False, "no SystemExit")
    printed = buffer.getvalue()
    check("bad scope: the server's reason is printed",
          "BAD_SCOPE" in printed and "unknown crop" in printed, printed)


def check_resolve_task():
    """A scope task's prose is its instruction - no warning, no deadline tail."""
    load()
    runtime.state = scope_state("scope_inspect_only", "Check whether plot 3 needs water.")
    runtime.OBJECTIVE_VISIBLE = False
    task, printed = run_quietly(episode.resolve_task, types.SimpleNamespace(task=None))
    check("task: a scope episode hands over the objective prose",
          task == "Check whether plot 3 needs water.", task)
    check("task: no `no --task` warning for a scope episode", "warning:" not in printed, printed)

    runtime.state = scope_state("profit_hard", "Earn $150 before day 18.")
    _, printed = run_quietly(episode.resolve_task, types.SimpleNamespace(task=None))
    check("task: a farm episode still warns that the prose is the only instruction",
          "warning: no --task given" in printed, printed)
    runtime.state = {}


def main():
    print("scope CLI: --scope, --objective all, per-kind step budget, BAD_SCOPE")
    check_parse_scope_params()
    check_parse_args()
    check_max_steps()
    check_catalogue()
    check_scope_notes()
    check_old_server()
    check_reset_payload()
    check_bad_scope()
    check_resolve_task()
    print("")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())





