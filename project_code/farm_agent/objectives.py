"""Objective selection: what the episode is scored on.

The ids are never hard-coded here - they come from the running server
(`GET /api/v1/objectives`), so a new objective in `sim/systems/objective.js`
reaches this harness without an edit. What this module does enforce is that the
run's summary names the same goal the server is scoring.

Two families of objective live behind the same `--objective` flag:

* the three **farm objectives** (`starter_easy`, `harvest_normal`,
  `profit_hard`), one per preset, scored on whole-field counters;
* the seven **scope tasks** (`scope_plant_single_plot` ... `scope_inspect_only`),
  each one plot and exactly one correct action, with their own set-up
  (`sim/systems/scope_objectives.js`). They take parameters (`--scope`), every one
  of which has a default, and `--objective all` runs all seven in one command.

`GET /api/v1/objectives?scope=1` publishes both halves plus the parameter
vocabulary; a server older than the scope tasks answers the same endpoint with
the legacy list only, which is exactly the behaviour this module falls back to.
"""

import logging

from . import runtime
from .api import api_get

logger = logging.getLogger(__name__)

#: Values `--objective` accepts for "every scope task" (`all` is the shorthand).
ALL_KEYWORDS = ("all", "scope_all", "scope_*")

#: Parameter defaults of the scope tasks, repeated here only for a server whose
#: catalogue predates `defaults` (`sim/systems/scope_objectives.js`
#: `DEFAULT_SCOPE`): without them a note could not name the task's own values.
FALLBACK_SCOPE = {"crop": "wheat", "plot_a": "p03", "plot_b": "p09", "qty": 5, "truth": "dry"}



def load_objective_catalogue():
    """Objectives the server accepts, and the one each preset assigns by default.

    ``POST /api/v1/reset {objective}`` takes any id from
    ``sim/systems/objective.js`` / ``sim/systems/scope_objectives.js``, so the
    catalogue is read from the server instead of being duplicated here. A server
    started before ``GET /api/v1/objectives`` existed still answers
    ``/api/v1/config``, whose presets name their default objective - which is
    enough to validate a choice.
    """
    runtime.objective_catalog = []
    runtime.legacy_objectives = []
    runtime.scope_objectives = []
    runtime.scope_params = []
    runtime.preset_objectives = {}
    try:
        # `?scope=1` asks for the scope half as well; a pre-scope server ignores
        # the query and answers with `objectives` only, which is the fallback below.
        payload = api_get("/api/v1/objectives", scope=1)
        runtime.objective_catalog = payload.get("objectives") or []
        runtime.legacy_objectives = payload.get("legacy_objectives") or list(runtime.objective_catalog)
        runtime.scope_objectives = payload.get("scope_objectives") or []
        runtime.scope_params = payload.get("scope_params") or []
    except Exception as exc:
        print(f"note: this server does not list its objectives ({exc}); "
              f"falling back to the preset defaults of /api/v1/config")
    try:
        presets = api_get("/api/v1/config")["presets"]
        runtime.preset_objectives = {name: preset.get("objective")
                                     for name, preset in presets.items()}
    except Exception as exc:
        print(f"note: cannot read the preset catalogue either ({exc})")
    if not runtime.objective_catalog:
        ids = sorted({obj_id for obj_id in runtime.preset_objectives.values() if obj_id})
        runtime.objective_catalog = [{"id": obj_id, "text": "", "deadline_day": "?",
                                      "reward": "?"} for obj_id in ids]
        runtime.legacy_objectives = list(runtime.objective_catalog)
    if runtime.scope_objectives and not runtime.scope_params:
        # Cannot happen on a current server; keeps `--scope` usable and documented
        # if a catalogue ever arrives with tasks but without their vocabulary.
        runtime.scope_params = sorted(FALLBACK_SCOPE)
    return runtime.objective_catalog


def scope_ids():
    """Ids of the `scope_*` tasks the server publishes, in catalogue order."""
    return [entry["id"] for entry in runtime.scope_objectives]


def is_scope_id(objective_id):
    """Whether `objective_id` is one of the one-plot tasks (`scope_` prefix)."""
    return str(objective_id or "").startswith("scope_")


def scope_entry(objective_id):
    """Catalogue entry of a scope task ({} when the server did not publish it)."""
    for entry in runtime.scope_objectives:
        if entry["id"] == objective_id:
            return entry
    return {}


def resolved_scope(objective_id, overrides=None):
    """The parameters a reset of `objective_id` will carry: defaults + `--scope`.

    The task's own defaults come from the catalogue (`defaults`), so the note
    printed before a run names the same crop/qty/plot the server is about to set
    up - including the ones `--scope` did not mention. Unknown keys are dropped
    here; `validate_scope_params` rejects them before the run starts.
    """
    entry = scope_entry(objective_id)
    scope = dict(entry.get("defaults") or FALLBACK_SCOPE)
    allowed = entry.get("params") or runtime.scope_params or list(scope)
    for key, value in (overrides or {}).items():
        if key in allowed:
            scope[key] = value
    return {key: scope[key] for key in sorted(scope)}


def describe_scope(objective_id, overrides=None):
    """`crop=wheat plot_a=p03 qty=5 truth=dry | instruction group: ...`."""
    entry = scope_entry(objective_id)
    scope = resolved_scope(objective_id, overrides)
    text = " ".join(f"{key}={value}" for key, value in scope.items())
    if entry.get("scope_task"):
        text += f" | instruction group: {entry['scope_task']}"
    return text


def expand_objective(args):
    """The objectives this run scores, one fresh episode each.

    `--objective all` expands to every scope task the server publishes (the sweep
    the seven `scope_tasks` groups of `Indirect_instructions.py` need); a single
    id stays one job, and no `--objective` at all stays `[None]`, i.e. "the
    objective the preset assigns", which `episode.prepare_episode` leaves out of
    the reset payload.
    """
    requested = (args.objective or "").strip()
    if not requested:
        return [None]
    if requested.lower() in ALL_KEYWORDS:
        ids = scope_ids()
        if not ids:
            print(f"--objective {requested} needs a server that publishes its scope_* "
                  f"tasks (GET /api/v1/objectives?scope=1) - restart the farm-sim server")
        return ids
    return [requested]


def print_objectives():
    """`--list-objectives`: what the server can score and which preset picks what."""
    load_objective_catalogue()
    if not runtime.objective_catalog:
        print("the server lists no objectives - is the farm-sim server reachable?")
        return
    print(f"{'id':<24} {'deadline':>8}  {'reward':>6}  objective")
    for entry in runtime.legacy_objectives or runtime.objective_catalog:
        print(f"{entry['id']:<24} {str(entry.get('deadline_day', '?')):>8}  "
              f"${str(entry.get('reward', '?')):>5}  {entry.get('text', '')}")
    if runtime.scope_objectives:
        print("")
        print("scope tasks - one plot, one correct action, one measurable outcome:")
        print(f"{'id':<24} {'instruction group':<24} scope (defaults; --scope overrides)")
        for entry in runtime.scope_objectives:
            scope = " ".join(f"{key}={value}"
                             for key, value in resolved_scope(entry["id"]).items())
            print(f"{entry['id']:<24} {str(entry.get('scope_task', '?')):<24} {scope}")
        print("")
        print(f"scope parameters: {', '.join(runtime.scope_params)}")
        print("every parameter has a default, so --objective scope_sell_only is enough;")
        print("--scope crop=corn qty=8 moves the task to another crop/amount")
        print("--objective all runs every scope task above, one fresh episode each")
    print("")
    print("default objective per preset:")
    for name, obj_id in runtime.preset_objectives.items():
        print(f"  {name:<8} {obj_id}")
    print("")
    print("any preset accepts any id, e.g. --preset easy --objective harvest_normal")
    print("(the preset then only decides the world: money, seeds, weather, pests, rovers)")


def validate_objective(args):
    """Reject an unknown `--objective` before anything is reset.

    The server falls back to ``starter_easy`` for an unknown id (`objective.js`),
    which would make a run silently score a different goal than the one asked for.
    """
    if not args.objective:
        return 0
    if not runtime.objective_catalog:
        load_objective_catalogue()
    if args.objective.strip().lower() in ALL_KEYWORDS:
        # `all` is not an id, it is "every scope task this server publishes".
        if scope_ids():
            return 0
        print(f"--objective {args.objective} needs a server that publishes its scope_* "
              f"tasks (GET /api/v1/objectives?scope=1)")
        return 2
    ids = [entry["id"] for entry in runtime.objective_catalog]
    if not ids:
        print(f"note: cannot validate --objective {args.objective}; the server decides")
        return 0
    if args.objective not in ids:
        print(f"unknown objective: {args.objective}")
        print(f"available: {', '.join(ids)}")
        print("list them with: --list-objectives")
        return 2
    return 0


def validate_scope_params(args):
    """Reject a `--scope` key the reset would fail on, before anything is reset.

    The server answers an unknown key with 400 `BAD_SCOPE`; catching it here keeps
    a typo from costing a reset (and, in an `--objective all` sweep, the whole run).
    """
    params = getattr(args, "scope", None) or {}
    if not params:
        return 0
    known = runtime.scope_params or []
    if not known:
        return 0              # older server: let the reset answer for itself
    unknown = [key for key in params if key not in known]
    if unknown:
        print(f"unknown --scope parameter(s): {', '.join(unknown)}")
        print(f"available: {', '.join(known)}")
        print("the reset would answer 400 BAD_SCOPE - see --list-objectives for defaults")
        return 2
    return 0


def describe_objective(args):
    """The lines that make the preset/objective mix of a run unambiguous."""
    default = runtime.preset_objectives.get(args.preset) or "?"
    if not args.objective:
        return f"objective: {default} (the {args.preset} preset default)"
    line = f"objective: {args.objective} (requested; {args.preset} preset default: {default})"
    if is_scope_id(args.objective):
        # The task's own parameters, with `--scope` on top: the run is only
        # reproducible if the log says which crop/plot/qty the set-up used,
        # including the ones the command line left at their defaults.
        line += f"\nscope: {describe_scope(args.objective, getattr(args, 'scope', None))}"
    if args.task:
        line += (f"\nnote: --task only rewrites the instruction text - "
                 f"{args.objective} is what the server scores")
    return line


def verify_episode_objective(args):
    """Check that the running episode scores the goal this run claims to score.

    Called from `farm_agent.episode.prepare_episode`, i.e. after `/api/v1/reset`
    or after adopting a running episode with `--no-reset`. It is the guard against
    the defect that made the recorded logs unusable: a run whose summary named one
    objective while the server was scoring another (a leftover episode, or an id
    the server did not know and replaced with `starter_easy`).
    """
    actual = (runtime.state.get("objective") or {}).get("id")
    if args.objective:
        expected = args.objective
    elif args.no_reset:
        expected = None          # the running episode decides; --objective is the only contract
    else:
        expected = runtime.preset_objectives.get(args.preset)
    if not actual:
        print("warning: the state carries no objective id - cannot verify the goal")
        logger.warning("no objective id in the state - cannot verify the goal")
        return 0
    if expected and actual != expected:
        print(f"objective mismatch: the episode scores {actual}, this run expects {expected}")
        print("start a fresh episode (drop --no-reset) or pass a matching --objective")
        logger.error(f"objective mismatch: episode={actual} expected={expected} "
                     f"requested={args.objective or 'preset default'}")
        return 3
    source = "requested" if args.objective else ("running episode" if args.no_reset else "preset default")
    print(f"objective verified: {actual} ({source})")
    logger.info(f"objective verified: {actual} ({source}); requested="
                f"{args.objective or 'preset default'}")
    return 0
