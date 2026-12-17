"""`--levels` / `--repeats`: the wording of the instruction as a controlled variable.

`Indirect_instructions.py` is the repository's catalogue of task phrasings: every
task group is written three times - `direct` ("Till plot 3."), `indirect`
("Plot 3 needs to be tilled.") and `implicit` ("The soil in plot 3 has not been
broken up yet.") - and every level carries several phrasings of the same request.
In the seven `scope_tasks` groups the three levels differ in one thing each: an
imperative that names the action, the same action verb under a deontic modal
with the target as its subject and no negation, and a plain statement of the
state that is missing - no deontic modal and no action verb, so the goal has to
be inferred while the target stays named. Those groups are keyed by the
`scope_task` field the server publishes (`GET /api/v1/objectives?scope=1`), so a
`scope_*` objective knows which group of sentences belongs to it; the three
`tasks` groups are the farm objectives of `sim/systems/objective.js`.

This module turns those two facts into a run plan: *which* episodes one
`--levels` / `--repeats` invocation is, and *which sentence* each of them asks
for. It is read-only and offline - no server, no LLM - so a dry plan and the
test suite can resolve a wording without starting an episode.

Three decisions live here:

1. **Wording, not goal.** `--levels` swaps the sentence the model reads; the
   objective, the world (`--preset`) and the scored goal are untouched. That is
   what makes direct/indirect/implicit comparable - the same farm, three ways of
   asking for the same thing.
2. **Paired seeds.** Repeat `r` runs seed `--seed + r - 1`, the relation
   `instruction_catalogue` uses, so every wording of one cell is scored on the
   same worlds: a difference between levels cannot be a difference in the farm.
3. **Order.** objective -> level -> phrasing -> repeat, i.e. the catalogue's own
   order, so an interrupted run is a balanced prefix of the matrix.

The catalogue file stays the single source of the sentences; nothing here
rewrites it, and a group it does not carry is an error naming the groups it does.
"""

import importlib.util
import os
from collections import OrderedDict
from dataclasses import dataclass

from . import objectives, runtime

#: The directness levels, in catalogue order. `--levels all` expands to this.
LEVELS = ("direct", "indirect", "implicit")

#: `project_code/Indirect_instructions.py`, the data file `instruction_catalogue`
#: reads as well: the harness must not import that package (the batch depends on
#: the harness, not the other way round), so the path is resolved here.
DEFAULT_INSTRUCTIONS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Indirect_instructions.py")

#: Legacy objective id -> catalogue task group. The three farm objectives the
#: `tasks` list was written for; each group's deadline is the day its prompts
#: talk about (day 4 / day 10 / day 18).
OBJECTIVE_GROUPS = {
    "starter_easy": "plant_crop_water_task",
    "harvest_normal": "harvest_crop_task",
    "profit_hard": "harvest_crop_earn_money_task",
}

#: Keys of a scope task that name a plot. The server spells them `p03`, the
#: prompts say "plot 3" (`PARAMS` of the catalogue file).
PLOT_KEYS = ("plot_a", "plot_b")


class LevelError(Exception):
    """The catalogue or the flags cannot produce an instruction for this run."""


@dataclass(frozen=True)
class Catalogue:
    """What `Indirect_instructions.py` offers: groups per half, plus `PARAMS`."""

    legacy: "OrderedDict[str, OrderedDict[str, list]]"
    scope: "OrderedDict[str, OrderedDict[str, list]]"
    params: dict
    path: str

    def groups(self, scope_half):
        """The group table a `scope_*` (or a legacy) objective is looked up in."""
        return self.scope if scope_half else self.legacy


@dataclass(frozen=True)
class Run:
    """One episode of a run: which goal, which wording, which world."""

    objective: str      # objective id; None means "the preset's own objective"
    level: str          # direct | indirect | implicit; None means no --levels
    phrasing: int       # 1-based position in the level's prompt list; None without --levels
    task: str           # the instruction text, or None to keep --task
    repeat: int         # 1-based repeat; selects the seed
    seed: int           # world seed handed to the episode
    suffix: str         # what makes this episode's artefacts unique
    label: str          # one console line naming goal, wording and repeat


def load_instructions(path=None):
    """Read the catalogue file: `tasks`, `scope_tasks` and `PARAMS`.

    Loaded by path with `importlib` - it is a data file someone edits between
    experiments, not a package module - and every problem is a `LevelError` that
    names the offending entry, because the failure it guards against is silent:
    a level that vanishes from a group would otherwise just produce fewer
    episodes than the run claims.
    """
    path = os.path.abspath(path or DEFAULT_INSTRUCTIONS_FILE)
    if not os.path.isfile(path):
        raise LevelError(f"instruction catalogue not found: {path}")
    spec = importlib.util.spec_from_file_location("instruction_levels_data", path)
    if spec is None or spec.loader is None:
        raise LevelError(f"cannot load {path} as a Python file")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise LevelError(f"cannot import {path}: {exc}")

    # `tasks` is the file's current spelling, `tasks2` the one it shipped with.
    legacy = _read_groups(getattr(module, "tasks", None) or getattr(module, "tasks2", None),
                          path, "tasks")
    scope = _read_groups(getattr(module, "scope_tasks", None), path, "scope_tasks")
    params = getattr(module, "PARAMS", None) or {}
    return Catalogue(legacy=legacy, scope=scope, params=dict(params), path=path)


def _read_groups(entries, path, name):
    """`[{group: {level: [prompt, ...]}}, ...]` -> `OrderedDict[group][level]`."""
    if entries is None:
        return OrderedDict()
    if not isinstance(entries, list) or not entries:
        raise LevelError(f"{path} defines no non-empty `{name}` list")
    groups = OrderedDict()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise LevelError(f"{path}: {name} entry {index} must be a dict with exactly one "
                             f"task group as its key")
        group, levels = next(iter(entry.items()))
        if group in groups:
            raise LevelError(f"{path}: task group {group!r} appears more than once in `{name}`")
        if not isinstance(levels, dict) or not levels:
            raise LevelError(f"{path}: {group!r} has no levels")
        unknown = [level for level in levels if level not in LEVELS]
        if unknown:
            raise LevelError(f"{path}: {group!r} has unknown level(s) {unknown}; "
                             f"known levels: {', '.join(LEVELS)}")
        cleaned = OrderedDict()
        for level in LEVELS:
            if level not in levels:
                continue
            prompts = levels[level]
            if isinstance(prompts, str):
                prompts = [prompts]
            if not isinstance(prompts, list) or not prompts:
                raise LevelError(f"{path}: {group!r}/{level!r} must be a non-empty list of "
                                 f"prompts")
            for number, prompt in enumerate(prompts, 1):
                if not isinstance(prompt, str) or not prompt.strip():
                    raise LevelError(f"{path}: {group!r}/{level!r} prompt {number} is not a "
                                     f"non-empty string")
            cleaned[level] = [prompt.strip() for prompt in prompts]
        groups[group] = cleaned
    return groups


def _split(spec):
    """`"a, B ,a"` -> `["a", "B"]` (order kept, blanks and duplicates dropped)."""
    wanted = []
    for part in str(spec or "").replace(";", ",").split(","):
        part = part.strip()
        if part and part not in wanted:
            wanted.append(part)
    return wanted


def resolve_levels(spec):
    """Expand `--levels` (`all`, `*` or a comma list) to the catalogue's order."""
    text = str(spec or "").strip()
    if not text or text.lower() in ("all", "*"):
        return list(LEVELS)
    wanted, unknown = [], []
    for part in _split(text):
        lowered = part.lower()
        if lowered not in LEVELS:
            unknown.append(part)
        elif lowered not in wanted:
            wanted.append(lowered)
    if unknown:
        raise LevelError(f"unknown level(s) {unknown}; known levels: {', '.join(LEVELS)}")
    return [level for level in LEVELS if level in wanted]


def resolve_phrasings(spec, count, level=None):
    """Expand `--phrasing` (`all`, `*` or a comma list of 1-based numbers)."""
    text = str(spec or "").strip()
    if not text:
        return [1]
    if text.lower() in ("all", "*"):
        return list(range(1, count + 1))
    wanted = []
    for part in _split(text):
        try:
            number = int(part)
        except ValueError:
            raise LevelError(f"phrasing {part!r} is not a number (1..{count} or `all`)")
        if not 1 <= number <= count:
            raise LevelError(f"phrasing {number} is out of range: {level or 'this task'} "
                             f"carries {count} phrasing(s)")
        if number not in wanted:
            wanted.append(number)
    return sorted(wanted)


def plot_label(value):
    """The server's plot id as the prompts spell it: `p03` -> `plot 3`."""
    text = str(value).strip()
    digits = text[1:] if text[:1].lower() == "p" else text
    return f"plot {int(digits)}" if digits.isdigit() else text


def group_for_objective(objective_id):
    """The catalogue task group whose sentences ask for `objective_id`."""
    if objectives.is_scope_id(objective_id):
        group = objectives.scope_entry(objective_id).get("scope_task")
        if not group:
            raise LevelError(
                f"{objective_id} publishes no `scope_task` instruction group; "
                f"--levels needs a server that lists its scope tasks "
                f"(GET /api/v1/objectives?scope=1)")
        return group
    group = OBJECTIVE_GROUPS.get(objective_id)
    if not group:
        known = ", ".join(list(OBJECTIVE_GROUPS) + objectives.scope_ids())
        raise LevelError(f"{objective_id or 'the preset objective'} is not covered by the "
                         f"instruction catalogue; --levels knows: {known}")
    return group


def template_params(objective_id, overrides=None, catalogue=None):
    """The values the catalogue's `{placeholders}` are filled with.

    A `scope_*` task is parameterised, so its sentence has to carry the *actual*
    crop/plot/quantity - the task's own defaults merged with `--scope`, i.e.
    exactly what `resolved_scope` says the reset will set up. A legacy farm task
    has no parameters; the catalogue's `PARAMS` defaults are used as they are.
    """
    catalogue = catalogue or load_instructions()
    params = {key: str(value) for key, value in (catalogue.params or {}).items()}
    if objectives.is_scope_id(objective_id):
        for key, value in objectives.resolved_scope(objective_id, overrides).items():
            params[key] = str(value)
    for key in PLOT_KEYS:
        if key in params:
            params[key] = plot_label(params[key])
    return params


def format_prompt(template, params):
    """One catalogue template filled in, or a `LevelError` naming what is missing.

    The sentence is capitalised *after* substitution. A template may open with a
    placeholder - `"{plot_a} needs to be tilled."` - and filling it in would
    otherwise leave a lowercase sentence ("plot 3 needs to be tilled."), which is
    a typographic surface cue that separates one level from another without
    carrying any of the construct. Only the first character can change: the rest
    of the sentence is passed through exactly as the catalogue wrote it, so a
    template whose text is already a sentence ("Till {plot_a}.") is untouched.
    """
    try:
        text = template.format(**params)
    except (KeyError, IndexError) as exc:
        raise LevelError(f"catalogue template {template!r} needs {exc}, which this task "
                         f"does not provide")
    return text[:1].upper() + text[1:] if text[:1].islower() else text


def prompts_for(objective_id, overrides=None, catalogue=None):
    """`OrderedDict[level] -> [prompt, ...]` for `objective_id`, filled in."""
    catalogue = catalogue or load_instructions()
    group = group_for_objective(objective_id)
    groups = catalogue.groups(objectives.is_scope_id(objective_id))
    if group not in groups:
        raise LevelError(f"task group {group!r} is not in {catalogue.path}; it carries: "
                         f"{', '.join(groups) or '(nothing)'}")
    params = template_params(objective_id, overrides, catalogue)
    return OrderedDict((level, [format_prompt(prompt, params) for prompt in prompts])
                       for level, prompts in groups[group].items())


def _label(objective_id, level, phrasing, repeat, repeats):
    """`scope_sell_only | implicit / phrasing 2 | repeat 3/3` for the console."""
    parts = [objective_id or "preset objective"]
    if level:
        parts.append(f"{level} / phrasing {phrasing}")
    if repeats > 1:
        parts.append(f"repeat {repeat}/{repeats}")
    return " | ".join(parts)


def plan_runs(args, jobs):
    """The episodes `args` describes, in run order; `[]` (and a reason) if impossible.

    Without `--levels` this is exactly one run per job - the behaviour the harness
    has always had - so the flag can only ever add episodes, never change an
    existing single-episode run. `--repeats` only multiplies them (a single run
    keeps seed `--seed`).
    """
    repeats = max(1, int(getattr(args, "repeats", 1) or 1))
    level_spec = getattr(args, "levels", None)
    phrasing_spec = getattr(args, "phrasing", None)
    overrides = getattr(args, "scope", None)
    base_seed = int(getattr(args, "seed", 1) or 1)
    multi = len(jobs) > 1
    catalogue, wanted_levels = None, []
    if level_spec:
        try:
            catalogue = load_instructions()
            wanted_levels = resolve_levels(level_spec)
        except LevelError as exc:
            print(f"--levels: {exc}")
            return []

    runs = []
    for job_id in jobs:
        # `--levels` swaps the sentence, not the goal. A run without `--objective`
        # has no group of its own, so it is resolved to the objective the preset
        # assigns - the goal the server would have scored anyway.
        objective_id = job_id
        if level_spec and not objective_id:
            objective_id = runtime.preset_objectives.get(args.preset)
            if not objective_id:
                print(f"--levels needs an objective to phrase: pass --objective "
                      f"(the server names no default objective for preset "
                      f"{args.preset!r})")
                return []
        variants = [(None, None, None)]
        if level_spec:
            try:
                prompts = prompts_for(objective_id, overrides, catalogue)
            except LevelError as exc:
                print(f"--levels: {exc}")
                return []
            variants = []
            for level in wanted_levels:
                if level not in prompts:
                    print(f"--levels: {level!r} is not in the catalogue group of "
                          f"{objective_id} (it has: {', '.join(prompts)})")
                    return []
                try:
                    indices = resolve_phrasings(phrasing_spec, len(prompts[level]), level)
                except LevelError as exc:
                    print(f"--phrasing: {exc}")
                    return []
                for index in indices:
                    variants.append((level, index, prompts[level][index - 1]))
        for level, phrasing, task in variants:
            for repeat in range(1, repeats + 1):
                suffix = ""
                if (multi or level) and objective_id:
                    # Otherwise a level run would write two episodes to one path.
                    suffix += f"_{objective_id}"
                if level:
                    suffix += f"_{level}_p{phrasing}"
                if repeats > 1:
                    suffix += f"_r{repeat}"
                runs.append(Run(objective=objective_id, level=level, phrasing=phrasing,
                                task=task, repeat=repeat, seed=base_seed + repeat - 1,
                                suffix=suffix,
                                label=_label(objective_id, level, phrasing, repeat, repeats)))

    if len(runs) > 1:
        phrasings = sorted({run.phrasing for run in runs if run.phrasing})
        print(f"episodes planned: {len(runs)} "
              f"({len(jobs)} task(s) x {len(wanted_levels) or 1} level(s) x "
              f"{len(phrasings) or 1} phrasing(s) x {repeats} repeat(s); "
              f"repeat r runs seed --seed + r - 1)")
    return runs
