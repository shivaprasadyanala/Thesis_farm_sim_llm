'use strict';

const { pushEvent } = require('./events');
const { round, clamp01 } = require('../util');
const CROPS = require('../data/crops.json');
const scopeObjectives = require('./scope_objectives');

const { SCOPE_OBJECTIVES, ScopeObjectiveError } = scopeObjectives;


function countPlanted(world) {
  return world.plots.reduce((n, p) => n + (p.crop && !p.crop.dead ? 1 : 0), 0);
}

/**
 * A plot counts as watered when the player (or a rover) actually irrigated it
 * after planting and it is still moist enough - rain alone does not count.
 * `last_watered_tick` is -1 until the first irrigation (`sim/world.js`), so a
 * plot that was never watered can never look "watered after planting".
 */
function countWatered(world) {
  return world.plots.reduce((n, p) => {
    if (!p.crop || p.crop.dead) return n;
    if (p.soil.last_watered_tick < p.crop.planted_tick) return n;
    const def = CROPS[p.crop.type];
    return n + (p.soil.moisture >= def.optimal[0] * 0.9 ? 1 : 0);
  }, 0);
}

/**
 * Objectives are data + a predicate. `progress()` returns the numbers the HUD
 * and the agent see; `complete()` decides when the episode is won.
 *
 * `targets` is the same requirement in numbers and is what `progressFraction` -
 * and through it the v2 score - divides by. It lives next to the predicate on
 * purpose: an objective that forgot it would score 0 progress, a bug you can see,
 * whereas a table kept somewhere else would silently keep scoring.
 */
const OBJECTIVES = {
  starter_easy: {
    id: 'starter_easy',
    label: 'First harvest',
    text: 'Plant 2 crops and keep them watered.',
    deadline_day: 8,
    reward: 40,
    targets: { planted: 2, watered: 2 },
    progress(world) {
      return { planted: countPlanted(world), watered: countWatered(world) };
    },
    complete(p) {
      return p.planted >= 2 && p.watered >= 2;
    },
  },
  harvest_normal: {
    id: 'harvest_normal',
    label: 'Bring in the harvest',
    text: 'Harvest 3 crops before the end of day 10.',
    deadline_day: 10,
    reward: 60,
    targets: { harvests: 3 },
    progress(world) {
      return { harvests: world.metrics.harvests, planted: countPlanted(world) };
    },
    complete(p) {
      return p.harvests >= 3;
    },
  },
  profit_hard: {
    id: 'profit_hard',
    label: 'Turn a profit',
    text: 'Earn $150 from sales and harvest 4 crops before day 18.',
    deadline_day: 18,
    reward: 100,
    targets: { earnings: 150, harvests: 4 },
    progress(world) {
      return {
        earnings: round(world.metrics.earned, 2),
        harvests: world.metrics.harvests,
      };
    },
    complete(p) {
      return p.earnings >= 150 && p.harvests >= 4;
    },
  },
};

/**
 * Every objective the simulator can run, legacy and scope alike.
 *
 * `OBJECTIVES` stays the three legacy goals and is what `sim/index.js` exports and
 * what `catalog()` publishes, so the presets, the CLI tables and the existing
 * tests keep seeing exactly what they saw before. The scope tasks are reachable
 * only by their own `scope_*` ids, which is why merging them here cannot change
 * the meaning of an already-recorded run.
 */
const ALL_OBJECTIVES = { ...OBJECTIVES, ...SCOPE_OBJECTIVES };

/**
 * Bottleneck progress toward the objective, in [0, 1].
 *
 * `min` over the objective's own `targets`, not a mean: every objective is a
 * conjunction, so banking one arm (4 harvests but $0 earned on `profit_hard`)
 * must not buy progress in the other. `progress()` is recomputed here rather than
 * read off `world.objective.progress`, which is only refreshed at the end of a
 * tick - an action can win the goal mid-tick (`sim/actions.js`).
 *
 * `targetsFor(world)` is the scope tasks' escape hatch for a requirement that is
 * itself a task parameter (`scope_sell_only` sells `qty` kg, not a fixed 5);
 * legacy objectives publish a plain `targets` object and are unaffected.
 *
 * Returns 0, never a guessed 1, when the objective declares no targets: a missing
 * table must not look like a completed goal.
 */
function targetsOf(world, def) {
  if (typeof def.targetsFor === 'function') return def.targetsFor(world);
  return def.targets;
}

function progressFraction(world) {
  const def = world.objectiveDef || ALL_OBJECTIVES[(world.objective || {}).id];
  if (!def) return 0;
  const targets = targetsOf(world, def);
  if (!targets) return 0;
  const progress = (typeof def.progress === 'function' ? def.progress(world) : null)
    || (world.objective || {}).progress || {};
  let worst = null;
  for (const field of Object.keys(targets)) {
    const target = Number(targets[field]);
    if (!(target > 0)) continue;
    const value = Number(progress[field]);
    const share = Number.isFinite(value) ? clamp01(value / target) : 0;
    if (worst === null || share < worst) worst = share;
  }
  return worst === null ? 0 : worst;
}

/**
 * Start an objective on a freshly built world.
 *
 * A `scope_*` id is resolved against `SCOPE_OBJECTIVES` and *never* falls back:
 * an unknown scope id throws `ScopeObjectiveError` (HTTP 400 `BAD_SCOPE`) instead
 * of silently scoring `starter_easy`, because a run that reports "plant wheat in
 * plot 3" while the simulator is scoring two watered crops would look fine and be
 * worthless. Legacy ids keep their historical `starter_easy` fallback.
 *
 * `options.scope` carries the parameter overrides and `options.initial_state`
 * toggles the task's set-up world (see `scope_objectives.prepare`).
 */
function init(world, objectiveId, options = {}) {
  const requested = objectiveId === undefined || objectiveId === null ? '' : String(objectiveId).trim();
  const isScope = scopeObjectives.isScopeId(requested);
  let def;
  if (isScope) {
    def = SCOPE_OBJECTIVES[requested] || null;
    if (!def) {
      throw new ScopeObjectiveError(requested, `Unknown scope objective "${requested}".`, {
        available: Object.keys(SCOPE_OBJECTIVES),
        scope_params: scopeObjectives.SCOPE_PARAMS,
      });
    }
  } else {
    def = OBJECTIVES[requested] || OBJECTIVES.starter_easy;
  }

  world.objective = {
    id: def.id,
    label: def.label,
    text: def.text,
    deadline_day: def.deadline_day,
    reward: def.reward,
    progress: {},
    is_complete: false,
    is_failed: false,
    completed_day: null,
    // Always present so an observation has one shape for every objective; only a
    // scope task fills them (`scope` = task parameters, `expect` = ground truth).
    scope: null,
    expect: null,
  };
  world.objectiveDef = def;

  // `prepare` resolves the scope, writes the set-up world and records `expect`
  // before `progress` is read for the first time - and before the first tick.
  if (isScope) scopeObjectives.prepare(world, def, options);

  world.objective.progress = def.progress(world);
  return world.objective;
}

function update(world) {
  const objective = world.objective;
  if (!objective || objective.is_complete || objective.is_failed) return objective;
  const def = world.objectiveDef || ALL_OBJECTIVES[objective.id];

  objective.progress = def.progress(world);

  if (!objective.is_complete && def.complete(objective.progress)) {
    objective.is_complete = true;
    objective.completed_day = world.time.day;
    world.player.money = round(world.player.money + def.reward, 2);
    world.metrics.objective_completed += 1;
    pushEvent(world, 'objective_complete', `Objective complete: ${def.label} (+$${def.reward}).`, {
      objective: def.id,
    });
    return objective;
  }

  if (!objective.is_failed && world.time.day > def.deadline_day) {
    objective.is_failed = true;
    pushEvent(world, 'objective_failed', `Objective failed: ${def.label}.`, {
      objective: def.id,
    });
  }
  return objective;
}

/**
 * Public description of every *legacy* objective, for the API and the agent
 * prompts.
 *
 * The catalogue is the single source of truth for which ids a reset may select,
 * so no client has to hard-code `starter_easy`/`harvest_normal`/`profit_hard`.
 * Scope tasks are published separately (`scopeCatalog`) so this list - and every
 * client that treats it as "the three farm goals" - keeps its meaning.
 */
function catalog() {
  return Object.values(OBJECTIVES).map((def) => ({
    id: def.id,
    label: def.label,
    text: def.text,
    deadline_day: def.deadline_day,
    reward: def.reward,
  }));
}

/**
 * Public description of the `scope_*` tasks: id, prose, the instruction-catalogue
 * group it answers (`scope_task`), the parameters a reset may override, their
 * defaults and the measured requirement.
 *
 * Published because the Python harness drives the tasks by id and would otherwise
 * have to keep a second copy of the naming; `text` here is the description at
 * default parameters, while the text of a running episode is on
 * `state.objective.text`, which carries the resolved parameters.
 */
function scopeCatalog() {
  return Object.values(SCOPE_OBJECTIVES).map((def) => ({
    id: def.id,
    label: def.label,
    text: def.describe(scopeObjectives.defaultScopeFor(def)),
    scope_task: def.scope_task,
    kind: 'scope',
    deadline_day: def.deadline_day,
    reward: def.reward,
    targets: typeof def.targetsFor === 'function' ? null : def.targets,
    params: scopeObjectives.SCOPE_PARAMS,
    defaults: scopeObjectives.defaultScopeFor(def),
  }));
}

module.exports = {
  OBJECTIVES,
  SCOPE_OBJECTIVES,
  ALL_OBJECTIVES,
  init,
  update,
  catalog,
  scopeCatalog,
  countPlanted,
  countWatered,
  progressFraction,
};
