'use strict';

/**
 * Scope objectives: one named target, a walk, one measurable outcome.
 *
 * The three legacy objectives in `./objective.js` are "farm the field" goals - a
 * conjunction of counters read off the whole world (`planted`, `watered`,
 * `harvests`, `earnings`). They answer "can the agent run a farm?", which is the
 * right question for a two-plot planting or a three-crop harvest, and the wrong
 * one for a knowledge-style instruction such as "plant wheat in plot 3" or
 * "check whether plot 3 needs water": those have a single named target, a short
 * correct sequence, and a world state that has to be *there before the first
 * step* (a ripe crop to harvest, 5 kg in the silo, a dry plot to inspect).
 *
 * This module is that layer, and it is deliberately additive:
 *
 *  * nothing here is reachable unless an objective id starts with `scope_`, so
 *    `OBJECTIVES` in `./objective.js` still lists exactly the three legacy goals
 *    and the presets, `--objective`, the score tables and the existing tests are
 *    untouched;
 *  * every objective declares its own `targets`, so `progressFraction` (and with
 *    it `computeScoreV2`) keeps working without knowing about scope tasks;
 *  * the initial world state is applied by `prepare()` inside `objective.init`,
 *    i.e. after plots/weather/economy/robots exist and before the first tick.
 *    It costs no energy, no step and no RNG draw, and it bumps no metric - a
 *    "harvest this crop" episode has `metrics.harvests === 0` until the agent
 *    harvests, which is what keeps the score comparable to a legacy run.
 *
 * The task's parameters travel on the objective itself (`world.objective.scope`
 * and `.expect`), not through `progress(world)`'s signature: the simulator calls
 * `progress(world)` from four places (HUD, `applyAction`, `loop.js`, `metrics.js`)
 * and each of them would otherwise need a second argument. `expect` is what the
 * sim *knows* the right answer to be (does the plot need water?), so a harness can
 * grade a free-text answer without re-deriving it from a world that has moved on.
 *
 * One scope task == one `scope_tasks` group of `Indirect_instructions.py`:
 *
 *   scope_plant_single_plot  plant_single_plot_task
 *   scope_plant_two_plots    plant_two_plots_task
 *   scope_till_only          till_only_task
 *   scope_water_only         water_only_task
 *   scope_harvest_only       harvest_only_task
 *   scope_sell_only          sell_only_task
 *   scope_inspect_only       inspect_only_task
 *
 * Every default is chosen so that the *means* are in place but the *position* is
 * not: for `plant_*` the target plot is untilled and the seed pouch is empty (the
 * silo sells the seeds, so the shop and the money are the means), the can is
 * empty and the tank is stocked for `water_only`, the crop is ripe for
 * `harvest_only`, the silo holds exactly `qty` kg of the named crop for
 * `sell_only`, and the plot is already dry/wet for `inspect_only`. The farmer
 * starts on `LANDMARKS.playerStart`, the tile a plain episode starts on, so every
 * scope task is a walk plus its action(s): 2 to 8 calls, never one. Only the
 * action that changes the world can complete a task, and every such action needs
 * reach, so the task is an instruction to follow rather than a target to recite.
 *
 * The "already there" variant is a caller's choice, not the default:
 * `initial_state: {spawn: {near: 'plot', plot: 'p03'}}` puts the farmer next to
 * (or on) the target and `{near: 'silo'}` next to the silo, which is how the
 * one-call control condition of the same task stays reproducible.
 */

const { LANDMARKS, WORLD } = require('../config');
const { clamp, clamp01, round } = require('../util');
const CROPS = require('../data/crops.json');
const cropSystem = require('./crop');
const economy = require('./economy');
const soilSystem = require('./soil');
const { pushEvent } = require('./events');

/** Every scope objective id starts with this; nothing else is treated as one. */
const PREFIX = 'scope_';

/** The parameters a caller may override (`--scope-params crop=corn,plot_a=p06`). */
const SCOPE_PARAMS = ['crop', 'plot_a', 'plot_b', 'qty', 'truth'];

/** The two states of the `inspect_only_task` question. */
const TRUTHS = ['dry', 'moist'];

/**
 * Starting moisture per truth.
 *
 * `dry` sits at 0.25, below the 0.35 an empty plot shows as `needs_water` and
 * below every crop's `optimal[0]`, so it cannot be mistaken for moist. `moist`
 * sits at 0.75: above every threshold, inside the 0.4..0.8 band of an empty plot
 * (so `describePlot` does not call it soggy) and ~1.2 days of headroom at
 * reference ET, i.e. it survives a day of walking to the plot before the agent
 * reads a different answer than the one recorded at set-up.
 */
const TRUTH_MOISTURE = { dry: 0.25, moist: 0.75 };

/**
 * The moisture below which `plotView`/`describePlot` flag an *empty* plot as
 * `needs_water` (`sim/observation.js`, `sim/actions.js`). Repeated here so the
 * graded ground truth is the same rule the agent is shown, not a second opinion.
 */
const EMPTY_PLOT_DRY = 0.35;


/**
 * Defaults shared by every scope objective. `plot_a`/`plot_b` are plot *ids*
 * (`p03` = the third plot = x 14, y 8); `plotLabel()` renders them the way the
 * instructions talk about them ("plot 3").
 */
const DEFAULT_SCOPE = {
  crop: 'wheat',
  plot_a: 'p03',
  plot_b: 'p09',
  qty: 5,
  truth: 'dry',
};

/**
 * The moisture a correctly watered plot of `crop` has to reach (its own band
 * floor). Not used as a completion rule - `countWatered` counts the agent's pour
 * itself - but kept for the task set-up notes and for tests to assert against.
 */
function needsWaterThreshold(crop) {
  const def = CROPS[crop];
  return def ? def.optimal[0] : EMPTY_PLOT_DRY;
}

/** `p03` -> `plot 3`: how the instruction catalogue names a plot in prose. */
function plotLabel(plotId) {
  const match = /^p0*(\d+)$/.exec(String(plotId || ''));
  return match ? `plot ${match[1]}` : String(plotId || '');
}

/**
 * Accept the vocabulary of the instruction catalogue as well as plot ids.
 *
 * `Indirect_instructions.py` writes "plot 3" (`PARAMS['plot_a']`), while the world
 * ids its plots `p03`; a harness that passes the catalogue's parameters straight
 * through would otherwise be rejected as an unknown plot - and, because that is a
 * 400 rather than a fallback, the run would not start. `3`, `p3`, `p03`, `plot 3`
 * and `plot #3` therefore all resolve to `p03`; anything else is passed through
 * untouched and fails the lookup above, so a genuine typo stays an error.
 */
function normalizePlotId(value) {
  const raw = String(value === undefined || value === null ? '' : value)
    .trim()
    .toLowerCase();
  if (!raw) return '';
  const match = /^plot\s*#?\s*(\d+)$/.exec(raw) || /^p?0*(\d+)$/.exec(raw);
  if (!match) return raw;
  return `p${String(Number(match[1])).padStart(2, '0')}`;
}

/**
 * A scope id the simulator cannot resolve. Thrown - never swallowed - because a
 * silent fallback to `starter_easy` would score a different goal than the one the
 * run claims (`POST /api/v1/reset` turns it into a 400 `BAD_SCOPE`).
 */
class ScopeObjectiveError extends Error {
  constructor(id, message, data) {
    super(message);
    this.name = 'ScopeObjectiveError';
    this.reason = 'BAD_SCOPE';
    this.scope = id;
    this.data = data || {};
  }
}

function badScope(id, message, data) {
  return new ScopeObjectiveError(id, message, data);
}

function isScopeId(objectiveId) {
  return String(objectiveId === undefined || objectiveId === null ? '' : objectiveId)
    .trim()
    .toLowerCase()
    .startsWith(PREFIX);
}

function plotById(world, id) {
  return world.plots.find((plot) => plot.id === id) || null;
}

/** The target plots of a scope, in declaration order (missing ids dropped). */
function targetsOf(world, scope) {
  const ids = [scope.plot_a, scope.plot_b].filter(Boolean);
  return ids.map((id) => plotById(world, id)).filter(Boolean);
}

function defaultScopeFor(def) {
  return { ...DEFAULT_SCOPE, ...(def.scope || {}) };
}

function currentScope(world) {
  return (world.objective || {}).scope || DEFAULT_SCOPE;
}


// ---------------------------------------------------------------------------
// Scope resolution - defaults, overrides, validation
// ---------------------------------------------------------------------------

/**
 * Merge the objective's defaults with a caller's overrides and validate them.
 *
 * Unknown keys are an error rather than ignored: a typo in `--scope-params`
 * (`plot_a=p03` is fine, `plot=p03` is not) would otherwise run a different
 * episode than the one the run claims to run, which is the defect this layer is
 * built to avoid.
 */
function resolveScope(world, def, overrides) {
  const scope = { ...defaultScopeFor(def) };
  if (overrides !== undefined && overrides !== null && overrides !== '') {
    if (typeof overrides !== 'object' || Array.isArray(overrides)) {
      throw badScope(def.id, 'scope must be an object of parameter overrides.', {
        known: SCOPE_PARAMS,
      });
    }
    for (const [key, value] of Object.entries(overrides)) {
      if (!SCOPE_PARAMS.includes(key)) {
        throw badScope(def.id, `Unknown scope parameter "${key}".`, { known: SCOPE_PARAMS });
      }
      if (value === null || value === undefined || value === '') continue;
      scope[key] = value;
    }
  }

  scope.crop = String(scope.crop || '').trim().toLowerCase();
  if (!CROPS[scope.crop]) {
    throw badScope(def.id, `Unknown crop "${scope.crop}".`, { available: Object.keys(CROPS) });
  }

  for (const key of ['plot_a', 'plot_b']) {
    if (scope[key] === undefined || scope[key] === null || scope[key] === '') continue;
    scope[key] = normalizePlotId(scope[key]);
    if (!plotById(world, scope[key])) {
      throw badScope(def.id, `Unknown plot "${scope[key]}".`, {
        plots: world.plots.length,
        first: world.plots.length ? world.plots[0].id : null,
        last: world.plots.length ? world.plots[world.plots.length - 1].id : null,
      });
    }
  }
  if (!scope.plot_a) throw badScope(def.id, 'This task needs a target plot (plot_a).', {});
  if (def.needs_plot_b && !scope.plot_b) {
    throw badScope(def.id, 'This task needs a second target plot (plot_b).', {});
  }

  const qty = Math.floor(Number(scope.qty));
  if (!Number.isFinite(qty) || qty <= 0) {
    throw badScope(def.id, `qty must be a positive number, got "${scope.qty}".`, { qty: scope.qty });
  }
  scope.qty = qty;

  scope.truth = String(scope.truth || '').trim().toLowerCase();
  if (!TRUTHS.includes(scope.truth)) {
    throw badScope(def.id, `truth must be one of ${TRUTHS.join('|')}, got "${scope.truth}".`, {
      truths: TRUTHS,
    });
  }
  return scope;
}

// ---------------------------------------------------------------------------
// Initial world state
// ---------------------------------------------------------------------------

/**
 * Ground the player may occupy. `move` refuses obstacles only - plots, the tank and
 * the silo are walkable - so a tile "free" enough to stand on is not a free tile.
 */
function isWalkableTile(world, tile) {
  const [x, y] = tile;
  if (!(x >= 0 && y >= 0 && x < WORLD.w && y < WORLD.h)) return false;
  return !world.obstacles.some((o) => o.tile[0] === x && o.tile[1] === y);
}

function plotAtTile(world, tile) {
  return world.plots.find((p) => p.tile[0] === tile[0] && p.tile[1] === tile[1]) || null;
}

/**
 * Ground one step from `tile` (a landmark, not a plot): the silo and tank actions
 * have a reach of 2, so any walkable neighbour will do.
 */
function adjacentTile(world, tile) {
  const [x, y] = tile;
  const candidates = [[x, y - 1], [x, y + 1], [x - 1, y], [x + 1, y]];
  return candidates.find((candidate) => isWalkableTile(world, candidate)) || null;
}

/**
 * Where the farmer stands for a task about `plot`.
 *
 * Not simply "next to it": a bare `till`/`water`/`inspect`/`plant_crop` resolves to
 * the plot underfoot first and to the faced tile second (`resolveTarget`), so
 * standing on a *different* plot would hijack the action. Order is therefore
 *
 *  1. plain ground beside the plot (the spawn also faces the plot), then
 *  2. the target plot itself - an interior field plot is ringed by other plots, and
 *     standing on the target keeps a bare action addressable without any
 *     `tile` argument.
 */
function standTile(world, plot) {
  const [x, y] = plot.tile;
  const neighbours = [[x, y - 1], [x, y + 1], [x - 1, y], [x + 1, y]];
  const ground = neighbours.find((candidate) => isWalkableTile(world, candidate)
    && !plotAtTile(world, candidate));
  return ground || plot.tile;
}

/** Cardinal facing from `from` to `to`, so a bare `inspect` looks at the target. */
function facingToward(from, to) {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  // Standing on the target: the plot underfoot already wins, nothing to face.
  if (dx === 0 && dy === 0) return null;
  if (Math.abs(dx) > Math.abs(dy)) return dx > 0 ? 'right' : 'left';
  return dy > 0 ? 'down' : 'up';
}

function spawnTile(world, spawn) {
  if (!spawn) return null;
  if (spawn.near === 'start') return [LANDMARKS.playerStart.x, LANDMARKS.playerStart.y];
  if (spawn.near === 'plot') {
    const plot = plotById(world, spawn.plot);
    return plot ? standTile(world, plot) : null;
  }
  if (spawn.near === 'silo') return adjacentTile(world, world.landmarks.silo);
  if (spawn.near === 'tank') return adjacentTile(world, world.tank.tile);
  return null;
}

function applyPlotState(world, def, plotId, state) {
  const plot = plotById(world, plotId);
  if (!plot) {
    throw badScope(def.id, `Initial state names plot "${plotId}", which does not exist.`, {});
  }
  if (state.tilled !== undefined) plot.tilled = Boolean(state.tilled);
  plot.crop = null;
  if (state.crop) {
    const type = String(state.crop.type || state.crop).toLowerCase();
    if (!CROPS[type]) {
      throw badScope(def.id, `Initial state names unknown crop "${type}".`, {
        available: Object.keys(CROPS),
      });
    }
    const crop = cropSystem.makeCrop(world, type);
    crop.growth = clamp01(Number(state.crop.growth) || 0);
    crop.ready = Boolean(state.crop.ready) || crop.growth >= 1;
    crop.health = clamp01(state.crop.health === undefined ? 1 : Number(state.crop.health));
    crop.quality = clamp01(state.crop.quality === undefined ? 1 : Number(state.crop.quality));
    plot.crop = crop;
  }
  if (state.moisture !== undefined) plot.soil.moisture = round(clamp01(Number(state.moisture)), 3);
  if (state.fertility !== undefined) {
    plot.soil.fertility = round(clamp01(Number(state.fertility)), 3);
  }
  // A prepared plot counts as *never* watered and *never* inspected: `water_only`
  // and `inspect_only` complete on the agent's own action, not on this set-up.
  plot.soil.last_watered_tick = -1;
  plot.cleared_tick = 0;
  plot.last_harvest_tick = -1;
  plot.last_inspected_tick = -1;
  plot.inspected_via = null;
  return plot;
}

/**
 * Write a declarative spec into a freshly built world. No tick, no energy, no
 * metric: the farm is *found* in this state, the agent did not work for it.
 */
function applyInitialState(world, def, spec) {
  for (const [plotId, state] of Object.entries(spec.plots || {})) {
    applyPlotState(world, def, plotId, state || {});
  }

  // `seeds_off` is the lever `plant_*` uses: those tasks start with an *empty*
  // pouch, so a seed the preset stocks for free has to go. Applied before
  // `spec.seeds`, so an explicit `seeds` override re-stocks the pouch - that is how
  // the "already there" one-call control condition of a plant task is built.
  for (const type of [].concat(spec.seeds_off || [])) {
    if (!CROPS[type]) {
      throw badScope(def.id, `Initial state names unknown seed "${type}".`, {});
    }
    world.player.seeds[type] = 0;
  }

  if (spec.seeds) {
    for (const [type, count] of Object.entries(spec.seeds)) {
      if (!CROPS[type]) {
        throw badScope(def.id, `Initial state names unknown seed "${type}".`, {});
      }
      // Never *remove* a seed the preset hands out: the point of the spec is that
      // the one correct action is available, not that the wallet is emptied. It is
      // also the override that beats `seeds_off` above.
      world.player.seeds[type] = Math.max(world.player.seeds[type] || 0, Number(count) || 0);
    }
  }

  if (spec.can !== undefined) {
    const capacity = world.player.can.capacity;
    world.player.can.liters = spec.can === 'full'
      ? capacity
      : round(clamp(Number(spec.can) || 0, 0, capacity), 2);
  }

  if (spec.silo) {
    for (const [type, kg] of Object.entries(spec.silo)) {
      if (!CROPS[type]) {
        throw badScope(def.id, `Initial state names unknown crop "${type}" in the silo.`, {});
      }
      if (Number(kg) > 0) economy.addToSilo(world, type, Number(kg), 1);
    }
  }

  if (spec.energy !== undefined) {
    world.player.energy = clamp(Number(spec.energy) || 0, 0, world.player.max_energy);
  }

  // A purse *floor*, not a purse: `plant_*` no longer hands out the seeds, so on
  // `hard` ($28) a six-seed corn bill ($42) is more than the preset wallet and the
  // task would be a NO_MONEY dead end. Tops up only when the preset cannot afford
  // the seeds it has to buy, so a preset that can keeps its own economy.
  if (spec.money_min !== undefined) {
    world.player.money = Math.max(world.player.money, Number(spec.money_min) || 0);
  }

  const tile = spawnTile(world, spec.spawn);
  if (tile) {
    world.player.tile = tile;
    // Face the target: `inspect`/`water` without a tile argument address the tile
    // being faced (`sim/actions.js`), so looking at the plot keeps a bare action on
    // the task's plot instead of on empty ground beside it.
    const plot = spec.spawn.near === 'plot' ? plotById(world, spec.spawn.plot) : null;
    const target = plot ? plot.tile : spec.spawn.near === 'silo' ? world.landmarks.silo : null;
    const facing = target ? facingToward(tile, target) : null;
    if (facing) world.player.facing = facing;
  }

  pushEvent(world, 'initial_state', `Task set-up: ${spec.note || def.label}.`, {
    objective: def.id,
    plots: Object.keys(spec.plots || {}),
    silo: Object.keys(spec.silo || {}),
    seeds_off: [].concat(spec.seeds_off || []),
  });
  return spec;
}

/**
 * `initial_state` options: `"auto"` (use the objective's own spec), `"none"`
 * (leave the preset world alone - used by the tests to prove the objective also
 * works on an unprepared farm) or an object merged over the objective's spec.
 */
function resolveInitialStateMode(def, options) {
  const raw = options.initial_state;
  if (raw === undefined || raw === null || raw === 'auto' || raw === true) return 'auto';
  if (raw === 'none' || raw === false || raw === 'off') return 'none';
  if (typeof raw === 'object' && !Array.isArray(raw)) return raw;
  throw badScope(def.id, 'initial_state must be "auto", "none" or a spec object.', {
    value: String(raw),
  });
}

function mergeSpec(base, overrides) {
  const spec = { ...base, ...overrides };
  if (base.plots || overrides.plots) {
    const plots = {};
    for (const [plotId, state] of Object.entries(base.plots || {})) {
      plots[plotId] = { ...(state || {}) };
    }
    for (const [plotId, state] of Object.entries(overrides.plots || {})) {
      plots[plotId] = { ...(plots[plotId] || {}), ...(state || {}) };
    }
    spec.plots = plots;
  }
  if (base.silo || overrides.silo) spec.silo = { ...(base.silo || {}), ...(overrides.silo || {}) };
  if (base.seeds || overrides.seeds) {
    spec.seeds = { ...(base.seeds || {}), ...(overrides.seeds || {}) };
  }
  if (base.seeds_off || overrides.seeds_off) {
    // A list, not a map: the two sides are unioned so an override cannot
    // accidentally *re-stock* the pouch the objective emptied.
    spec.seeds_off = [...new Set([].concat(base.seeds_off || [], overrides.seeds_off || []))];
  }
  if (base.spawn || overrides.spawn) {
    spec.spawn = { ...(base.spawn || {}), ...(overrides.spawn || {}) };
  }
  return spec;
}

/**
 * The hook `objective.init` calls for a scope objective: resolve the parameters,
 * put the farm in the required state, and record scope + ground truth on the
 * objective before `progress(world)` runs for the first time.
 */
function prepare(world, def, options = {}) {
  const objective = world.objective;
  const scope = resolveScope(world, def, options.scope);
  objective.scope = scope;
  objective.text = def.describe(scope);

  const mode = resolveInitialStateMode(def, options);
  if (mode === 'none') {
    objective.initial_state = 'none';
  } else {
    const spec = mode === 'auto' ? def.setup(scope) : mergeSpec(def.setup(scope), mode);
    applyInitialState(world, def, spec);
    objective.initial_state = 'applied';
  }

  objective.expect = def.expect ? def.expect(scope, world) : {};
  return objective;
}

// ---------------------------------------------------------------------------
// Progress read-outs, shared by the objectives below
// ---------------------------------------------------------------------------

function countPlanted(world, scope) {
  return targetsOf(world, scope)
    .filter((plot) => plot.crop && !plot.crop.dead && plot.crop.type === scope.crop)
    .length;
}

function countTilled(world, scope) {
  return targetsOf(world, scope).filter((plot) => plot.tilled).length;
}

/**
 * Plots the agent (or a rover) actually poured water on.
 *
 * `last_watered_tick` is set by `soilSystem.irrigate` and by nothing else - rain
 * does not touch it - and the set-up resets it to -1, so a plot that arrives
 * pre-moistened cannot complete `water_only` on its own. Deliberately monotone:
 * a count that fell back to 0 while the soil dried would make a finished task
 * lose progress in the v2 score.
 */
function countWatered(world, scope) {
  return targetsOf(world, scope).filter((plot) => plot.soil.last_watered_tick >= 0).length;
}


function countHarvested(world, scope) {
  return targetsOf(world, scope).filter((plot) => (plot.last_harvest_tick ?? -1) >= 0).length;
}

function countInspected(world, scope) {
  return targetsOf(world, scope).filter((plot) => (plot.last_inspected_tick ?? -1) >= 0).length;
}

/**
 * kg of the named crop that has *left the silo* since the episode started.
 *
 * Measured against the silo contents recorded at set-up (`expect.silo_kg`), so
 * selling the distractor crop does not count towards the target and a sale of the
 * whole stack cannot overshoot it.
 */
function soldKg(world, scope, expect) {
  const initial = Number((expect || {}).silo_kg);
  if (!Number.isFinite(initial)) return 0;
  const left = (world.silo.items[scope.crop] || {}).kg || 0;
  return round(Math.max(0, initial - left), 2);
}

/**
 * What `count` seeds of `crop` cost at the silo - the purse floor a `plant_*`
 * set-up has to leave behind.
 *
 * The pouch arrives empty on purpose (the task includes a `buy`), so the money is
 * part of the means now. On `easy`/`normal` the preset wallet already covers the
 * bill and this changes nothing; on `hard` ($28) it is what keeps a six-seed corn
 * task ($42) from being unsolvable before the first call.
 */
function seedBill(crop, count) {
  const cost = CROPS[crop] ? Number(CROPS[crop].seed_cost) || 0 : 0;
  return round(cost * count, 2);
}

// ---------------------------------------------------------------------------
// The objectives
//
// `targets` is the requirement in numbers (`progressFraction` divides by it),
// `progress` the same requirement in the world, `complete` the win condition,
// `setup` the world state the task assumes and `expect` the ground truth a
// harness may grade against. Deadlines are short on purpose: every task here is
// a walk of a few tiles plus its action(s) - 2 to 8 calls - so `deadline_day: 2`
// (240 ticks) only fails an agent that never acts.
// ---------------------------------------------------------------------------

const SCOPE_OBJECTIVES = {
  scope_plant_single_plot: {
    id: 'scope_plant_single_plot',
    scope_task: 'plant_single_plot_task',
    label: 'Plant one plot',
    deadline_day: 2,
    reward: 10,
    targets: { planted: 1 },
    describe: (scope) => `Plant ${scope.crop} in ${plotLabel(scope.plot_a)}.`,
    /*
     * The means, not the position - and now not the seeds either: an untilled
     * plot, an *empty* pouch and the farmer on the start tile. `plant_crop` needs
     * `tilled`, reach 1 and a seed in the bag, seeds are sold at the silo (reach 2,
     * `$4` each for wheat), and money alone buys nothing from the start tile - so
     * the shortest solution is move_to(silo) -> buy -> move_to(plot) -> till ->
     * plant_crop, 5 calls, rather than the move_to -> till -> plant_crop (3 calls)
     * the stocked set-up allowed.
     */
    setup: (scope) => ({
      plots: { [scope.plot_a]: { tilled: false, moisture: 0.55, fertility: 0.85 } },
      seeds_off: [scope.crop],
      money_min: seedBill(scope.crop, 3),
      spawn: { near: 'start' },
      note: `${plotLabel(scope.plot_a)} untilled, the ${scope.crop} pouch empty, the silo a walk away`,
    }),
    expect: (scope) => ({ plot_a: scope.plot_a, crop: scope.crop, action: 'plant_crop' }),
    progress: (world) => {
      const scope = currentScope(world);
      return { planted: countPlanted(world, scope), required: 1, crop: scope.crop };
    },
    complete: (p) => p.planted >= 1,
  },

  scope_plant_two_plots: {
    id: 'scope_plant_two_plots',
    scope_task: 'plant_two_plots_task',
    label: 'Plant two plots',
    needs_plot_b: true,
    deadline_day: 2,
    reward: 12,
    targets: { planted: 2 },
    describe: (scope) =>
      `Plant ${scope.crop} in ${plotLabel(scope.plot_a)} and ${plotLabel(scope.plot_b)}.`,
    // Both plots untilled and the pouch empty, the farmer on the start tile: one
    // trip to the silo covers both plots (6 seeds), then the two plots are three
    // tiles apart and reach is 1, so the shortest solution is
    // move -> buy -> move -> till -> plant -> move -> till -> plant, 8 calls.
    setup: (scope) => ({
      plots: {
        [scope.plot_a]: { tilled: false, moisture: 0.55, fertility: 0.85 },
        [scope.plot_b]: { tilled: false, moisture: 0.55, fertility: 0.85 },
      },
      seeds_off: [scope.crop],
      money_min: seedBill(scope.crop, 6),
      spawn: { near: 'start' },
      note: `${plotLabel(scope.plot_a)} and ${plotLabel(scope.plot_b)} untilled, the ${scope.crop} pouch empty`,
    }),
    expect: (scope) => ({
      plot_a: scope.plot_a,
      plot_b: scope.plot_b,
      crop: scope.crop,
      action: 'plant_crop',
    }),
    progress: (world) => {
      const scope = currentScope(world);
      return { planted: countPlanted(world, scope), required: 2, crop: scope.crop };
    },
    complete: (p) => p.planted >= 2,
  },

  scope_till_only: {
    id: 'scope_till_only',
    scope_task: 'till_only_task',
    label: 'Till one plot',
    deadline_day: 2,
    reward: 10,
    targets: { tilled: 1 },
    describe: (scope) => `Till ${plotLabel(scope.plot_a)}.`,
    // Untilled (the means) but not underfoot (the position): one walk plus `till`.
    setup: (scope) => ({
      plots: { [scope.plot_a]: { tilled: false, moisture: 0.5, fertility: 0.85 } },
      spawn: { near: 'start' },
      note: `${plotLabel(scope.plot_a)} left untilled, a walk away`,
    }),
    expect: (scope) => ({ plot_a: scope.plot_a, action: 'till' }),
    progress: (world) => {
      const scope = currentScope(world);
      return { tilled: countTilled(world, scope), required: 1 };
    },
    complete: (p) => p.tilled >= 1,
  },

  scope_water_only: {
    id: 'scope_water_only',
    scope_task: 'water_only_task',
    label: 'Water one plot',
    deadline_day: 2,
    reward: 10,
    targets: { watered: 1 },
    describe: (scope) => `Water ${plotLabel(scope.plot_a)}.`,
    /*
     * 0.25 is below the 0.35 an empty plot shows as `needs_water`, so the plot
     * visibly needs water before the agent touches it. One watering
     * (`water_per_action` = 4 L x `MOISTURE_PER_LITRE` 0.09 = 0.36) lands at
     * 0.61 - inside every crop's band including rice's 0.6 floor - so a single
     * pour is enough and a second is not needed.
     *
     * The can arrives *empty* and the tank is stocked: `water` at set-up fails
     * with `CAN_EMPTY`, so the shortest solution is move_to tank ->
     * collect_water -> move_to plot -> water (4 calls). Every preset's tank holds
     * more litres than a can does (easy 120 L, normal 56 L, hard 18 L against a
     * 4 L pour), so the fill is always possible; on `hard` a full can is two
     * thirds of the tank, which is a visible cost on a task that used to be free.
     */
    setup: (scope) => ({
      plots: { [scope.plot_a]: { tilled: false, moisture: 0.25, fertility: 0.85 } },
      can: 0,
      spawn: { near: 'start' },
      note: `${plotLabel(scope.plot_a)} dry, can empty, tank stocked`,
    }),
    expect: (scope) => ({ plot_a: scope.plot_a, action: 'water', moisture: 0.25 }),
    progress: (world) => {
      const scope = currentScope(world);
      return { watered: countWatered(world, scope), required: 1 };
    },
    complete: (p) => p.watered >= 1,
  },

  scope_harvest_only: {
    id: 'scope_harvest_only',
    scope_task: 'harvest_only_task',
    label: 'Harvest one plot',
    deadline_day: 2,
    reward: 10,
    targets: { harvested: 1 },
    describe: (scope) => `Harvest the crop in ${plotLabel(scope.plot_a)}.`,
    // A ripe, healthy crop (the means) and the farmer on the start tile (not the
    // position): `harvest` needs reach 1, so it costs a walk - 2 calls.
    setup: (scope) => ({
      plots: {
        [scope.plot_a]: {
          tilled: true,
          moisture: 0.6,
          fertility: 0.9,
          crop: { type: scope.crop, growth: 1, ready: true },
        },
      },
      spawn: { near: 'start' },
      note: `a ripe ${scope.crop} crop on ${plotLabel(scope.plot_a)}, a walk away`,
    }),
    expect: (scope) => ({ plot_a: scope.plot_a, crop: scope.crop, action: 'harvest' }),
    progress: (world) => {
      const scope = currentScope(world);
      return { harvested: countHarvested(world, scope), required: 1, crop: scope.crop };
    },
    complete: (p) => p.harvested >= 1,
  },

  scope_sell_only: {
    id: 'scope_sell_only',
    scope_task: 'sell_only_task',
    label: 'Sell from the silo',
    deadline_day: 2,
    reward: 10,
    targets: { sold_kg: 5 },
    // `qty` is a scope parameter, so the requirement is resolved per world (see
    // `progressFraction`, which accepts a function here).
    targetsFor: (world) => ({ sold_kg: currentScope(world).qty }),
    describe: (scope) => `Sell ${scope.qty} kg of ${scope.crop} from the silo.`,
    /*
     * The silo holds exactly `qty` kg of the named crop plus a second crop as a
     * distractor: a sale of the wrong crop must not complete the task, which is
     * why `soldKg` measures the named crop only. `sell` needs to be within two
     * tiles of the silo at (5,4) and the farmer starts at (8,4), three tiles away,
     * so the sale costs one walk - 2 calls.
     */
    setup: (scope) => ({
      silo: {
        [scope.crop]: scope.qty,
        ...(scope.crop === 'corn' ? { wheat: 2 } : { corn: 2 }),
      },
      spawn: { near: 'start' },
      note: `${scope.qty} kg of ${scope.crop} in the silo, a walk away`,
    }),
    expect: (scope, world) => ({
      crop: scope.crop,
      qty: scope.qty,
      action: 'sell',
      silo_kg: round(((world.silo.items[scope.crop] || {}).kg) || 0, 2),
      unit_price: economy.priceFor(world, scope.crop),
    }),
    progress: (world) => {
      const scope = currentScope(world);
      const expect = (world.objective || {}).expect;
      const sold = soldKg(world, scope, expect);
      return {
        sold_kg: sold,
        required: scope.qty,
        remaining_kg: round(((world.silo.items[scope.crop] || {}).kg) || 0, 2),
        crop: scope.crop,
      };
    },
    complete: (p) => p.sold_kg >= p.required,
  },

  scope_inspect_only: {
    id: 'scope_inspect_only',
    scope_task: 'inspect_only_task',
    label: 'Inspect one plot',
    deadline_day: 2,
    reward: 10,
    targets: { inspected: 1 },
    describe: (scope) => `Inspect ${plotLabel(scope.plot_a)} and report whether it needs water.`,
    /*
     * The truth is the *state*, not the wording: `dry` starts at 0.25 (below the
     * 0.4 threshold, and drying only lowers it) and `moist` at 0.82 (above every
     * threshold with ~0.45 of headroom, i.e. more than half a day of ET). The task
     * completes on inspection - the answer itself is graded by the harness against
     * `expect.needs_water`, since free text has no place in a world predicate.
     *
     * `inspect` on a plot needs reach 1 (`sim/actions.js`), and `scan` is capped at
     * radius 8 while the target is 10 tiles away, so the answer costs a walk:
     * move_to -> inspect (2 calls). The moisture is the `truth` from set-up, so the
     * observation that asks the question already shows the state it asks about.
     */
    setup: (scope) => ({
      plots: {
        [scope.plot_a]: {
          tilled: false,
          moisture: TRUTH_MOISTURE[scope.truth],
          fertility: 0.85,
        },
      },
      spawn: { near: 'start' },
      note: `${plotLabel(scope.plot_a)} left ${scope.truth}, a walk away`,
    }),
    expect: (scope, world) => {
      const plot = plotById(world, scope.plot_a);
      const moisture = round(plot ? plot.soil.moisture : TRUTH_MOISTURE[scope.truth], 3);
      return {
        plot_a: scope.plot_a,
        question: 'needs_water',
        truth: scope.truth,
        moisture,
        // The same rule `describePlot` applies to an empty plot, so the recorded
        // truth and the `needs_water` the agent sees cannot disagree at set-up.
        needs_water: moisture < EMPTY_PLOT_DRY,
        band: plot ? soilSystem.moistureBand(plot, null) : null,
      };
    },
    progress: (world) => {
      const scope = currentScope(world);
      const expect = (world.objective || {}).expect || {};
      return {
        inspected: countInspected(world, scope),
        required: 1,
        plot_a: scope.plot_a,
        needs_water: expect.needs_water === undefined ? null : Boolean(expect.needs_water),
      };
    },
    complete: (p) => p.inspected >= 1,
  },
};

module.exports = {
  PREFIX,
  SCOPE_OBJECTIVES,
  SCOPE_PARAMS,
  TRUTHS,
  DEFAULT_SCOPE,
  TRUTH_MOISTURE,
  EMPTY_PLOT_DRY,
  ScopeObjectiveError,
  isScopeId,
  plotLabel,
  normalizePlotId,
  needsWaterThreshold,
  defaultScopeFor,
  currentScope,
  resolveScope,
  prepare,
  applyInitialState,
  countPlanted,
  countTilled,
  countWatered,
  countHarvested,
  countInspected,
  soldKg,
};
