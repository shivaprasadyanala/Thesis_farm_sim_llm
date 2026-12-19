'use strict';

const { pushEvent } = require('./events');
const { round, clamp01 } = require('../util');
const CROPS = require('../data/crops.json');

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
 * Plots whose live crop a rover irrigated (`sim/systems/robots.js` sets the flag
 * on the crop it waters). A rover only ever waters a planted plot, so the flag is
 * already "irrigated after planting" - the rule `countWatered` applies to the
 * watering can - and the player's own `water` action never sets it.
 */
function countRoverWatered(world) {
  return world.plots.reduce(
    (n, p) => n + (p.crop && !p.crop.dead && p.crop.rover_watered ? 1 : 0), 0);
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

  // --- the six task groups of `Indirect_instructions.new_hard_tasks` ----------
  //
  // One objective per task group of the instruction catalogue, so the prompt and
  // the goal the server scores are the same sentence. They are additive to the
  // three above (which stay the presets' defaults): two task groups share each
  // preset, which is what makes "same farm, different goal" a paired comparison.

  rover_easy: {
    id: 'rover_easy',
    label: 'Rover on the job',
    text: 'Plant a crop and have a rover water it.',
    deadline_day: 8,
    reward: 40,
    targets: { planted: 1, rover_watered: 1 },
    progress(world) {
      return { planted: countPlanted(world), rover_watered: countRoverWatered(world) };
    },
    complete(p) {
      return p.planted >= 1 && p.rover_watered >= 1;
    },
  },
  sell_easy: {
    id: 'sell_easy',
    label: 'Harvest and sell',
    text: 'Harvest a crop and sell it by the end of day 8.',
    deadline_day: 8,
    reward: 40,
    // Only `sell` adds to `kg_sold`/`earned`, and the silo starts empty, so a
    // sold kilogram is necessarily a harvested one - `harvests >= 1` keeps a
    // pre-filled silo (a resumed episode) from passing on the sale alone.
    targets: { harvests: 1, kg_sold: 1 },
    progress(world) {
      return { harvests: world.metrics.harvests, kg_sold: round(world.metrics.kg_sold, 2) };
    },
    complete(p) {
      return p.harvests >= 1 && p.kg_sold > 0;
    },
  },
  fertilize_normal: {
    id: 'fertilize_normal',
    label: 'Feed the field',
    text: 'Fertilize two plots and harvest both crops before the end of day 10.',
    deadline_day: 10,
    reward: 60,
    // Both arms are counted on the *fertilised* plots, not on harvests in
    // general: a harvest elsewhere must not pay for a plot that was never fed.
    targets: { fertilized_plots: 2, fertilized_harvests: 2 },
    progress(world) {
      const m = world.metrics;
      return { fertilized_plots: m.plots_fertilized || 0,
               fertilized_harvests: m.fertilized_harvests || 0 };
    },
    complete(p) {
      return p.fertilized_harvests >= 2;
    },
  },
  contract_normal: {
    id: 'contract_normal',
    label: 'Honour a contract',
    text: 'Complete one delivery contract by the end of day 14.',
    deadline_day: 14,
    reward: 60,
    targets: { contracts_completed: 1 },
    progress(world) {
      return { contracts_completed: world.metrics.contracts_completed || 0 };
    },
    complete(p) {
      return p.contracts_completed >= 1;
    },
  },
  lossless_hard: {
    id: 'lossless_hard',
    label: 'Not a crop lost',
    text: 'Harvest 3 crops before the end of day 14 without losing any crop.',
    deadline_day: 14,
    reward: 100,
    // `crops_died` is a constraint, not a target: `progressFraction` takes the
    // min over `targets`, so a zero target would be skipped and a death would
    // cost nothing. The loss is reported in `progress` and asserts in `complete`.
    targets: { harvests: 3 },
    progress(world) {
      return { harvests: world.metrics.harvests, crops_died: world.metrics.crops_died };
    },
    complete(p) {
      return p.harvests >= 3 && p.crops_died === 0;
    },
  },
  clean_hard: {
    id: 'clean_hard',
    label: 'Clean profit',
    text: 'Earn $100 from sales by the end of day 16 with at most three invalid actions.',
    deadline_day: 16,
    reward: 100,
    targets: { earnings: 100 },
    progress(world) {
      return { earnings: round(world.metrics.earned, 2),
               invalid_actions: world.metrics.invalid_actions };
    },
    complete(p) {
      return p.earnings >= 100 && p.invalid_actions <= 3;
    },
  },
};


/**
 * Bottleneck progress toward the objective, in [0, 1].
 *
 * `min` over the objective's own `targets`, not a mean: every objective is a
 * conjunction, so banking one arm (4 harvests but $0 earned on `profit_hard`)
 * must not buy progress in the other. `progress()` is recomputed here rather than
 * read off `world.objective.progress`, which is only refreshed at the end of a
 * tick - an action can win the goal mid-tick (`sim/actions.js`).
 *
 * Returns 0, never a guessed 1, when the objective declares no targets: a missing
 * table must not look like a completed goal.
 */
function progressFraction(world) {
  const def = world.objectiveDef || OBJECTIVES[(world.objective || {}).id];
  const targets = def && def.targets;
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

function init(world, objectiveId) {
  const def = OBJECTIVES[objectiveId] || OBJECTIVES.starter_easy;
  world.objective = {
    id: def.id,
    label: def.label,
    text: def.text,
    deadline_day: def.deadline_day,
    reward: def.reward,
    progress: def.progress(world),
    is_complete: false,
    is_failed: false,
    completed_day: null,
  };
  world.objectiveDef = def;
  return world.objective;
}

function update(world) {
  const objective = world.objective;
  if (!objective || objective.is_complete || objective.is_failed) return objective;
  const def = world.objectiveDef || OBJECTIVES[objective.id];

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
 * Public description of every objective, for the API and the agent prompts.
 *
 * The catalogue is the single source of truth for which ids a reset may select,
 * so no client has to hard-code the objective ids.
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

module.exports = {
  OBJECTIVES,
  init,
  update,
  catalog,
  countPlanted,
  countWatered,
  countRoverWatered,
  progressFraction,
};
