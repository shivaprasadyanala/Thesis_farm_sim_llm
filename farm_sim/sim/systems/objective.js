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
 * so no client has to hard-code `starter_easy`/`harvest_normal`/`profit_hard`.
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
  progressFraction,
};
