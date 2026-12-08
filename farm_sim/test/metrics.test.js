'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { Simulation } = require('../sim');
const { createWorld } = require('../sim/world');
const objective = require('../sim/systems/objective');
const {
  computeScore, computeScoreV2, scoreBreakdown, SCORE_V2,
} = require('../sim/metrics');

/** Float comparison for the values that went through `round`. */
function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 0.005,
    `expected ${expected}, got ${actual}`);
}

/** A fresh world on `objectiveId`, nothing done yet. */
function worldFor(objectiveId) {
  return createWorld({ seed: 5, objective: objectiveId });
}

/** Mark a world as won on `day`, the way `objective.update` would. */
function win(world, day) {
  world.objective.is_complete = true;
  world.objective.completed_day = day;
  world.metrics.objective_completed += 1;
  return world;
}

// --- v1 must not move --------------------------------------------------------

test('v1 is untouched by the v2 work', () => {
  const world = worldFor('starter_easy');
  Object.assign(world.metrics, {
    earned: 100, harvests: 4, kg_harvested: 20,
    objective_completed: 1, invalid_actions: 4, crops_died: 2,
  });
  // earned + 8*harvests + 0.5*kg + 50*done - 0.25*invalid - 2*died
  assert.equal(computeScore(world), 100 + 32 + 10 + 50 - 1 - 4);
});

// --- the band ---------------------------------------------------------------

test('a completion outranks the best possible failure', () => {
  const bestFailure = worldFor('profit_hard');
  Object.assign(bestFailure.metrics, { earned: 150, harvests: 4 });
  assert.equal(computeScoreV2(bestFailure), SCORE_V2.failure_ceiling);

  const worstSuccess = win(worldFor('profit_hard'), 18); // on the deadline
  Object.assign(worstSuccess.metrics, { actions: 10, invalid_actions: 10 });
  close(computeScoreV2(worstSuccess), 90); // 100 + 0 - 10
  assert.ok(computeScoreV2(worstSuccess) > computeScoreV2(bestFailure));
});

// --- progress ---------------------------------------------------------------

test('progress is the bottleneck, not the average of the arms', () => {
  const banked = worldFor('profit_hard');
  Object.assign(banked.metrics, { earned: 0, harvests: 4 }); // half of it, twice
  assert.equal(objective.progressFraction(banked), 0);
  assert.equal(computeScoreV2(banked), computeScoreV2(worldFor('profit_hard')));
});

test('progress saturates: surplus buys nothing', () => {
  const enough = worldFor('profit_hard');
  Object.assign(enough.metrics, { earned: 150, harvests: 4 });
  const surplus = worldFor('profit_hard');
  Object.assign(surplus.metrics, { earned: 600, harvests: 20 });
  assert.equal(objective.progressFraction(surplus), 1);
  assert.equal(computeScoreV2(surplus), computeScoreV2(enough));
});

test('an objective without targets scores 0 progress, not a free win', () => {
  const world = worldFor('starter_easy');
  world.objectiveDef = { id: 'custom', progress: () => ({ widgets: 3 }) };
  assert.equal(objective.progressFraction(world), 0);
  assert.equal(computeScoreV2(world), 0);
});

// --- speed ------------------------------------------------------------------

test('finishing early pays and finishing on the deadline does not', () => {
  close(computeScoreV2(win(worldFor('starter_easy'), 1)), 117.5); // 1 - 1/8
  close(computeScoreV2(win(worldFor('starter_easy'), 8)), 100);
});

test('the clock stops on the completion day, not at the last tick', () => {
  const world = win(worldFor('starter_easy'), 2);
  const won = computeScoreV2(world);
  world.time.day = 40; // the episode kept running
  world.objective.is_failed = true; // and slid past the deadline
  assert.equal(computeScoreV2(world), won);
});

// --- invalid calls ----------------------------------------------------------

test('invalid calls cost a share, not a fee per call', () => {
  const few = worldFor('starter_easy');
  Object.assign(few.metrics, { actions: 10, invalid_actions: 5 });
  const many = worldFor('starter_easy');
  Object.assign(many.metrics, { actions: 1000, invalid_actions: 500 });
  close(computeScoreV2(few), -5);
  close(computeScoreV2(many), -5);

  const all = worldFor('starter_easy');
  Object.assign(all.metrics, { actions: 7, invalid_actions: 7 });
  close(computeScoreV2(all), -SCORE_V2.invalid_penalty);
});

test('doing nothing scores 0; spraying calls while nothing grows goes lower', () => {
  close(computeScoreV2(worldFor('starter_easy')), 0);
  const spray = worldFor('starter_easy');
  Object.assign(spray.metrics, { actions: 10, invalid_actions: 10, crops_died: 5 });
  close(computeScoreV2(spray), SCORE_V2.min); // 0 - 5 - 10, floored at -12
});

// --- wiring -----------------------------------------------------------------

test('the world, the observation and advance() all carry both scores', () => {
  const sim = new Simulation({ seed: 3, preset: 'easy' });
  const advanced = sim.advance({ ticks: 120 });
  const breakdown = scoreBreakdown(sim.world);

  assert.equal(typeof advanced.score, 'number');
  assert.equal(typeof advanced.score_v2, 'number');
  assert.equal(advanced.score_v2, breakdown.score_v2);

  const observed = sim.observe().metrics;
  assert.equal(observed.score, breakdown.score);
  assert.equal(observed.score_v2, breakdown.score_v2);
  // `loop.js` keeps the world's own copy in step, not just the observation.
  assert.equal(sim.world.metrics.score_v2, breakdown.score_v2);
});

test('score_v2 stays inside its bounds over whole days', () => {
  const sim = new Simulation({ seed: 2, preset: 'normal' });
  for (let day = 0; day < 3; day += 1) {
    sim.advance({ ticks: 120 });
    const value = sim.observe().metrics.score_v2;
    assert.ok(value >= SCORE_V2.min && value <= SCORE_V2.max,
      `out of bounds on day ${day + 1}: ${value}`);
  }
});
