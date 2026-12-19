'use strict';

/**
 * The six objectives of the instruction-catalogue experiment
 * (`project_code/Indirect_instructions.py` -> `new_hard_tasks`).
 *
 * One objective per task group: each test drives the *mechanic* the predicate
 * counts (a rover watering, a fertilised harvest, a fulfilled contract) through
 * the real actions, because the failure these guard against is an objective that
 * reads a number nothing increments.
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const objective = require('../sim/systems/objective');
const { createWorld, plotAt } = require('../sim/world');
const { freshSim, seedPlot } = require('./helpers');

const at = (sim, tile) => {
  sim.world.player.tile = [...tile];
};

/** A crop that is ready to harvest right now, planted directly. */
function ripeCrop(sim, tile, crop = 'wheat') {
  const plot = seedPlot(sim, tile, crop);
  plot.crop.growth = 1;
  plot.crop.ready = true;
  return plot;
}

test('every objective declares text, deadline, reward, targets and a progress value each', () => {
  for (const [id, def] of Object.entries(objective.OBJECTIVES)) {
    assert.equal(def.id, id);
    assert.ok(typeof def.text === 'string' && def.text.length > 5, `${id}: text`);
    assert.ok(def.deadline_day > 0, `${id}: deadline_day`);
    assert.ok(def.reward > 0, `${id}: reward`);
    assert.ok(def.targets && Object.keys(def.targets).length > 0, `${id}: targets`);
    assert.equal(typeof def.complete, 'function', `${id}: complete()`);

    // A target the predicate reads but `progress()` never reports would score
    // 0 progress through `progressFraction` while `complete()` passes.
    const world = createWorld({ seed: 1, objective: id });
    const progress = def.progress(world);
    for (const field of Object.keys(def.targets)) {
      assert.ok(Number.isFinite(progress[field]), `${id}: progress() has no ${field}`);
    }
  }
});

test('the six experiment objectives are in the catalogue with their deadlines', () => {
  const byId = Object.fromEntries(objective.catalog().map((entry) => [entry.id, entry]));
  const expected = {
    rover_easy: 8,
    sell_easy: 8,
    fertilize_normal: 10,
    contract_normal: 14,
    lossless_hard: 14,
    clean_hard: 16,
  };
  for (const [id, deadline] of Object.entries(expected)) {
    assert.ok(byId[id], `missing objective ${id}`);
    assert.equal(byId[id].deadline_day, deadline, `${id}: deadline_day`);
  }
  // The three preset defaults are still there - they are what `/api/v1/reset`
  // picks when no objective is named.
  for (const id of ['starter_easy', 'harvest_normal', 'profit_hard']) {
    assert.ok(byId[id], `missing objective ${id}`);
  }
});

test('rover_easy: the watering can is not a rover', () => {
  const sim = freshSim({ objective: 'rover_easy' });
  at(sim, [12, 8]);
  assert.equal(sim.act({ type: 'till', tile: [12, 8] }).ok, true);
  assert.equal(sim.act({ type: 'plant_crop', crop: 'wheat', tile: [12, 8] }).ok, true);
  sim.world.player.can.liters = sim.world.player.can.capacity;
  assert.equal(sim.act({ type: 'water', tile: [12, 8] }).ok, true);
  assert.equal(sim.world.objective.is_complete, false,
    'watering by hand leaves the rover arm at 0');

  // Dry the plot out, dispatch the rover and let it do its round.
  const plot = plotAt(sim.world, 12, 8);
  plot.soil.moisture = 0.05;
  sim.world.tank.liters = sim.world.tank.capacity;
  assert.equal(sim.act({ type: 'dispatch', task: 'water' }).ok, true);
  for (let i = 0; i < 30 && !sim.world.objective.is_complete; i += 1) {
    sim.advance({ ticks: 20 });
  }
  assert.equal(plot.crop.rover_watered, true, 'the rover should have irrigated the crop');
  assert.equal(sim.world.objective.is_complete, true);
  assert.equal(sim.world.objective.progress.rover_watered, 1);
  assert.equal(sim.world.objective.is_failed, false, 'it must finish inside the deadline');
});

test('sell_easy: harvesting is not enough, the crop has to be sold', () => {
  const sim = freshSim({ objective: 'sell_easy' });
  ripeCrop(sim, [12, 8]);
  at(sim, [12, 8]);
  assert.equal(sim.act({ type: 'harvest', tile: [12, 8] }).ok, true);
  assert.equal(sim.world.objective.is_complete, false);

  at(sim, [5, 5]);
  assert.equal(sim.act({ type: 'sell', crop: 'wheat' }).ok, true);
  assert.equal(sim.world.objective.is_complete, true);
  assert.ok(sim.world.objective.progress.kg_sold > 0);
});

test('fertilize_normal: both plots have to be fed and harvested', () => {
  const sim = freshSim({ preset: 'normal', objective: 'fertilize_normal' });
  sim.world.player.money = 100;
  for (const tile of [[12, 8], [13, 8]]) {
    const plot = ripeCrop(sim, tile);
    plot.soil.fertility = 0.7; // fertilize refuses a plot that is already fertile
    at(sim, tile);
    assert.equal(sim.act({ type: 'fertilize', tile }).ok, true, `fertilize ${tile}`);
  }

  // A harvest off an unfertilised plot is not one of the two.
  ripeCrop(sim, [14, 8]);
  at(sim, [14, 8]);
  assert.equal(sim.act({ type: 'harvest', tile: [14, 8] }).ok, true);
  assert.equal(sim.world.objective.progress.fertilized_harvests, 0);

  at(sim, [12, 8]);
  assert.equal(sim.act({ type: 'harvest', tile: [12, 8] }).ok, true);
  assert.equal(sim.world.objective.is_complete, false, 'one fed harvest is not two');
  assert.equal(sim.world.objective.progress.fertilized_harvests, 1);

  at(sim, [13, 8]);
  assert.equal(sim.act({ type: 'harvest', tile: [13, 8] }).ok, true);
  assert.equal(sim.world.objective.is_complete, true);
  assert.equal(sim.world.objective.progress.fertilized_harvests, 2);
});

test('contract_normal: the contract is completed on its last kilogram', () => {
  const sim = freshSim({ preset: 'normal', objective: 'contract_normal' });
  const world = sim.world;
  world.market.contracts = [{
    id: 'c1-1', crop: 'wheat', kg: 6, price_per_kg: 6, deadline_day: 10, issued_day: 1,
  }];
  world.silo.items.wheat = { kg: 10, quality: 1 };
  at(sim, [5, 5]);

  // Selling on the open market leaves the contract on the board.
  const plain = sim.act({ type: 'sell', crop: 'wheat', kg: 1 });
  assert.equal(plain.ok, true);
  assert.equal(plain.data.contract_completed, false);
  assert.equal(world.metrics.contracts_completed, 0);
  assert.equal(world.objective.is_complete, false);

  const partial = sim.act({ type: 'sell', crop: 'wheat', kg: 3, contract: 'c1-1' });
  assert.equal(partial.ok, true);
  assert.equal(partial.data.contract_completed, false, 'half of it is not a delivery');
  assert.equal(world.objective.is_complete, false);

  const rest = sim.act({ type: 'sell', crop: 'wheat', kg: 3, contract: 'c1-1' });
  assert.equal(rest.ok, true);
  assert.equal(rest.data.contract_completed, true);
  assert.match(rest.message, /fulfilled/);
  assert.equal(world.metrics.contracts_completed, 1);
  assert.equal(world.objective.is_complete, true);
  assert.equal(world.market.contracts[0].kg, 0, 'the contract is delivered, not negative');
});

test('lossless_hard: three harvests, and a dead crop breaks it', () => {
  const clean = freshSim({ preset: 'hard', objective: 'lossless_hard' });
  for (const tile of [[12, 8], [13, 8], [14, 8]]) {
    ripeCrop(clean, tile);
    at(clean, tile);
    assert.equal(clean.act({ type: 'harvest', tile }).ok, true);
  }
  assert.equal(clean.world.objective.is_complete, true);
  assert.equal(clean.world.metrics.crops_died, 0);

  const lost = freshSim({ preset: 'hard', objective: 'lossless_hard' });
  lost.world.metrics.crops_died = 1; // a crop died earlier in the episode
  for (const tile of [[12, 8], [13, 8], [14, 8]]) {
    ripeCrop(lost, tile);
    at(lost, tile);
    lost.act({ type: 'harvest', tile });
  }
  assert.equal(lost.world.objective.progress.harvests, 3);
  assert.equal(lost.world.objective.is_complete, false, 'a lost crop fails the goal');
});

test('clean_hard: the profit has to come with at most three invalid actions', () => {
  const sim = freshSim({ preset: 'hard', objective: 'clean_hard' });
  const world = sim.world;

  // A rejected call is counted where the objective reads it: harvesting an empty
  // plot answers `NO_CROP` and is one invalid action.
  at(sim, [12, 8]);
  assert.equal(sim.act({ type: 'harvest', tile: [12, 8] }).ok, false);
  assert.equal(world.metrics.invalid_actions, 1);
  world.metrics.earned = 100;
  objective.update(world);
  assert.equal(world.objective.is_complete, true, '$100 with one invalid call is clean');

  const sloppy = freshSim({ preset: 'hard', objective: 'clean_hard' });
  Object.assign(sloppy.world.metrics, { earned: 100, actions: 10, invalid_actions: 4 });
  objective.update(sloppy.world);
  assert.equal(sloppy.world.objective.is_complete, false, 'four invalid actions is too many');

  const short = freshSim({ preset: 'hard', objective: 'clean_hard' });
  Object.assign(short.world.metrics, { earned: 99.99, actions: 10, invalid_actions: 0 });
  objective.update(short.world);
  assert.equal(short.world.objective.is_complete, false, '$99.99 is not $100');
});
