'use strict';

/**
 * Scope objectives: one plot, one action, one measurable outcome.
 *
 * These are the single-target instructions of `Indirect_instructions.py`
 * (`plant_single_plot_task`, `till_only_task`, ...). The properties worth pinning
 * are not the numbers but the three promises the layer makes:
 *
 *  1. a walk plus the right action(s) clears a task, on every preset;
 *  2. the set-up world costs nothing - no tick, no energy, no metric - so a scope
 *     run stays comparable to a legacy run and reproducible by seed;
 *  3. a task that cannot be resolved is a client error, never a silent different
 *     goal.
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const { Simulation, OBJECTIVES, SCOPE_OBJECTIVES, SCOPE_PARAMS } = require('../sim');
const objectiveSystem = require('../sim/systems/objective');
const scopeSystem = require('../sim/systems/scope_objectives');
const { LANDMARKS } = require('../sim/config');
const CROPS = require('../sim/data/crops.json');

const PRESETS = ['easy', 'normal', 'hard'];

/**
 * One entry per scope task: the actions a correct agent takes, in order.
 *
 * Every entry starts with a `move_to`, because the set-up hands out the *means*
 * (a plot to till, a ripe crop, kilos in the silo) but never the position: the
 * farmer starts on `LANDMARKS.playerStart`, exactly where a plain episode starts.
 * These are the measured minima - 2 calls for a single field act, 4 for watering
 * (the can arrives empty, so the tank is on the way), 5 for a till+plant (the
 * pouch arrives empty too, so the silo is on the way) and 8 for the two-plot
 * variant. `[7, 4]` is the silo-side tile that minimises the walk: reach 2 of the
 * silo (5,4) and on the way to `p03`. The actions stay argument-light where the
 * world makes the target unambiguous, so a solution reads the way the task does.
 */
const SOLUTIONS = {
  scope_plant_single_plot: [
    { type: 'move_to', tile: [7, 4] },
    { type: 'buy', crop: 'wheat', qty: 3 },
    { type: 'move_to', tile: [14, 8] },
    { type: 'till' },
    { type: 'plant_crop', crop: 'wheat' },
  ],
  scope_plant_two_plots: [
    { type: 'move_to', tile: [7, 4] },
    { type: 'buy', crop: 'wheat', qty: 6 },
    { type: 'move_to', tile: [14, 8] },
    { type: 'till' },
    { type: 'plant_crop', crop: 'wheat' },
    { type: 'move_to', tile: [12, 9] },
    { type: 'till' },
    { type: 'plant_crop', crop: 'wheat' },
  ],
  scope_till_only: [{ type: 'move_to', tile: [14, 8] }, { type: 'till' }],
  scope_water_only: [
    { type: 'move_to', tile: [4, 10] },
    { type: 'collect_water' },
    { type: 'move_to', tile: [14, 8] },
    { type: 'water' },
  ],
  scope_harvest_only: [{ type: 'move_to', tile: [14, 8] }, { type: 'harvest' }],
  scope_sell_only: [
    { type: 'move_to', tile: [6, 4] },
    { type: 'sell', crop: 'wheat', kg: 5 },
  ],
  scope_inspect_only: [
    { type: 'move_to', tile: [14, 7] },
    { type: 'inspect', tile: [14, 8] },
  ],
};

/**
 * The instruction a solver has to read, for the default parameters. Pinning the
 * wording keeps the task description and the scored target from drifting apart.
 */
const TEXTS = {
  scope_plant_single_plot: 'Plant wheat in plot 3.',
  scope_plant_two_plots: 'Plant wheat in plot 3 and plot 9.',
  scope_till_only: 'Till plot 3.',
  scope_water_only: 'Water plot 3.',
  scope_harvest_only: 'Harvest the crop in plot 3.',
  scope_sell_only: 'Sell 5 kg of wheat from the silo.',
  scope_inspect_only: 'Inspect plot 3 and report whether it needs water.',
};

function scopeSim(id, options = {}) {
  return new Simulation({ seed: 1, preset: 'easy', objective: id, ...options });
}

function plotOf(world, id) {
  return world.plots.find((plot) => plot.id === id);
}

/** Every task starts on the start tile, so every solution starts with a walk. */
function goTo(sim, tile) {
  const result = sim.act({ type: 'move_to', tile });
  assert.equal(result.ok, true, `move_to ${JSON.stringify(tile)}: ${result.reason} ${result.message}`);
  return result;
}

/** A tile within the two-tile reach of the tank (3,10). */
const TANK_SIDE = [LANDMARKS.tank.x + 1, LANDMARKS.tank.y];

/** A tile within the two-tile reach of the silo (5,4). */
const SILO_SIDE = [LANDMARKS.silo.x + 1, LANDMARKS.silo.y];

/** `water_only` starts with an empty can, so the fill is part of the task. */
function fillCan(sim) {
  goTo(sim, TANK_SIDE);
  const result = sim.act({ type: 'collect_water' });
  assert.equal(result.ok, true, `collect_water: ${result.reason} ${result.message}`);
  return result;
}

test('the catalogue maps every scope task onto an instruction group', () => {
  const catalog = objectiveSystem.scopeCatalog();
  assert.deepEqual(
    catalog.map((entry) => entry.id).sort(),
    Object.keys(SOLUTIONS).sort(),
    'every scope task has a solution in this file (and vice versa)',
  );
  assert.deepEqual(
    catalog.map((entry) => entry.scope_task).sort(),
    [
      'harvest_only_task',
      'inspect_only_task',
      'plant_single_plot_task',
      'plant_two_plots_task',
      'sell_only_task',
      'till_only_task',
      'water_only_task',
    ],
  );
  assert.ok(catalog.every((entry) => entry.params === SCOPE_PARAMS));
  assert.ok(catalog.every((entry) => entry.kind === 'scope'));
  assert.ok(catalog.every((entry) => entry.text && entry.defaults.plot_a === 'p03'));

  // The legacy catalogue is untouched: presets and `--objective` still refer to
  // exactly the three farm goals, and the strict ids never leak into it.
  assert.deepEqual(
    objectiveSystem.catalog().map((entry) => entry.id),
    ['starter_easy', 'harvest_normal', 'profit_hard'],
  );
  assert.deepEqual(Object.keys(OBJECTIVES).sort(), ['harvest_normal', 'profit_hard', 'starter_easy']);
  assert.equal(
    Object.keys(objectiveSystem.ALL_OBJECTIVES).length,
    Object.keys(OBJECTIVES).length + Object.keys(SCOPE_OBJECTIVES).length,
  );
});

test('every scope task needs its walk plus its action(s) on every preset', async (t) => {
  for (const preset of PRESETS) {
    for (const [id, actions] of Object.entries(SOLUTIONS)) {
      await t.test(`${id} on ${preset}`, () => {
        const sim = new Simulation({ seed: 3, preset, objective: id });
        assert.equal(sim.world.objective.id, id);
        assert.equal(sim.world.objective.is_complete, false);
        assert.equal(sim.world.objective.scope.plot_a, 'p03');
        assert.equal(sim.world.objective.initial_state, 'applied');
        assert.equal(sim.world.objective.text, TEXTS[id]);
        // The set-up hands out the means, never the position: the farmer starts on
        // the tile a plain episode starts on, and no task is one call away.
        assert.deepEqual(sim.world.player.tile,
          [LANDMARKS.playerStart.x, LANDMARKS.playerStart.y]);
        assert.ok(actions.length >= 2, `${id}: a scope task is never a single call`);

        const moneyBefore = sim.world.player.money;
        let revenue = 0;
        let spent = 0;
        for (const action of actions) {
          const result = sim.act(action);
          assert.equal(result.ok, true, `${action.type} failed: ${result.reason} ${result.message}`);
          revenue += Number(result.data && result.data.revenue) || 0;
          // `plant_*` starts with an empty pouch, so the seed bill is part of the
          // measured path: money = wallet - seeds bought + sales + reward.
          spent += Number(result.data && result.data.cost) || 0;
        }

        const objective = sim.world.objective;
        assert.equal(objective.is_complete, true, `${id} did not complete`);
        assert.ok(objective.progress.required >= 1);
        assert.equal(objective.completed_day, sim.world.time.day, 'completed the same day it started');
        assert.equal(sim.world.metrics.objective_completed, 1);
        // The reward is paid on completion, exactly like a legacy objective; the
        // only other money that moves is the seed bill and the sale itself.
        assert.equal(sim.world.player.money, moneyBefore - spent + revenue + objective.reward);
        assert.equal(objectiveSystem.progressFraction(sim.world), 1);
      });
    }
  }
});

test('the set-up hands out the means, never the position', async (t) => {
  // The one action that used to clear each task, aimed at the target: from the
  // start tile every one of them is out of reach, so no task can be completed by
  // repeating its instruction back as a call.
  const oneCall = {
    scope_plant_single_plot: { type: 'plant_crop', crop: 'wheat', tile: [14, 8] },
    scope_plant_two_plots: { type: 'plant_crop', crop: 'wheat', tile: [14, 8] },
    scope_till_only: { type: 'till', tile: [14, 8] },
    scope_water_only: { type: 'water', tile: [14, 8] },
    scope_harvest_only: { type: 'harvest', tile: [14, 8] },
    scope_sell_only: { type: 'sell', crop: 'wheat', kg: 5 },
    scope_inspect_only: { type: 'inspect', tile: [14, 8] },
  };
  for (const preset of PRESETS) {
    for (const [id, action] of Object.entries(oneCall)) {
      await t.test(`${id} on ${preset}`, () => {
        const sim = new Simulation({ seed: 3, preset, objective: id });
        assert.deepEqual(sim.world.player.tile,
          [LANDMARKS.playerStart.x, LANDMARKS.playerStart.y],
          'the farmer starts on the start tile');
        const result = sim.act(action);
        assert.equal(result.ok, false, `${id}: ${action.type} must not work from the start tile`);
        assert.equal(result.reason, 'TOO_FAR', `${id}: ${action.type} -> ${result.reason}`);
        assert.equal(sim.world.objective.is_complete, false);
        assert.equal(objectiveSystem.progressFraction(sim.world), 0);
        // The refusal still cost a step, so being far is never cheaper than walking.
        assert.equal(sim.world.metrics.actions, 1);
      });
    }
  }
});

test('the plant tasks start with an empty pouch, so the silo is part of the task', async (t) => {
  // The set-up hands out the tilth and the plot, but not the seed: `plant_crop`
  // answers NO_SEEDS until a `buy` at the silo has put one in the bag. That is the
  // difference between "plant wheat in plot 3" and "till and plant wheat in plot
  // 3", and it is why those two tasks are 5 and 8 calls rather than 3 and 6.
  for (const preset of PRESETS) {
    for (const [id, seeds] of [['scope_plant_single_plot', 3], ['scope_plant_two_plots', 6]]) {
      await t.test(`${id} on ${preset}`, () => {
        const sim = new Simulation({ seed: 3, preset, objective: id });
        const crop = sim.world.objective.scope.crop;
        assert.equal(sim.world.player.seeds[crop] || 0, 0, `${id}: the pouch arrives empty`);
        // The wallet covers the seed bill the set-up no longer hands out: on `hard`
        // ($28) six corn seeds ($42) would otherwise be unbuyable.
        const bill = CROPS[crop].seed_cost * seeds;
        assert.ok(sim.world.player.money >= bill,
          `${id} on ${preset}: $${sim.world.player.money} does not cover the $${bill} bill`);

        goTo(sim, [14, 8]);
        assert.equal(sim.act({ type: 'till' }).ok, true);
        const planted = sim.act({ type: 'plant_crop', crop });
        assert.equal(planted.ok, false, `${id}: planting without buying must be refused`);
        assert.equal(planted.reason, 'NO_SEEDS');
        assert.match(planted.message, /silo/, 'the refusal points at where to buy one');
        assert.equal(sim.world.objective.is_complete, false);
      });
    }
  }

  // `seeds` is the override that beats the empty pouch, which is what keeps the
  // "already there" control condition of these tasks a single call.
  const stocked = new Simulation({
    seed: 3,
    preset: 'easy',
    objective: 'scope_plant_single_plot',
    initial_state: { spawn: { near: 'plot', plot: 'p03' }, plots: { p03: { tilled: true } },
      seeds: { wheat: 1 } },
  });
  assert.equal(stocked.world.player.seeds.wheat, 1);
  assert.equal(stocked.act({ type: 'plant_crop', crop: 'wheat' }).ok, true);
  assert.equal(stocked.world.objective.is_complete, true);
});

test('the set-up costs no step, no energy and no metric', () => {
  const sim = scopeSim('scope_harvest_only');
  const world = sim.world;
  assert.equal(world.tick, 0);
  assert.equal(world.metrics.actions, 0);
  assert.equal(world.metrics.harvests, 0);
  assert.equal(world.metrics.kg_harvested, 0);
  assert.equal(world.player.energy, world.player.max_energy);
  assert.equal(world.player.money, world.presetConfig.money);
  // The ripe crop was *found*, not grown: real world state, but it never touched
  // the harvest counters that `harvest_normal` scores.
  const plot = plotOf(world, 'p03');
  assert.equal(plot.crop.type, 'wheat');
  assert.equal(plot.crop.ready, true);
  assert.equal(plot.last_harvest_tick, -1);
  // Same seed, same farm: the set-up draws no RNG, so nothing downstream shifts.
  assert.equal(scopeSim('scope_harvest_only').digest(), sim.digest());
});

test('the set-up is what the very first observation shows', () => {
  const sim = scopeSim('scope_sell_only');
  const state = sim.observe();
  assert.equal(state.objective.id, 'scope_sell_only');
  assert.equal(state.objective.scope.crop, 'wheat');
  assert.equal(state.objective.scope.qty, 5);
  assert.equal(state.objective.initial_state, 'applied');
  assert.equal(state.objective.text, 'Sell 5 kg of wheat from the silo.');

  const expect = state.objective.expect;
  assert.equal(expect.crop, 'wheat');
  assert.equal(expect.qty, 5);
  assert.equal(expect.action, 'sell');
  assert.equal(expect.silo_kg, 5);
  // The silo holds the 5 kg to sell plus a distractor, so selling the wrong crop
  // is possible - and does not complete the task.
  assert.equal(sim.world.silo.items.wheat.kg, 5);
  assert.ok(sim.world.silo.items.corn.kg > 0);
  // The kilos are in the silo, but the farmer is on the start tile: `sell` has a
  // reach of two tiles and the silo is three tiles away, so the sale needs a walk.
  const { x, y } = LANDMARKS.silo;
  const [px, py] = state.player.tile;
  assert.deepEqual(state.player.tile, [LANDMARKS.playerStart.x, LANDMARKS.playerStart.y]);
  assert.ok(Math.abs(px - x) + Math.abs(py - y) > 2, 'the farmer starts out of reach of the silo');

  const early = sim.act({ type: 'sell', crop: 'wheat' });
  assert.equal(early.ok, false);
  assert.equal(early.reason, 'TOO_FAR');
  assert.equal(sim.world.objective.is_complete, false);
  assert.equal(sim.world.objective.progress.sold_kg, 0);
});

test('a distractor sale does not complete the sell task', () => {
  const sim = scopeSim('scope_sell_only');
  goTo(sim, SILO_SIDE);
  const sold = sim.act({ type: 'sell', crop: 'corn' });
  assert.equal(sold.ok, true, sold.message);
  assert.equal(sim.world.objective.is_complete, false);
  assert.equal(sim.world.objective.progress.sold_kg, 0);

  const right = sim.act({ type: 'sell', crop: 'wheat' });
  assert.equal(right.ok, true, right.message);
  assert.equal(sim.world.objective.is_complete, true);
});

test('only the task action completes a task', () => {
  const sim = scopeSim('scope_water_only');
  goTo(sim, [14, 8]);
  // Looking at the plot is not watering it: the task counts the water that
  // actually left the can, not a moisture level.
  assert.equal(sim.act({ type: 'inspect', tile: [14, 8] }).ok, true);
  assert.equal(sim.act({ type: 'scan', radius: 2 }).ok, true);
  assert.equal(sim.world.objective.is_complete, false);
  assert.equal(sim.world.objective.progress.watered, 0);

  // The can arrives empty, so the pour is refused until the tank is visited - the
  // second half of the task, and the reason `water_only` is four calls and not two.
  const dry = sim.act({ type: 'water' });
  assert.equal(dry.ok, false);
  assert.equal(dry.reason, 'CAN_EMPTY');
  assert.equal(sim.world.objective.is_complete, false);

  fillCan(sim);
  goTo(sim, [14, 8]);
  assert.equal(sim.act({ type: 'water' }).ok, true);
  assert.equal(sim.world.objective.is_complete, true);
  assert.equal(sim.world.objective.progress.watered, 1);
});

test('a pre-moistened plot cannot be watered by the set-up alone', () => {
  // `water_only` reports a pour, so a plot that merely arrives wet still has
  // `last_watered_tick === -1` and cannot complete the task on its own.
  const sim = scopeSim('scope_water_only');
  const plot = plotOf(sim.world, 'p03');
  assert.ok(plot.soil.moisture < 0.35, 'the plot visibly needs water');
  assert.equal(plot.soil.last_watered_tick, -1);
  // The dry plot is the means; the empty can is why the tank is part of the task.
  assert.equal(sim.world.player.can.liters, 0, 'the can arrives empty');
  assert.ok(sim.world.tank.liters > 0, 'the tank is stocked');
  assert.equal(sim.world.objective.progress.watered, 0);
});

test('the inspect task records ground truth that matches the observation', () => {
  for (const truth of ['dry', 'moist']) {
    const sim = scopeSim('scope_inspect_only', { scope: { truth } });
    const expect = sim.world.objective.expect;
    const plot = sim.observe().plots.find((p) => p.id === 'p03');
    assert.equal(expect.truth, truth);
    assert.equal(expect.plot_a, 'p03');
    assert.equal(expect.question, 'needs_water');
    assert.equal(expect.moisture, plot.moisture, `${truth}: recorded and observed moisture differ`);
    assert.equal(expect.needs_water, plot.needs_water, `${truth}: truth and observation disagree`);
  }
  const dry = scopeSim('scope_inspect_only', { scope: { truth: 'dry' } }).world.objective.expect;
  assert.equal(dry.needs_water, true);
  const moist = scopeSim('scope_inspect_only', { scope: { truth: 'moist' } }).world.objective.expect;
  assert.equal(moist.needs_water, false);
  assert.equal(scopeSystem.needsWaterThreshold('wheat') > dry.moisture, true);

  // The answer costs a walk: `inspect` on a plot needs reach 1, so the same call
  // from the start tile is refused and the recorded read happens up close.
  const walked = scopeSim('scope_inspect_only');
  const early = walked.act({ type: 'inspect', tile: [14, 8] });
  assert.equal(early.ok, false);
  assert.equal(early.reason, 'TOO_FAR');
  assert.equal(plotOf(walked.world, 'p03').last_inspected_tick, -1);
  goTo(walked, [14, 7]);
  assert.equal(walked.act({ type: 'inspect', tile: [14, 8] }).ok, true);
  assert.equal(plotOf(walked.world, 'p03').inspected_via, 'inspect');
  assert.equal(walked.world.objective.is_complete, true);
});

test('parameters move the task, including onto an interior plot', () => {
  // The pouch is the subject of its own test, so this one stocks the seed through
  // an override: what is under test here is the crop and the plot plumbing.
  const sim = scopeSim('scope_plant_single_plot', {
    scope: { crop: 'corn', plot_a: 'p11' },
    initial_state: { seeds: { corn: 1 } },
  });
  const objective = sim.world.objective;
  assert.equal(objective.text, 'Plant corn in plot 11.');
  assert.equal(objective.progress.crop, 'corn');
  assert.equal(objective.expect.crop, 'corn');
  // p11 is ringed by other plots and arrives untilled; the pouch holds the seed
  // this override restocked, and nothing for it came from the set-up.
  assert.equal(plotOf(sim.world, 'p11').tilled, false);
  assert.equal(sim.world.player.seeds.corn, 1);
  assert.ok(sim.world.player.seeds.corn > 0);
  assert.deepEqual(sim.world.player.tile, [LANDMARKS.playerStart.x, LANDMARKS.playerStart.y]);

  goTo(sim, [14, 9]);
  // Standing *on* the plot keeps a bare action pointing at the task's plot
  // instead of at a neighbour.
  assert.equal(sim.act({ type: 'till' }).ok, true);
  const planted = sim.act({ type: 'plant_crop', crop: 'corn' });
  assert.equal(planted.ok, true, planted.message);
  assert.equal(objective.is_complete, true);
  // Only the target plot was planted.
  assert.equal(sim.world.plots.filter((plot) => plot.crop).length, 1);
});

test('plots accept the instruction catalogue vocabulary, not only ids', () => {
  // `Indirect_instructions.py` names its targets "plot 3"; the world ids them
  // `p03`. Both have to work, otherwise the catalogue's parameters would be a 400.
  assert.equal(scopeSystem.normalizePlotId('plot 3'), 'p03');
  assert.equal(scopeSystem.normalizePlotId('plot #3'), 'p03');
  assert.equal(scopeSystem.normalizePlotId('3'), 'p03');
  assert.equal(scopeSystem.normalizePlotId('p3'), 'p03');
  assert.equal(scopeSystem.normalizePlotId('p03'), 'p03');
  assert.equal(scopeSystem.normalizePlotId('p11'), 'p11');
  // Anything else is left alone, so it still fails the plot lookup.
  assert.equal(scopeSystem.normalizePlotId('barn'), 'barn');
  assert.equal(scopeSystem.normalizePlotId('p99'), 'p99');

  const sim = scopeSim('scope_till_only', { scope: { plot_a: 'plot 7' } });
  assert.equal(sim.world.objective.scope.plot_a, 'p07');
  assert.equal(sim.world.objective.text, 'Till plot 7.');
  goTo(sim, [18, 8]);
  assert.equal(sim.act({ type: 'till' }).ok, true);
  assert.equal(plotOf(sim.world, 'p07').tilled, true);
  assert.equal(sim.world.objective.is_complete, true);

  const two = scopeSim('scope_plant_two_plots', { scope: { plot_b: 'plot 12' } });
  assert.equal(two.world.objective.scope.plot_b, 'p12');
});

test('qty of the sell task is the requirement, not a suggestion', () => {
  const sim = scopeSim('scope_sell_only', { scope: { crop: 'corn', qty: 2 } });
  const objective = sim.world.objective;
  assert.equal(objective.text, 'Sell 2 kg of corn from the silo.');
  assert.equal(objective.expect.silo_kg, 2);
  goTo(sim, SILO_SIDE);

  // Half the requirement is half the progress, not a completed task.
  const half = sim.act({ type: 'sell', crop: 'corn', kg: 1 });
  assert.equal(half.ok, true, half.message);
  assert.equal(objective.is_complete, false);
  assert.equal(objective.progress.sold_kg, 1);
  assert.equal(objectiveSystem.progressFraction(sim.world), 0.5);

  assert.equal(sim.act({ type: 'sell', crop: 'corn' }).ok, true);
  assert.equal(objective.is_complete, true);
});

test('an unresolvable scope task is a client error, not a fallback', () => {
  const cases = [
    ['scope_nope', {}, /Unknown scope objective/],
    ['scope_till_only', { scope: { crop: 'banana' } }, /Unknown crop/],
    ['scope_till_only', { scope: { plot_a: 'p99' } }, /Unknown plot/],
    ['scope_till_only', { scope: { plot: 'p03' } }, /Unknown scope parameter/],
    ['scope_inspect_only', { scope: { truth: 'wet' } }, /truth must be one of/],
    ['scope_sell_only', { scope: { qty: 0 } }, /qty must be a positive number/],
    ['scope_till_only', { initial_state: 'sometimes' }, /initial_state must be/],
  ];
  for (const [id, options, pattern] of cases) {
    assert.throws(
      () => scopeSim(id, options),
      (err) => {
        assert.equal(err.name, 'ScopeObjectiveError');
        assert.equal(err.reason, 'BAD_SCOPE');
        assert.match(err.message, pattern);
        return true;
      },
      `${id} ${JSON.stringify(options)} should not resolve`,
    );
  }
  // A legacy id keeps its historical silent fallback: only `scope_*` ids are
  // strict, so no recorded `starter_easy` run changes meaning.
  assert.equal(scopeSim('totally_unknown').world.objective.id, 'starter_easy');
});

test('a rejected task leaves the running episode untouched', () => {
  const sim = scopeSim('scope_till_only');
  const before = sim.digest();
  assert.throws(() => sim.reset({ objective: 'scope_nope' }), /Unknown scope objective/);
  assert.equal(sim.digest(), before, 'the previous episode must survive a rejected reset');
  assert.equal(sim.world.objective.id, 'scope_till_only');
});

test('initial_state "none" leaves the preset farm alone', () => {
  const sim = scopeSim('scope_till_only', { initial_state: 'none' });
  assert.equal(sim.world.objective.initial_state, 'none');
  assert.equal(sim.observe().objective.initial_state, 'none');
  assert.deepEqual(sim.world.player.tile, [LANDMARKS.playerStart.x, LANDMARKS.playerStart.y]);
  // The task is scored the same way; only the head start is gone, which is how a
  // task can be checked against a plain farm.
  assert.equal(plotOf(sim.world, 'p03').tilled, false);

  const sell = scopeSim('scope_sell_only', { initial_state: 'none' });
  assert.equal(Object.keys(sell.world.silo.items).length, 0);
  assert.equal(sell.act({ type: 'sell', crop: 'wheat' }).ok, false);
  assert.equal(sell.world.objective.is_complete, false);

  // The 3-call control world is still reachable: `none` keeps the preset pouch, so
  // no `buy` is needed and the runs recorded before the set-up changed stay
  // reproducible as the "stocked pouch" condition.
  const plant = scopeSim('scope_plant_single_plot', { initial_state: 'none' });
  assert.ok(plant.world.player.seeds.wheat > 0, 'the preset pouch is left alone');
});

test('a scope task fails only when its deadline passes', () => {
  const sim = scopeSim('scope_till_only');
  sim.advance({ ticks: 120 * (sim.world.objective.deadline_day + 1) });
  assert.equal(sim.world.objective.is_failed, true);
  assert.equal(sim.world.objective.is_complete, false);
});

test('the default scope is shared by every task and keeps across resets', () => {
  assert.deepEqual(scopeSystem.defaultScopeFor(SCOPE_OBJECTIVES.scope_till_only), {
    crop: 'wheat',
    plot_a: 'p03',
    plot_b: 'p09',
    qty: 5,
    truth: 'dry',
  });
  // Parameters given to the constructor survive a bare `reset({objective})`, so a
  // harness can fix the task once and then vary only the seed.
  const sim = new Simulation({
    seed: 1,
    preset: 'easy',
    objective: 'scope_harvest_only',
    scope: { crop: 'corn' },
  });
  assert.equal(plotOf(sim.world, 'p03').crop.type, 'corn');
  sim.reset({ seed: 2, objective: 'scope_harvest_only' });
  assert.equal(sim.world.seed, 2);
  assert.equal(sim.world.objective.scope.crop, 'corn');
  assert.equal(plotOf(sim.world, 'p03').crop.type, 'corn');
});

test('the "already there" control condition is one call again (initial_state override)', () => {
  // The default set-up no longer hands out the position, but a caller can put the
  // farmer back on the target: same task, same means, only `spawn` overridden. That
  // keeps a one-call condition reproducible instead of making the pre-hardening
  // runs impossible to repeat, and it is what separates "the task" from "the task
  // with a head start" in an experiment.
  const nearPlot = (id, extra = {}) => scopeSim(id, {
    initial_state: { spawn: { near: 'plot', plot: 'p03' }, ...extra },
  });

  const till = nearPlot('scope_till_only');
  assert.equal(till.act({ type: 'till' }).ok, true);
  assert.equal(till.world.objective.is_complete, true);

  const harvest = nearPlot('scope_harvest_only');
  assert.equal(harvest.act({ type: 'harvest' }).ok, true);
  assert.equal(harvest.world.objective.is_complete, true);

  const inspect = nearPlot('scope_inspect_only');
  assert.equal(inspect.act({ type: 'inspect' }).ok, true);
  assert.equal(inspect.world.objective.is_complete, true);

  // `plant_crop` needs the tilth, a seed and the position, and `water` a full can,
  // so those two conditions override every half of the set-up the task withholds -
  // including the empty pouch, which is what `seeds` restocks.
  const plant = nearPlot('scope_plant_single_plot', {
    plots: { p03: { tilled: true } },
    seeds: { wheat: 1 },
  });
  assert.equal(plant.act({ type: 'plant_crop', crop: 'wheat' }).ok, true);
  assert.equal(plant.world.objective.is_complete, true);

  const water = nearPlot('scope_water_only', { can: 'full' });
  assert.equal(water.act({ type: 'water' }).ok, true);
  assert.equal(water.world.objective.is_complete, true);

  const sell = scopeSim('scope_sell_only', { initial_state: { spawn: { near: 'silo' } } });
  assert.equal(sell.act({ type: 'sell', crop: 'wheat' }).ok, true);
  assert.equal(sell.world.objective.is_complete, true);
  // Only the position was overridden: the silo stock came from the objective.
  assert.equal((sell.world.silo.items.wheat || {}).kg || 0, 0);
});
