'use strict';

/**
 * Scope objectives: one plot, one action, one measurable outcome.
 *
 * These are the single-target instructions of `Indirect_instructions.py`
 * (`plant_single_plot_task`, `till_only_task`, ...). The properties worth pinning
 * are not the numbers but the three promises the layer makes:
 *
 *  1. exactly one correct action clears a task, on every preset;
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

const PRESETS = ['easy', 'normal', 'hard'];

/**
 * One entry per scope task: the actions a correct agent takes, in order. Written
 * against the default parameters and deliberately argument-light (`till`, `water`,
 * `harvest`, `inspect`, `sell` without a tile): the set-up has to leave the farmer
 * facing or standing on the target plot, otherwise the task would only be solvable
 * with the protocol documentation open rather than from the world.
 */
const SOLUTIONS = {
  scope_plant_single_plot: [{ type: 'plant_crop', crop: 'wheat' }],
  scope_plant_two_plots: [
    { type: 'plant_crop', crop: 'wheat' },
    { type: 'move_to', tile: [12, 9] },
    { type: 'plant_crop', crop: 'wheat' },
  ],
  scope_till_only: [{ type: 'till' }],
  scope_water_only: [{ type: 'water' }],
  scope_harvest_only: [{ type: 'harvest' }],
  scope_sell_only: [{ type: 'sell', crop: 'wheat' }],
  scope_inspect_only: [{ type: 'inspect' }],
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

test('each scope task is one action away on every preset', async (t) => {
  for (const preset of PRESETS) {
    for (const [id, actions] of Object.entries(SOLUTIONS)) {
      await t.test(`${id} on ${preset}`, () => {
        const sim = new Simulation({ seed: 3, preset, objective: id });
        assert.equal(sim.world.objective.id, id);
        assert.equal(sim.world.objective.is_complete, false);
        assert.equal(sim.world.objective.scope.plot_a, 'p03');
        assert.equal(sim.world.objective.initial_state, 'applied');
        assert.equal(sim.world.objective.text, TEXTS[id]);

        const moneyBefore = sim.world.player.money;
        let revenue = 0;
        for (const action of actions) {
          const result = sim.act(action);
          assert.equal(result.ok, true, `${action.type} failed: ${result.reason} ${result.message}`);
          revenue += Number(result.data && result.data.revenue) || 0;
        }

        const objective = sim.world.objective;
        assert.equal(objective.is_complete, true, `${id} did not complete`);
        assert.ok(objective.progress.required >= 1);
        assert.equal(objective.completed_day, sim.world.time.day, 'completed the same day it started');
        assert.equal(sim.world.metrics.objective_completed, 1);
        // The reward is paid on completion, exactly like a legacy objective; the
        // only other money that moves is the sale itself.
        assert.equal(sim.world.player.money, moneyBefore + revenue + objective.reward);
        assert.equal(objectiveSystem.progressFraction(sim.world), 1);
      });
    }
  }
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
  // The farmer starts at the silo: `sell` has a reach of 2 tiles.
  const { x, y } = LANDMARKS.silo;
  const [px, py] = state.player.tile;
  assert.ok(Math.abs(px - x) + Math.abs(py - y) <= 2, 'the farmer starts within reach of the silo');
});

test('a distractor sale does not complete the sell task', () => {
  const sim = scopeSim('scope_sell_only');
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
  // Looking at the plot is not watering it: the task counts the water that
  // actually left the can, not a moisture level.
  assert.equal(sim.act({ type: 'inspect' }).ok, true);
  assert.equal(sim.act({ type: 'scan', radius: 2 }).ok, true);
  assert.equal(sim.world.objective.is_complete, false);
  assert.equal(sim.world.objective.progress.watered, 0);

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
});

test('parameters move the task, including onto an interior plot', () => {
  const sim = scopeSim('scope_plant_single_plot', { scope: { crop: 'corn', plot_a: 'p11' } });
  const objective = sim.world.objective;
  assert.equal(objective.text, 'Plant corn in plot 11.');
  assert.equal(objective.progress.crop, 'corn');
  assert.equal(objective.expect.crop, 'corn');
  // p11 is ringed by other plots: standing *on* it is what keeps a bare action
  // pointing at the task's plot instead of at a neighbour.
  assert.deepEqual(sim.world.player.tile, [14, 9]);
  assert.equal(plotOf(sim.world, 'p11').tilled, true);
  assert.ok(sim.world.player.seeds.corn > 0);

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
