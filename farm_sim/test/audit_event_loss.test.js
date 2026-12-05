'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { freshSim } = require('./helpers');
const { Simulation } = require('../sim');
const {
  EventWindowAudit,
  footprintOf,
  replayLog,
} = require('../audit_event_loss');

/** Append an event the way the systems do, so the window sees a realistic log. */
const push = (sim, type, message) => {
  sim.world.events.push({ type, message, day: sim.world.time.day, tick: sim.world.tick });
  return type;
};

test('the window keeps the three newest events and drops the rest', () => {
  const sim = freshSim();
  const audit = new EventWindowAudit().attach(sim.world);
  audit.observe({ action: null }); // the reset observation
  push(sim, 'crop_died', 'Wheat died (drought_stress).');
  push(sim, 'robot_water', 'rover-1 watered plot p09.');
  push(sim, 'robot_water', 'rover-1 watered plot p10.');
  push(sim, 'robot_water', 'rover-1 watered plot p11.');

  audit.observe({ action: 'till' });
  const summary = audit.stats;
  assert.equal(summary.events.world, 4);
  assert.equal(summary.events.rendered, 3);
  assert.equal(summary.events.dropped, 1);
  assert.equal(summary.byType.crop_died.dropped, 1);
});

test('an advance reply narrates every event of the jump', () => {
  const sim = freshSim();
  const audit = new EventWindowAudit().attach(sim.world);
  audit.observe({ action: null });
  for (let i = 0; i < 5; i += 1) push(sim, 'robot_water', `rover-1 watered plot p0${i}.`);

  audit.observe({ action: 'advance' });
  assert.equal(audit.stats.events.viaAdvance, 5);
  assert.equal(audit.stats.events.dropped, 0);
});

test('a drop only counts as lost when the state has no footprint for it', () => {
  const sim = freshSim();
  const audit = new EventWindowAudit().attach(sim.world);
  audit.observe({ action: null });
  push(sim, 'robot_idle', 'rover-1 is out of water (tank empty).');
  push(sim, 'till', 'Tilled plot p01.');
  push(sim, 'till', 'Tilled plot p02.');
  push(sim, 'till', 'Tilled plot p03.');

  audit.observe({ action: 'till' });
  assert.equal(audit.stats.events.dropped, 1);
  assert.equal(audit.stats.events.payloadOnly, 1); // still inside the six the state carries
  assert.equal(footprintOf('robot_idle'), null); // "out of water" is nowhere in the state
  assert.equal(footprintOf('crop_died').includes('DEAD'), true);
  // A weather alert only repeats the header line the whole day is printed with.
  assert.equal(footprintOf('weather_alert').includes('header'), true);
});

test('replaying a log turns the wall-clock gaps into farm ticks', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'farm-audit-'));
  const file = path.join(dir, 'episode.log');
  fs.writeFileSync(file, [
    "2026-01-01 10:00:00,000 - INFO - args: {'preset': 'easy', 'seed': 1, "
      + "'objective': 'starter_easy', 'max_advance_ticks': 120, 'task': None}",
    '2026-01-01 10:00:00,100 - INFO - episode reset: episode=2 preset=easy seed=1 '
      + 'objective=starter_easy',
    '2026-01-01 10:00:10,100 - INFO - tool call: move_to args={"tile": [12, 8]}',
    '2026-01-01 10:00:12,100 - INFO - tool call: till args={"tile": [12, 8]}',
  ].join('\n'), 'utf8');

  const first = replayLog(file);
  const second = replayLog(file);
  fs.rmSync(dir, { recursive: true, force: true });

  assert.equal(first.actions, 2);
  assert.equal(first.preset, 'easy');
  assert.equal(first.seed, 1);
  assert.equal(first.gap_ticks_mean, 12); // 20 ticks of thinking, then 4 (500 ms per tick)
  assert.equal(first.gap_ticks_max, 20);
  assert.equal(first.observations, 4); // reset + 2 action replies + the summary refresh
  assert.equal(first.events_own, 1); // the `till` echo that the action reply already carried
  assert.equal(first.events_dropped, 0);
  assert.deepEqual(second.by_type, first.by_type); // replaying the same log is deterministic
});

test('a replay without tool calls returns nothing', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'farm-audit-'));
  const file = path.join(dir, 'empty.log');
  fs.writeFileSync(file, '2026-01-01 10:00:00,000 - INFO - args: {}\n', 'utf8');
  assert.equal(replayLog(file), null);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('the simulation facade still loads next to the audit', () => {
  assert.equal(typeof Simulation, 'function');
});
