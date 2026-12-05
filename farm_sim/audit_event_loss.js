#!/usr/bin/env node
'use strict';

/**
 * Event-window audit: how much of what happens between two observations reaches the model.
 *
 * The harness only ever reads the world through what comes back with an action
 * (`POST /api/v1/action?include_state=1`), and that observation carries the six newest
 * world events (`server.js`: `sim.observe({ events: 6 })`) of which the renderer prints
 * the last three (`project_code/farm_agent/rendering.py`). The world keeps ticking at
 * 500 ms/tick on its own schedule, so everything that happens while a turn is being
 * generated competes for those three lines.
 *
 * Two ways to drive it:
 *
 *   node audit_event_loss.js --log <harness .log> [--log ...]   # replay recorded episodes
 *   node audit_event_loss.js --policy care --preset normal --seed 1 --gap 20 --steps 40
 *
 * Replay mode reads the `tool call:` lines of a harness log (timestamp + tool + JSON
 * arguments), rebuilds the episode in a fresh `Simulation` with the same preset/seed/
 * objective and lets `elapsed / tick_ms` ticks pass before each action - exactly the farm
 * time the recorded turn spent thinking. The replayed world diverges from the recorded
 * one (the RNG is replayed, not restored); what is measured is how the event window
 * behaves under a realistic action cadence, which does not depend on the worlds matching.
 *
 * The audit separates the two channels the model actually has:
 *   * the `events` window of the observation (six newest in the payload, three rendered);
 *   * the state itself - a dead crop is `X` in the field grid and `DEAD (reason)` in the
 *     plot line whether or not its `crop_died` event was shown. Event types with no such
 *     footprint are the ones whose information is really lost: `FOOTPRINTS` maps them to
 *     `null` (today only `spoilage` and `robot_idle` - a weather alert repeats the header
 *     line the whole day already prints).
 */

const fs = require('fs');
const path = require('path');
const { Simulation } = require('./sim');
const { TICK_MS, MINUTES_PER_TICK, TICKS_PER_DAY } = require('./sim/config');
const { Caretaker, nearestPlots } = require('./runner');

/** Newest events in the state echoed back with an action reply (`server.js`). */
const PAYLOAD_EVENTS = 6;
/** Newest events the harness renders as `last events:` (`rendering.state_to_text`). */
const RENDERED_EVENTS = 3;
/** Guard against a log line hours after the previous one (a stalled or paused run). */
const MAX_GAP_TICKS = 240;

/**
 * Event types the agent caused itself: the action reply already reports them, so a
 * dropped one is not a loss of information.
 */
const OWN_EVENTS = new Set([
  'tilled', 'planted', 'watered', 'cleared', 'weeded', 'treated', 'harvest', 'sale',
]);

/**
 * What is still readable in the observation after the event itself scrolled out.
 * `null` means the fact exists only in the event message.
 */
const FOOTPRINTS = {
  crop_died: 'X in the grid + DEAD (<reason>) in the plot line',
  crop_ready: 'READY to harvest in the plot line',
  disease: 'disease <severity> flag + slower growth',
  weeds: 'weeds <n> flag',
  weather: 'weather label/temp/rain in the header (the transition itself is not shown)',
  objective_complete: 'objective [complete]',
  objective_failed: 'objective [failed]',
  robot_water: 'rovers line (task/battery) + plot moisture',
  robot_dispatch: 'rovers line',
  // The alert announces the weather of the day that just started (`weather.js` fires it on
  // `newDay` for the type already chosen), and the header prints that label/temp all day -
  // `frost` and the forecast travel in the payload. It is a prompt to act, not unique data.
  weather_alert: 'weather label/temp in the header all day (+ frost + forecast in the payload)',
  spoilage: null,
  robot_idle: null,
  session_start: null,
};

/** One line of text for an event type, or `null` when only the event carried it. */
function footprintOf(type) {
  return Object.prototype.hasOwnProperty.call(FOOTPRINTS, type) ? FOOTPRINTS[type] : null;
}


function newStats() {
  return {
    observations: 0,
    actions: 0,
    ticks: 0,
    gapTicks: [],
    batches: {},
    events: { total: 0, own: 0, world: 0, viaAdvance: 0, rendered: 0, dropped: 0, payloadOnly: 0 },
    byType: {},
  };
}

/** Counters of one event type, created on first use. */
function typeCounters(stats, type) {
  if (!stats.byType[type]) {
    stats.byType[type] = {
      total: 0, rendered: 0, dropped: 0, payloadOnly: 0, viaAdvance: 0, example: null,
    };
  }
  return stats.byType[type];
}

/**
 * Watches the event log grow and decides, per observation, which events made it through.
 *
 * `observe()` has to be called once per state the model sees - i.e. once per action reply
 * plus the summary's own `GET /api/v1/state` - and always *after* the ticks of the gap
 * that preceded it, because that is when the server snapshots the world.
 */
class EventWindowAudit {
  constructor(options = {}) {
    this.payloadEvents = options.payloadEvents || PAYLOAD_EVENTS;
    this.renderedEvents = options.renderedEvents || RENDERED_EVENTS;
    this.world = null;
    this.cursor = 0;
    this.stats = newStats();
  }

  /** Bind to a world and start from its current event log length. */
  attach(world) {
    this.world = world;
    this.cursor = world.events.length;
    return this;
  }

  /**
   * Record one observation.
   * `result` is the action reply the state came back with; `advance` narrates itself.
   * `options.ticks` is the farm time that passed since the previous observation.
   */
  observe(result, options = {}) {
    const stats = this.stats;
    if (options.ticks) stats.ticks += options.ticks;
    const events = this.world.events;
    const fresh = events.slice(this.cursor);
    this.cursor = events.length;
    stats.observations += 1;
    stats.batches[fresh.length] = (stats.batches[fresh.length] || 0) + 1;

    // `advance` is the one action that narrates itself: the reply's `data.events` lists
    // every event of the jump (`sim/index.js`), so a deliberate fast-forward has no window.
    const narrated = Boolean(result && result.action === 'advance');
    const rendered = new Set(events.slice(-this.renderedEvents));
    const payload = new Set(events.slice(-this.payloadEvents));

    for (const evt of fresh) {
      const counts = typeCounters(stats, evt.type);
      counts.total += 1;
      if (!counts.example) counts.example = evt.message;
      if (OWN_EVENTS.has(evt.type)) {
        stats.events.own += 1;
        continue;
      }
      stats.events.total += 1;
      stats.events.world += 1;
      if (narrated) {
        stats.events.viaAdvance += 1;
        counts.viaAdvance += 1;
      } else if (rendered.has(evt)) {
        stats.events.rendered += 1;
        counts.rendered += 1;
      } else {
        // Older than the third-newest event at the moment it was observed. Later
        // observations only show newer events, so this one is never shown at all.
        stats.events.dropped += 1;
        counts.dropped += 1;
        if (payload.has(evt)) {
          // Still in the six the payload carries: rendering less than the payload is a
          // harness decision, not a missing fact.
          stats.events.payloadOnly += 1;
          counts.payloadOnly += 1;
        }
      }
    }
    return this;
  }
}

/** Percent helper that keeps whole numbers readable. */
function percent(part, whole) {
  return whole ? Math.round((1000 * part) / whole) / 10 : 0;
}

/** Turn the counters into the numbers a report quotes. */
function summarise(stats, label) {
  const world = stats.events.world;
  const gap = stats.gapTicks.length
    ? stats.gapTicks.reduce((sum, value) => sum + value, 0) / stats.gapTicks.length
    : 0;
  const worldTypes = Object.entries(stats.byType)
    .filter(([type]) => !OWN_EVENTS.has(type))
    .map(([type, counts]) => ({
      type,
      ...counts,
      footprint: footprintOf(type),
      dropped_pct: percent(counts.dropped, counts.total),
    }))
    .sort((a, b) => b.dropped - a.dropped || b.total - a.total);
  const onlyInEvent = worldTypes.reduce(
    (sum, row) => sum + (row.footprint === null ? row.dropped : 0), 0);
  const sortedGaps = stats.gapTicks.slice().sort((a, b) => a - b);
  const p90 = sortedGaps.length
    ? sortedGaps[Math.min(sortedGaps.length - 1, Math.floor(sortedGaps.length * 0.9))]
    : 0;
  return {
    label,
    observations: stats.observations,
    actions: stats.actions,
    ticks: stats.ticks,
    gap_ticks_mean: Math.round(gap * 10) / 10,
    gap_ticks_p90: p90,
    gap_ticks_max: sortedGaps.length ? sortedGaps[sortedGaps.length - 1] : 0,
    gap_seconds_mean: Math.round((gap * TICK_MS) / 100) / 10,
    days: Math.round((stats.ticks / TICKS_PER_DAY) * 100) / 100,
    events_total: stats.events.total,
    events_own: stats.events.own,
    events_via_advance: stats.events.viaAdvance,
    events_rendered: stats.events.rendered,
    events_dropped: stats.events.dropped,
    events_payload_only: stats.events.payloadOnly,
    events_per_observation: Math.round((world / Math.max(1, stats.observations)) * 100) / 100,
    dropped_pct: percent(stats.events.dropped, world),
    dropped_only_in_event: onlyInEvent,
    dropped_only_in_event_pct: percent(onlyInEvent, world),
    overflow_observations: Object.entries(stats.batches)
      .filter(([size]) => Number(size) > RENDERED_EVENTS)
      .reduce((sum, [, count]) => sum + count, 0),
    batch_histogram: stats.batches,
    by_type: worldTypes,
  };
}

function parseTimestamp(line) {
  const match = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}),(\d{3})/.exec(line);
  if (!match) return null;
  const [, year, month, day, hour, minute, second, ms] = match;
  return Date.UTC(Number(year), Number(month) - 1, Number(day), Number(hour), Number(minute),
    Number(second), Number(ms));
}

/** One `'key': value` field of the python `args: {...}` line of a harness log. */
function argsField(line, key) {
  const quoted = new RegExp(`'${key}': '([^']*)'`).exec(line);
  if (quoted) return quoted[1];
  const plain = new RegExp(`'${key}': (\\d+|True|False|None)`).exec(line);
  return plain ? plain[1] : null;
}

/**
 * Read the episode settings and the tool calls of one harness log.
 *
 * The `tool call:` lines are the whole action sequence, and their timestamps are how long
 * the turn before them took - the farm time the model spent thinking.
 */
function parseLog(file) {
  const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
  const calls = [];
  let preset = null;
  let seed = null;
  let objective = null;
  let advanceCap = 0;
  let resetAt = null;
  for (const line of lines) {
    if (line.includes(' - INFO - args: {')) {
      preset = preset || argsField(line, 'preset');
      const parsedSeed = argsField(line, 'seed');
      if (seed === null && parsedSeed !== null) seed = Number(parsedSeed);
      const parsedObjective = argsField(line, 'objective');
      if (!objective && parsedObjective !== 'None') objective = parsedObjective;
      const parsedCap = argsField(line, 'max_advance_ticks');
      if (parsedCap !== null) advanceCap = Number(parsedCap);
    }
    if (resetAt === null && line.includes('episode reset: episode=')) resetAt = parseTimestamp(line);
    const call = / - (?:INFO|WARNING) - tool call: ([a-z_]+) args=(.+)$/.exec(line);
    if (call) {
      let args = {};
      try {
        args = JSON.parse(call[2]);
      } catch (err) {
        args = {};
      }
      calls.push({ at: parseTimestamp(line), name: call[1], args });
    }
  }
  return { file, preset, seed, objective, advanceCap, resetAt, calls };
}

/** `advance` is clamped by the harness, so a replay has to clamp it too. */
function clampAdvance(args, advanceCap) {
  if (!advanceCap) return args;
  if (Number.isFinite(Number(args.ticks))) {
    return { ...args, ticks: Math.max(0, Math.min(Number(args.ticks), advanceCap)) };
  }
  if (Number.isFinite(Number(args.minutes))) {
    return {
      ...args,
      minutes: Math.max(0, Math.min(Number(args.minutes), advanceCap * MINUTES_PER_TICK)),
    };
  }
  return args;
}

/** Replay one recorded episode and audit its observations. */
function replayLog(file, options = {}) {
  const log = parseLog(file);
  if (!log.calls.length) return null;
  const scale = Number(options.gapScale) > 0 ? Number(options.gapScale) : 1;
  const sim = new Simulation({
    seed: log.seed === null ? 1 : log.seed,
    preset: log.preset || 'normal',
    objective: log.objective,
  });
  const audit = new EventWindowAudit(options).attach(sim.world);
  const stats = audit.stats;
  // The reset itself is an observation (the harness reads `state` from the reply).
  audit.observe({ action: null });

  let previous = log.resetAt || log.calls[0].at;
  for (const call of log.calls) {
    const elapsed = call.at && previous ? call.at - previous : 0;
    // `--gap-scale` stretches the recorded thinking time, which is how a faster model on
    // the same action sequence would look: same steps, more farm time between them.
    const gap = Math.max(0, Math.min(MAX_GAP_TICKS, Math.round((elapsed / TICK_MS) * scale)));
    previous = call.at || previous;
    for (let i = 0; i < gap; i += 1) sim.tick();
    stats.gapTicks.push(gap);
    const result = sim.act(clampAdvance({ type: call.name, ...call.args }, log.advanceCap));
    stats.actions += 1;
    audit.observe(result, { ticks: gap });
  }
  // The summary's own `GET /api/v1/state` (reporting.summarise_run) is the last observation.
  audit.observe({ action: null });
  const label = path.basename(file).replace(/\.log$/, '') + (scale === 1 ? '' : ` @x${scale}`);
  return {
    file,
    preset: log.preset || 'normal',
    seed: log.seed === null ? 1 : log.seed,
    objective: log.objective,
    gap_scale: scale,
    ...summarise(stats, label),
  };
}


/** Subclass that audits after every action, so a policy run needs no wrapper calls. */
class AuditedSimulation extends Simulation {
  constructor(options, audit) {
    super(options);
    this.audit = audit.attach(this.world);
  }

  act(input) {
    const result = super.act(input);
    this.audit.stats.actions += 1;
    this.audit.observe(result);
    return result;
  }
}

/**
 * Synthetic mode: the recorded cadence is replaced by `--gap` ticks per policy cycle,
 * which gives the sensitivity curve (what a slower model per step would cost).
 */
function runPolicy(args) {
  const audit = new EventWindowAudit();
  const sim = new AuditedSimulation({ seed: args.seed, preset: args.preset }, audit);
  const caretaker = new Caretaker(sim, nearestPlots(sim.world, 4));
  caretaker.cycle();
  for (let step = 0; step < args.steps; step += 1) {
    for (let i = 0; i < args.gap; i += 1) sim.tick();
    audit.stats.gapTicks.push(args.gap);
    audit.stats.ticks += args.gap;
    caretaker.cycle();
  }
  return summarise(audit.stats, `policy=${args.policy} gap=${args.gap}`);
}

function parseArgs(argv) {
  const args = {
    logs: [], policy: 'care', preset: 'normal', seed: 1, gap: 20, steps: 40,
    gapScale: 1, json: '', quiet: false,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const key = argv[i];
    // `--quiet` is the only flag without a value; it must not swallow the next argument.
    if (key === '--quiet') {
      args.quiet = true;
      continue;
    }
    const value = argv[i + 1];
    if (value === undefined) break;
    if (key === '--log') args.logs.push(value);
    else if (key === '--policy') args.policy = value;
    else if (key === '--preset') args.preset = value;
    else if (key === '--seed') args.seed = Number(value);
    else if (key === '--gap') args.gap = Number(value);
    else if (key === '--gap-scale') args.gapScale = Number(value);
    else if (key === '--steps') args.steps = Number(value);
    else if (key === '--json') args.json = value;
    else continue;
    i += 1;
  }
  return args;
}

function printRow(row) {
  const flags = row.by_type
    .filter((type) => type.footprint === null && type.dropped > 0)
    .map((type) => `${type.type} ${type.dropped}/${type.total}`);
  console.log(
    `${row.label.padEnd(42)} steps=${String(row.actions).padStart(3)} ` +
      `gap=${String(row.gap_ticks_mean).padStart(5)}t/${String(row.gap_ticks_p90).padStart(3)}t ` +
      `ticks=${String(row.ticks).padStart(5)} ` +
      `world=${String(row.events_total).padStart(4)} ` +
      `shown=${String(row.events_rendered).padStart(4)} ` +
      `dropped=${String(row.events_dropped).padStart(4)} (${
        String(row.dropped_pct).padStart(5)}%) ` +
      `payload_only=${String(row.events_payload_only).padStart(3)} ` +
      `only_in_event=${String(row.dropped_only_in_event).padStart(3)} ` +
      `overflow=${String(row.overflow_observations).padStart(3)}` +
      (flags.length ? `  [${flags.join(', ')}]` : ''),
  );
}

function main() {
  const args = parseArgs(process.argv);
  const rows = [];
  if (args.logs.length) {
    for (const file of args.logs) {
      const row = replayLog(file, args);
      if (row) rows.push(row);
    }
  } else {
    rows.push(runPolicy(args));
  }
  for (const row of rows) {
    printRow(row);
    if (!args.quiet) {
      for (const type of row.by_type) {
        if (!type.total) continue;
        const footprint = type.footprint === null ? 'event only' : type.footprint;
        console.log(`    ${type.type.padEnd(18)} total=${String(type.total).padStart(3)} ` +
          `shown=${String(type.rendered).padStart(3)} ` +
          `dropped=${String(type.dropped).padStart(3)} ${footprint}`);
      }
      const batches = Object.entries(row.batch_histogram)
        .filter(([size]) => Number(size) > 0)
        .sort((a, b) => Number(a[0]) - Number(b[0]))
        .map(([size, count]) => `${size}:${count}`)
        .join(' ');
      console.log(`    events per observation (batch:count) ${batches}`);
    }
  }
  if (args.json) {
    const target = path.resolve(args.json);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, `${JSON.stringify({ rows }, null, 2)}\n`, 'utf8');
    if (!args.quiet) console.log(`wrote ${target}`);
  }
  return rows;
}

if (require.main === module) {
  try {
    main();
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
}

module.exports = {
  EventWindowAudit,
  AuditedSimulation,
  PAYLOAD_EVENTS,
  RENDERED_EVENTS,
  FOOTPRINTS,
  OWN_EVENTS,
  footprintOf,
  parseLog,
  replayLog,
  runPolicy,
  summarise,
  main,
};

