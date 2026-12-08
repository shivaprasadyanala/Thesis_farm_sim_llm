'use strict';

const { round, clamp } = require('./util');
const objective = require('./systems/objective');

/**
 * Single scalar used for reporting and for the per-action shaped reward.
 * Keeping it in its own module avoids a dependency cycle between the loop,
 * the action registry and the observation layer.
 */
function computeScore(world) {
  const m = world.metrics;
  return round(
    m.earned +
      8 * m.harvests +
      0.5 * m.kg_harvested +
      50 * m.objective_completed -
      0.25 * m.invalid_actions -
      2 * m.crops_died,
    2,
  );
}

/**
 * Weights of the v2 score, exported so a test - and `scoreBreakdown` - can name a
 * number instead of restating it.
 *
 * The one property that has to hold: `success_base - invalid_penalty` sits above
 * `failure_ceiling`, so finishing always beats not finishing, however sloppy the
 * winning run was and however tidy the losing one. That is the reason v2 exists:
 * v1 pays for volume, so a busy failure can outscore a quiet success.
 */
const SCORE_V2 = {
  success_base: 100,
  speed_bonus: 20,
  failure_ceiling: 85,
  invalid_penalty: 10,
  waste_penalty: 1,
  min: -12,
  max: 120,
};

/**
 * Share of the calls that the sim rejected, in [0, 1].
 *
 * A rate and not a count: v1 charges 0.25 per invalid call, so a run that calls a
 * hundred times and gets a fifth of them wrong loses more than a run that calls
 * twice and gets one wrong, although both were equally wrong. `actions` counts
 * every attempt (`sim/actions.js`), so the ratio is defined even when every single
 * call failed.
 */
function invalidRate(world) {
  const m = world.metrics || {};
  const actions = Number(m.actions);
  if (!(actions > 0)) return 0;
  const invalid = Number(m.invalid_actions);
  return clamp(Number.isFinite(invalid) ? invalid / actions : 0, 0, 1);
}

/**
 * How early the goal was reached, in [0, 1]: 1 on the first day, 0 on the deadline.
 *
 * Frozen at `completed_day`, not read off `time.day`. The clock keeps running after
 * a win - a run may idle until `--max-steps` - and scoring that would turn a fast
 * completion into a slow one for no reason.
 */
function speedComponent(world) {
  const state = world.objective || {};
  const deadline = Number(state.deadline_day || (world.objectiveDef || {}).deadline_day);
  const day = Number(state.completed_day);
  if (!(deadline > 0) || !(day > 0)) return 0;
  return clamp(1 - day / deadline, 0, 1);
}

/**
 * The bounded, completion-first score, reported as `points_v2` by the harness.
 *
 * Unlike `computeScore` this is not a reward: it never touches `metrics.reward` nor
 * the per-action shaping, so it can be changed without changing what the agent is
 * trained on. Completion picks the band (`success_base` and up, or
 * `failure_ceiling` and down); inside a band the progress toward the goal, the days
 * left and the share of rejected calls set the value.
 */
function computeScoreV2(world) {
  const m = world.metrics || {};
  const state = world.objective || {};
  const completed = Boolean(state.is_complete) || Number(m.objective_completed) > 0;
  const progress = objective.progressFraction(world);
  const invalid = invalidRate(world);

  let raw;
  if (completed) {
    raw = SCORE_V2.success_base + SCORE_V2.speed_bonus * speedComponent(world)
      - SCORE_V2.invalid_penalty * invalid;
  } else {
    raw = SCORE_V2.failure_ceiling * progress
      - SCORE_V2.waste_penalty * Number(m.crops_died || 0)
      - SCORE_V2.invalid_penalty * invalid;
  }
  return round(clamp(raw, SCORE_V2.min, SCORE_V2.max), 2);
}

/**
 * Both scores plus the terms v2 is made of, for a log line or a test.
 *
 * `completed` and `progress` are the two decisions the number turns on, so they are
 * reported next to it instead of being inferred back out of it.
 */
function scoreBreakdown(world) {
  const state = world.objective || {};
  return {
    score: computeScore(world),
    score_v2: computeScoreV2(world),
    completed: Boolean(state.is_complete)
      || Number((world.metrics || {}).objective_completed) > 0,
    progress: objective.progressFraction(world),
    speed: speedComponent(world),
    invalid_rate: invalidRate(world),
  };
}

module.exports = {
  computeScore,
  computeScoreV2,
  scoreBreakdown,
  invalidRate,
  SCORE_V2,
};
