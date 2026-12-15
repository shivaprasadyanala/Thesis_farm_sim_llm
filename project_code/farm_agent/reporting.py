"""Reporting - the same statistics and log lines as the legacy baseline."""

import json
import logging
import os

import matplotlib
matplotlib.use("Agg")  # experiment runs are headless
import matplotlib.pyplot as plt
import numpy as np

from . import runtime
from . import scope_score
from .api import refresh_state
from .config import ollama_num_ctx
from .rendering import state_to_text

logger = logging.getLogger(__name__)

#: Tool sequence a competent baseline run produces at least once.
CORRECT_SEQ = ['till', 'plant_crop', 'collect_water', 'water', 'harvest', 'sell']


def check_sequence_details(actual, correct):
    matched_elements = []

    for i, action in enumerate(actual):
        # Case 1: Actual sequence is longer than the correct sequence
        if i >= len(correct):
            print(f"Result: WRONG")
            print(f" -> Matched until: {matched_elements}")
            print(f" -> Reason: 'actual' sequence is longer than 'correct' sequence.")
            return False, matched_elements

        # Case 2: Element matches
        if action == correct[i]:
            matched_elements.append(action)
        else:
            # Case 3: Element does not match
            print(f"Result: WRONG")
            print(f" -> Matched until: {matched_elements}")
            print(f" -> At position {i}, expected '{correct[i]}' but got '{action}'")
            return False, matched_elements

    # If it finishes the loop, it's a perfect prefix match
    print(f"Result: CORRECT")
    print(f" -> Matched until: {matched_elements}")
    return True, matched_elements


def dedupe(sequence):
    """Collapse consecutive repetitions (`till, till, water` -> `till, water`)."""
    collapsed = []
    for action in sequence:
        if not collapsed or collapsed[-1] != action:
            collapsed.append(action)
    return collapsed


def print_step_order(sequence):
    """Position of the first occurrence of each canonical step.

    A strict prefix match (see `check_sequence_details`) is too brittle once the
    agent works several plots, so the order of the first occurrences is reported
    as well.
    """
    first_seen = {}
    for index, name in enumerate(sequence):
        first_seen.setdefault(name, index)
    print("step order (first occurrence):")
    for name in CORRECT_SEQ:
        print(f"  {name:<14} {first_seen.get(name, '-')}")
    present = [first_seen[name] for name in CORRECT_SEQ if name in first_seen]
    ordered = all(earlier < later for earlier, later in zip(present, present[1:]))
    print(f"  canonical steps present and in order: {ordered}")
    logger.info(f"step order: {json.dumps(first_seen)} ordered={ordered}")
    return first_seen, ordered


def latency_stats(values):
    """mean/median/variance/std_dev/min/max of a list of seconds (``{}`` if empty).

    One helper for every clock the summary reports (`time_taken`, one server action;
    `llm_time_taken`, one chat completion), so the columns built from them cannot
    end up describing different statistics.
    """
    if not values:
        return {}
    data = list(values)
    return {
        "mean": float(np.mean(data)),
        "median": float(np.median(data)),
        "variance": float(np.var(data)),
        "std_dev": float(np.std(data)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }


def per_call(total, count):
    """``total / count`` in seconds (3 dp), or ``None`` when nothing was called."""
    return round(total / count, 3) if count else None


def summarise_run(args, stem):
    """Collect the episode metrics, write the latency plot and the JSON summary."""
    refresh_state()

    metrics = runtime.state["metrics"]
    objective = runtime.state["objective"]
    # `scope_*` tasks are parameterised, so the summary names the parameters the
    # reset actually set up (the task's own defaults included, not only the
    # `--scope` overrides) and the ground truth the sim computed. The second is
    # what makes a free-text `inspect` answer gradeable after the fact:
    # `expect.needs_water` is the sim's answer, re-deriving it from a world that
    # has moved on is not equivalent. `None` for a legacy farm objective.
    objective_scope = objective.get("scope") or None
    objective_expect = objective.get("expect") or None
    # Scope compliance: the sim scores *whether* the outcome happened, this block
    # scores *how* the agent got there. It is derived from the calls the harness
    # executed (`runtime.action_log`), so a `water_only` episode that watered the
    # task's plot and a neighbour, or a `harvest_only` one that sold the harvest,
    # says so next to its score. `None` for a farm objective - there is no scope
    # to keep, and an empty block would look like a clean one.
    scope_block = None
    if objective_scope:
        if scope_score.is_scope_task(objective.get("id")):
            scope_block = scope_score.evaluate(
                objective.get("id"), runtime.action_log, scope=objective_scope,
                plots=scope_score.plot_tiles(runtime.state),
                completed=bool(metrics.get("objective_completed")))
        else:
            # A `scope_*` task the harness has no spec for (the server grew one
            # first). Never guess: the episode is still summarised and scored, it
            # just has no route read-out, and the missing row says so.
            print(f"note: no scope spec for {objective.get('id')} - the scope score is "
                  f"not reported (add it to farm_agent/scope_score.py)")
            logger.warning(f"no scope spec for {objective.get('id')}; "
                           f"scope_score left null")
    points_gained_object = {
        "objective_completed": int(metrics.get("objective_completed", 0)),
        "harvests": int(metrics.get("harvests", 0)),
        "kg_harvested": metrics.get("kg_harvested", 0),
        "kg_sold": metrics.get("kg_sold", 0),
        "earned": metrics.get("earned", 0),
        "spent": metrics.get("spent", 0),
        "crops_died": int(metrics.get("crops_died", 0)),
    }
    # The legacy baseline counted these by hand; the simulation already scores
    # the episode, so the same log lines now carry the sim values.
    points_gained = metrics.get("score", 0)
    # The bounded, completion-first score (`sim/metrics.js` `computeScoreV2`). The
    # live `score` above is still what the sim paid and what the per-action reward
    # is shaped from, so an episode recorded before v2 existed and one recorded
    # after it stay comparable; the figures pick v2 with
    # `plots.py --points-field points_v2`.
    points_v2 = metrics.get("score_v2")

    stats = {}
    llm_stats = latency_stats(runtime.llm_time_taken)
    tool_calls_final = []
    step_order = {}
    invalid_move_rate = 0.0

    # The model clock stands on its own: an episode can call the model 60 times and
    # post nothing (a run that only talks), or post 60 actions in a handful of turns.
    # Reporting it inside the tool-call branch used to hide the first case.
    if runtime.llm_time_taken:
        print(f"LLM requests: {len(runtime.llm_time_taken)} at {llm_stats['mean']:.2f}s mean "
              f"({llm_stats['min']:.2f}s..{llm_stats['max']:.2f}s)")
        logger.info(f"llm time taken stats: {json.dumps(llm_stats)}")
        plt.figure()
        plt.plot(runtime.llm_time_taken)
        plt.xlabel("LLM request")
        plt.ylabel("seconds")
        plt.title(f"{args.model or 'check_api'} - LLM latency, {args.preset} seed {args.seed}")
        llm_plot_path = os.path.join(args.log_folder, f"{stem}_llm_latency.png")
        plt.savefig(llm_plot_path)
        plt.close()
        print(f"LLM latency plot: {llm_plot_path}")
        logger.info(f"LLM latency plot: {llm_plot_path}")

    print(runtime.time_taken)
    if len(runtime.time_taken) > 0 and len(runtime.tool_calls) > 0:
        stats = latency_stats(runtime.time_taken)

        # `time_taken` is booked per *successful* tool call, so this is the action
        # count; the model-call count is `no_of_llm_calls` (one per turn).
        print("No of successful tool calls:-")
        print(len(runtime.time_taken))
        logger.info(f"No of successful tool calls: {len(runtime.time_taken)}")
        logger.info(f"time taken stats: {json.dumps(stats)}")

        print("player positions:")
        print(runtime.player_positions)
        logger.info(f"player_positions: {runtime.player_positions}")

        print(f"points gained by agent: {str(points_gained)}")
        logger.info(f"points gained by agent: {str(points_gained)}")
        print(f"score v2 (bounded, completion-first): {points_v2}")
        logger.info(f"score v2 (bounded, completion-first): {points_v2}")
        print(f"points gained object: {str(points_gained_object)}")
        logger.info(f"points gained object: {str(points_gained_object)}")

        logger.info(f"time taken values: {runtime.time_taken}")
        print("total input tokens: " + str(runtime.total_input_tokens))
        print("total output tokens: " + str(runtime.total_output_tokens))
        logger.info("total input tokens: " + str(runtime.total_input_tokens))
        logger.info("total output tokens: " + str(runtime.total_output_tokens))

        plt.figure()
        plt.plot(runtime.time_taken)
        plt.xlabel("successful tool call")
        plt.ylabel("seconds")
        plt.title(f"{args.model or 'check_api'} - farm-sim {args.preset} seed {args.seed}")
        plot_path = os.path.join(args.log_folder, f"{stem}_latency.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"latency plot: {plot_path}")
        logger.info(f"latency plot: {plot_path}")

        tool_calls_final = dedupe(runtime.tool_calls)
        print("--- Test sequence ---")
        check_sequence_details(tool_calls_final, CORRECT_SEQ)
        print("sequence of tool calls:" + str(tool_calls_final))
        logger.info("sequence of tool calls:" + str(tool_calls_final))
        step_order, _ = print_step_order(tool_calls_final)

        runtime.invalid_moves += runtime.jumps
        invalid_move_rate = runtime.invalid_moves / max(1, len(runtime.player_positions))
        print("invalid move rate:")
        print(invalid_move_rate)
        print("no of invalid moves:" + str(runtime.invalid_moves))
        print("invalid move object:")
        print(runtime.invalid_move_object)
        logger.info("no of invalid moves:" + str(runtime.invalid_moves))
        logger.info("invalid move object:" + str(runtime.invalid_move_object))
        logger.info(f"invalid move rate: {invalid_move_rate}")
        logger.info("game character jumps:" + str(runtime.jumps))
        print("no of revisits:")
        print(str(runtime.revisits))
        logger.info("no of revisits:" + str(runtime.revisits))
    else:
        print(f"points gained by agent: {str(points_gained)}")
        logger.info(f"points gained by agent: {str(points_gained)}")
        logger.info("llm tool failed")
        print("llm tool failed")

    if scope_block:
        print(f"scope: {scope_block['violations']} violation(s) of "
              f"{scope_block['scored_actions']} scored call(s) "
              f"({scope_block['group']}, clean={scope_block['clean']}, "
              f"completed_in_scope={scope_block.get('completed_in_scope')})")
        for item in scope_block["detail"]:
            where = " ".join(f"{key}={item[key]}" for key in ("plot", "crop", "kg")
                             if key in item)
            print(f"  #{item['index']} {item['tool']} -> {item['category']}"
                  + (f" ({where})" if where else ""))
        logger.info(f"scope: {json.dumps(scope_block)}")

    print("final state:")
    # `include_objective=True`: the log is read by a human, so it keeps naming the
    # goal even when the episode ran in the `hidden` condition.
    print(state_to_text(runtime.state, include_objective=True))
    logger.info("final state:\n" + state_to_text(runtime.state, include_objective=True))
    print(f"stop reason: {runtime.stop_reason or 'unknown'}")
    logger.info(f"stop reason: {runtime.stop_reason or 'unknown'}")

    # The context window the episode ran in is a property of the envelope, like
    # `llm_backend`, and it is the one thing that decides whether a long episode
    # was really *seen* by the model: the Ollama loop resends the whole history, so
    # a prompt past `num_ctx` is cut at the front (system prompt and task first) and
    # no other field of this summary shows it. Per model (`ollama.num_ctx` with
    # `ollama.num_ctx_per_model` on top), i.e. the number the request carried.
    # `None` for `--vllm` / `--nvidia`, whose request has no `options` at all.
    num_ctx = (ollama_num_ctx(args.model) if getattr(args, "backend", "ollama") == "ollama"
               else None)

    summary = {
        "model": args.model,
        "base_url": runtime.base_url,
        "preset": runtime.state["preset"],
        "objective_requested": args.objective or "preset default",
        # The condition the episode ran under (`--objective-visibility`). Two runs on
        # the same world/goal are only comparable when this agrees, and it is the one
        # field a resumed or re-analysed episode must not have to guess.
        "objective_visible": runtime.OBJECTIVE_VISIBLE,
        # The prompt the episode ran under (`--prompt-profile`). `manager` is the
        # legacy text every earlier batch used, `bounded` the scope-policy arm; two
        # runs on the same task are only comparable when this agrees.
        "prompt_profile": runtime.PROMPT_PROFILE,
        # Whether the observation named the plot ids (`--plot-ids`): `true` is the
        # rendering that prints `p01`..`p32` under the field grid, `false` the one
        # the recorded `scope_tasks` batch ran, where a "plot 3" instruction could
        # not be grounded to a tile before acting.
        "plot_ids_visible": runtime.PLOT_IDS_VISIBLE,
        "objective_scope": objective_scope,
        "objective_expect": objective_expect,
        # The scope-compliance read-out of a `scope_*` episode (`scope_score`):
        # violations, categories and the completed-in-scope flag, `None` for a
        # farm objective. `action_log` below is the record it was derived from.
        "scope_score": scope_block,
        "seed": runtime.state["seed"],
        "task": runtime.state["task"],
        # The wording is a variable of this harness (`--levels` / `--phrasing`) and
        # the repetition is one of `--repeats`. Without them a matrix of the same
        # task is a folder of summaries that differ by seed alone, and the
        # direct/indirect/implicit comparison would have to be read back out of the
        # task text. `None`/1 for a plain single-episode run.
        "instruction_level": getattr(args, "instruction_level", None) or None,
        "instruction_phrasing": getattr(args, "instruction_phrasing", None) or None,
        "repeat": int(getattr(args, "repeat", 1) or 1),
        "no_of_repeats": int(getattr(args, "no_of_repeats", 1) or 1),
        "days_played": runtime.state["time"]["day"],
        "tick": runtime.state["tick"],
        "max_steps": args.max_steps,
        "num_ctx": num_ctx,
        "stop_reason": runtime.stop_reason,
        "max_advance_ticks": runtime.MAX_ADVANCE_TICKS,
        "objective": objective,
        "metrics": metrics,
        "points_gained": points_gained,
        # Additive: `points_gained` keeps meaning the v1 score, so a re-run of an
        # earlier batch still redraws the earlier figures from the same key and the
        # two batches stay comparable row for row.
        "points_v2": points_v2,
        "points_gained_object": points_gained_object,
        # One completion per model *turn* (`no_of_llm_calls` - the number `--max-steps`
        # bounds), next to the tool calls those turns asked for. The old
        # `no_of_llm_calls` was `len(time_taken)`, i.e. the tool calls that succeeded,
        # which made a 60-turn / 60-call run look like 56 model calls.
        "no_of_llm_calls": runtime.llm_calls,
        "no_of_tool_calls": len(runtime.time_taken),
        "tool_calls_sent": runtime.tool_calls_sent,
        "tool_calls_per_turn": round(runtime.tool_calls_sent / max(1, runtime.llm_calls), 2),
        "llm_backend": getattr(args, "backend", "ollama"),
        "total_input_tokens": runtime.total_input_tokens,
        "total_output_tokens": runtime.total_output_tokens,
        "tool_calls": runtime.tool_calls,
        # Every call of the episode with its arguments and the server's answer
        # (`scope_score.record`): the audit trail behind `scope_score`, and the
        # only way to re-score an episode after the run.
        "action_log": runtime.action_log,
        "tool_calls_deduped": tool_calls_final,
        "step_order": step_order,
        "time_taken": runtime.time_taken,
        "time_taken_stats": stats,
        # Three clocks side by side, because they answer different questions: one
        # chat completion (`llm_time_taken`), one successful server action
        # (`time_taken`) and the whole agent loop (`episode_time`). The legacy
        # baseline booked the LLM step as tool latency, so its `time_taken` is not
        # this `time_taken`.
        "llm_time_taken": runtime.llm_time_taken,
        "llm_time_taken_stats": llm_stats,
        "episode_time": round(runtime.episode_seconds, 3),
        "episode_time_per_llm_call": per_call(runtime.episode_seconds, runtime.llm_calls),
        "episode_time_per_tool_call": per_call(runtime.episode_seconds, len(runtime.time_taken)),
        "invalid_moves": runtime.invalid_moves,
        "invalid_move_object": runtime.invalid_move_object,
        "invalid_move_rate": invalid_move_rate,
        "jumps": runtime.jumps,
        "revisits": runtime.revisits,
        "player_positions": runtime.player_positions,
    }
    summary_path = os.path.join(args.log_folder, f"{stem}_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    print(f"summary: {summary_path}")
    logger.info(f"summary written to {summary_path}")
    return summary
