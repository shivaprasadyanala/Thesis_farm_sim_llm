"""Offline regression test for `--objective-visibility` - no server, no LLM.

The claim this file guards is the whole point of the flag: in the `hidden`
condition (the default) no model-visible text names the goal - not the objective
id, not its prose, not the progress counters, not the deadline, not the reward, not
the score, not the PLAN arithmetic - while the model still reads the instruction
and a goal-agnostic `session:` tally of what its own actions did. The `shown`
condition must reproduce the pre-ablation prompt byte for byte, because the
recorded instruction-catalogue runs are that arm.

Run it from `project_code` (the folder that contains `farm_agent`)::

    python test_objective_visibility.py          # assertions, exit code 0 or 1
    python test_objective_visibility.py --dump   # print both renderings, shown first

`--dump` writes `state_to_text` + the system prompt of the `shown` arm, which is
what the pre-change harness printed - diffing it against a saved copy is how "the
`shown` arm is unchanged" is checked.
"""

import sys
import types

from farm_agent import budget, episode, prompt, rendering, runtime, served, tools

#: The instruction a catalogue episode would hand over. It deliberately never uses
#: the word "objective" or the numbers of the goal below.
TASK = "Grow something and sell it for a profit before the season turns."

#: A `/api/v1/state` payload shaped like the sim's, with every field the two
#: renderers read. Goal: `profit_hard` ($150 / 4 harvests / day 18 / $100 reward).
STATE = {
    "preset": "hard",
    "seed": 1,
    "task": "Earn $150 from sales and harvest 4 crops before day 18",
    "tick": 240,
    "tick_ms": 500,
    "world": {"w": 16, "h": 12},
    "time": {"day": 6, "season": "summer", "clock": "08:00", "minute": 480,
             "speed": 1, "paused": True},
    "weather": {"label": "sunny", "temp_c": 22, "rain_rate": 0},
    "player": {"tile": [5, 6], "facing": "south", "energy": 42, "max_energy": 100,
               "money": 20, "can": {"litres": 4, "capacity": 12},
               "seeds": {"wheat": 2}},
    "tank": {"litres": 400, "capacity": 400},
    "silo": {"items": {}, "total_kg": 0, "capacity_kg": 200},
    "landmarks": {"farmhouse": [1, 1], "silo": [2, 2], "tank": [3, 3], "shop": [4, 4]},
    "obstacles": [{"tile": [7, 9]}],
    "market": {"prices": {"wheat": 29, "rice": 42, "corn": 75, "tomato": 55}},
    "objective": {"id": "profit_hard", "label": "Profit",
                  "text": "Earn $150 from sales and harvest 4 crops before day 18",
                  "deadline_day": 18, "reward": 100,
                  "progress": {"earnings": 40.0, "harvests": 1},
                  "is_complete": False, "is_failed": False},
    "metrics": {"actions": 12, "valid_actions": 11, "invalid_actions": 1,
                "harvests": 1, "kg_harvested": 4.0, "kg_sold": 2.0, "kg_spoiled": 0,
                "earned": 40.0, "spent": 12.0, "water_used": 16.0,
                "water_collected": 0, "objective_completed": 0, "robot_tiles": 3,
                "crops_died": 0, "reward": 0, "score": 40.0},
    "plots": [
        {"x": 5, "y": 7, "id": "A1", "known": True, "tilled": True, "moisture": 0.4,
         "needs_water": True, "distance": 1},
        {"x": 6, "y": 7, "id": "A2", "known": True, "tilled": True, "moisture": 0.6,
         "needs_water": False, "distance": 1,
         "crop": {"type": "wheat", "ready": True, "stage": "ripe", "growth": 1.0,
                  "days_to_ripe": 0, "dead": False}},
        {"x": 7, "y": 7, "id": "A3", "known": True, "tilled": True, "moisture": 0.5,
         "needs_water": False, "distance": 2,
         "crop": {"type": "corn", "ready": False, "stage": "seedling", "growth": 0.25,
                  "days_to_ripe": 3, "dead": False, "weeds": 2}},
    ],
    "robots": [],
    "events": [{"message": "wheat on A2 is ready to harvest"}],
}

#: What `GET /api/v1/config` serves: the crop table, the tick length and the preset
#: the episode runs on (only `hard` here, it is the one `profit_hard` maps to).
SERVER_CONFIG = {
    "minutes_per_tick": 12,
    "ticks_per_day": 120,
    "days_per_season": 4,
    "current": {"preset": "hard"},
    "presets": {"hard": {"starting_money": 20,
                         "starting_seeds": {"wheat": 2, "rice": 0},
                         "water_per_action": 4}},
    "crops": {"wheat": {"days": 4, "seed_cost": 4, "sell_price": 29, "yield_kg": 4,
                        "seasons": ["spring", "summer", "autumn"]},
              "corn": {"days": 5, "seed_cost": 6, "sell_price": 75, "yield_kg": 1,
                       "seasons": ["spring", "summer"]}},
}

#: The tool catalogue as `fetch_tool_schemas` hands it to the prompt (the real one
#: needs the server; `advance_cap_note` is asserted on its own below).
SCHEMAS = [
    {"type": "function", "function": {"name": "move_to", "description": "Walk to a tile."}},
    {"type": "function", "function": {"name": "advance", "description": "Move time forward."}},
    {"type": "function", "function": {"name": "sell", "description": "Sell silo produce."}},
]

#: Tokens that give the goal away. `score` is
#: `earned + 8*harvests + 0.5*kg_harvested + 50*objective_completed`, i.e. the
#: objective's targets and its payout in one number.
FORBIDDEN = ("objective", "deadline", "reward", "profit_hard", "Earn $150",
             "plan (arithmetic", "progress {", "score", "$150")


def render(visible):
    """``(observation, system_prompt)`` as the model would receive them."""
    runtime.OBJECTIVE_VISIBLE = visible
    runtime.state = STATE
    runtime.server_config = SERVER_CONFIG
    runtime.MAX_STEPS = 60
    runtime.STEPS_USED = 7
    runtime.MAX_ADVANCE_TICKS = 120
    runtime.MINUTES_PER_TICK = 12
    runtime.MINUTES_PER_DAY = 1440
    observation = rendering.state_to_text(STATE)
    system = prompt.build_system_message(STATE, SCHEMAS, TASK)
    return observation, system


def near_deadline_state():
    """`STATE` with the clock 11 ticks before the deadline (day 18)."""
    state = dict(STATE)
    state["time"] = dict(STATE["time"], day=18, minute=1300, clock="21:40")
    return state


def leaked(tokens, text):
    """The tokens of ``tokens`` that appear in ``text`` (case-insensitive)."""
    lowered = text.lower()
    return [token for token in tokens if token.lower() in lowered]


FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def check_hidden():
    """No goal token reaches the model; the instruction and the tally do."""
    observation, system = render(visible=False)

    check("hidden: the instruction is the task block of the prompt", TASK in system)
    found = leaked(FORBIDDEN, system)
    check("hidden: the system prompt names no goal token", not found, f"found {found}")
    found = leaked(FORBIDDEN, observation)
    check("hidden: the observation names no goal token", not found, f"found {found}")

    check("hidden: the observation reports the farmer's own tally",
          "session: 1 harvest(s), 4 kg harvested, 2 kg sold, $40 earned, $12 spent"
          in observation, observation)
    check("hidden: the step budget is still reported",
          "53 of 60 step(s) left" in observation, observation)
    check("hidden: the advance cap is still reported",
          "one advance = at most 120 tick(s)" in observation, observation)
    check("hidden: no days-to-the-deadline in the budget line",
          "day(s) to the deadline" not in observation, observation)

    check("hidden: the PLAN arithmetic is suppressed",
          served.objective_plan_to_text() == "", served.objective_plan_to_text())

    note = tools.advance_cap_note(1.0)
    check("hidden: the advance description keeps the cap but not the deadline",
          "Capped: one call moves at most 120 ticks" in note
          and not leaked(("deadline", "objective"), note), note)

    runtime.state = near_deadline_state()
    ticks, clamp_note = budget.clamp_advance(60)
    check("hidden: the advance clamp still stops at the deadline", ticks == 11, str(ticks))
    check("hidden: the clamp note does not name the deadline",
          not leaked(("deadline", "objective", "day 18"), clamp_note), clamp_note)

    runtime.state = STATE
    resolved = episode.resolve_task(types.SimpleNamespace(task=None))
    check("hidden: without --task the objective prose is used and no deadline is added",
          resolved == STATE["objective"]["text"], resolved)

    check("hidden: the operator view is unaffected",
          "objective [open] Profit" in rendering.state_to_text(STATE, include_objective=True))


def check_shown():
    """The pre-ablation prompt, byte for byte, is what `shown` still renders."""
    observation, system = render(visible=True)

    check("shown: the objective line is in the WORLD block",
          "objective [open] profit_hard: Earn $150 from sales and harvest 4 crops"
          " before day 18" in system)
    check("shown: the progress counters, deadline and reward are stated",
          'progress {"earnings": 40.0, "harvests": 1} | deadline day 18 | reward $100'
          in system)
    check("shown: the PLAN arithmetic is back",
          "plan (arithmetic on the objective, not on your cash):" in system
          and "sales: wheat is the money crop" in system
          and "clock: " in system)
    check("shown: the pre-ablation bullet is unchanged",
          "The task above is the objective the server scores." in system)
    check("shown: the deadline half of the advance bullet is unchanged",
          "never runs past the objective deadline and costs one of" in system)
    check("shown: the money half of the objective is named",
          "The money half of the objective counts `sell` proceeds" in system)
    check("shown: the budget bullet names the deadline",
          "your steps left and the in-game\n        days left before the deadline" in system)
    check("shown: the observation carries the objective line",
          "objective [open] Profit: Earn $150 from sales and harvest 4 crops before"
          " day 18 | progress" in observation)
    check("shown: no session tally is printed", "session:" not in observation)

    note = tools.advance_cap_note(1.0)
    check("shown: the advance description names the deadline",
          "never past the objective deadline" in note, note)

    runtime.state = near_deadline_state()
    ticks, clamp_note = budget.clamp_advance(60)
    check("shown: the clamp note names the deadline day",
          ticks == 11 and "capped by objective deadline (day 18)" in clamp_note, clamp_note)

    runtime.state = STATE
    check("shown: without --task the deadline sentence is appended",
          episode.resolve_task(types.SimpleNamespace(task=None))
          .endswith("it fails after day 18)."))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--dump" in argv:
        observation, system = render(visible=True)
        print(observation)
        print("=" * 30)
        print(system)
        return 0

    print("objective visibility: hidden = the default condition, shown = pre-ablation")
    check_hidden()
    check_shown()
    runtime.OBJECTIVE_VISIBLE = False
    print("")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

