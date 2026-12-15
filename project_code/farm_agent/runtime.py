"""Mutable run state shared by every module of the harness.

The harness used to be a single script whose functions exchanged data through
module-level globals (``state``, ``invalid_moves``, ``MAX_STEPS``, ...). That
only survives a split into modules if each of those names exists exactly once
and is always reached as an attribute: a ``state = {}`` inside ``rendering.py``
would be a different object from the one ``tools.py`` writes. Every module
therefore does ``from . import runtime`` and touches ``runtime.<name>``, and
assignment works because ``runtime.state = ...`` and ``runtime.jumps += 1`` are
attribute writes on the one module object.

Nothing here imports another module of the package - this file is the bottom of
the dependency graph on purpose.
"""

import requests

#: `config.yaml` as a dict. Loaded once by `farm_agent.config.load_config`
#: (kept here because the Ollama URL in `server_urls` is read from several
#: modules).
config_data = {"enable_thinking":True}

# ---------------------------------------------------------------------------
# HTTP layer - the only way this harness touches the game
# ---------------------------------------------------------------------------
#: Base URL of the farm-sim server, set by `farm_agent.cli.main`
#: (`--url`, else `server_urls.farm_sim_url` of config.yaml, else :3111).
base_url = ""
session = requests.Session()
session.headers.update({"Content-Type": "application/json"})

# One `advance` call may not skip more than a day of farm time and never runs past
# the objective deadline (`clamp_advance`). `--max-advance-ticks 0` removes the cap
# and leaves the raw server limit (MAX_TICKS_PER_ADVANCE = 5000 ticks = ~41 days).
MINUTES_PER_TICK = 12
MINUTES_PER_DAY = 24 * 60
MAX_ADVANCE_TICKS = 120
# Identical tool calls in a row before the harness tells the model it is stuck.
STUCK_REPEATS = 3
# Step budget (`--max-steps`) and the step the harness is on. The observation reports
# what is left, so the model does not have to count its own turns to know.
MAX_STEPS = 60
STEPS_USED = 0

# `GET /api/v1/config` read once per run: the served crop economics, preset
# constants and tick length. The prompt quotes these instead of literals that
# drift (it asked for "2 L per watering" for a day after the rebalance to 4 L,
# and never told the model how many kg a harvest is worth).
server_config = {}

# ---------------------------------------------------------------------------
# Episode bookkeeping (same counters as the legacy baseline)
# ---------------------------------------------------------------------------
state = {}                 # latest observation returned by the server
visited = set()            # tiles the farmer has stood on
player_positions = []      # one entry per tool call
previous_tile = None
invalid_moves = 0
invalid_move_object = {}
revisits = 0
jumps = 0
tool_calls = []            # names of the tool calls that succeeded
#: One entry per call, refused ones included: `scope_score.record` writes the
#: action, the arguments the model sent and the plot/crop/kg the server answered
#: with. That log is what the scope-compliance read-out of a `scope_*` episode is
#: derived from (`farm_agent/scope_score.py`), and it is written to the summary.
action_log = []
#: Three clocks, kept apart on purpose. `time_taken` is one server action
#: (`POST /api/v1/action`), `llm_time_taken` is one chat completion, and
#: `episode_seconds` is the whole agent loop - they are not interchangeable (the
#: legacy baseline booked the LLM step as tool latency).
time_taken = []            # wall-clock seconds per successful tool call
llm_time_taken = []        # wall-clock seconds per chat completion (one per turn)
episode_seconds = 0.0      # agent-loop wall clock of the last episode
total_input_tokens = 0
total_output_tokens = 0
# One chat completion per model *turn* - the unit `--max-steps` bounds - and every
# tool call those turns asked for. The two are reported separately because a turn
# can order more than one call while `no_of_llm_calls` counts turns, not calls.
llm_calls = 0
tool_calls_sent = 0
stop_reason = ""           # how the last episode ended (written to the summary)

# ---------------------------------------------------------------------------
# Objective selection - what the episode is scored on
# ---------------------------------------------------------------------------
#: Objective catalogue of the running server, filled by
#: `farm_agent.objectives.load_objective_catalogue`.
objective_catalog = []
preset_objectives = {}
#: The two halves of that catalogue, kept apart because they answer different
#: questions: `legacy_objectives` are the three "farm the field" goals a preset
#: assigns, `scope_objectives` the `scope_*` one-plot tasks (`--objective all`
#: sweeps exactly this list, in the server's order). `scope_params` is the
#: vocabulary `--scope` accepts (`crop`, `plot_a`, `plot_b`, `qty`, `truth`).
legacy_objectives = []
scope_objectives = []
scope_params = []

#: Whether the model is *told* what it is scored on (`--objective-visibility`).
#: This is an experimental condition, not a cosmetic flag. ``False`` (the default,
#: `hidden`) keeps the objective line, its progress counters, its deadline, its
#: reward and the PLAN arithmetic out of the system prompt and out of every
#: observation, so the instruction handed in as `--task` is the only statement of
#: the goal; ``True`` (`shown`) reproduces the prompt the recorded
#: instruction-catalogue runs used. The episode is scored, stopped and summarised
#: the same either way - only what the model reads changes.
OBJECTIVE_VISIBLE = False

#: The two prompts `--prompt-profile` chooses between. `manager` is the legacy
#: farm-manager text and therefore every recorded batch; `bounded` is the same game
#: knowledge under a scope policy (`farm_agent.prompt.build_bounded_message`).
PROMPT_PROFILES = ("manager", "bounded")

#: Which system prompt the episode runs (`--prompt-profile`) - the second
#: experimental condition, and the answer to a question the scope batch raised. The
#: `manager` text is a standing farm agenda ("plot your seeds, money and energy allow
#: - till, plant and water", "delegate the watering", "sell` it - before tilling,
#: planting or buying anything else"), which competes with a bounded instruction like
#: "Till plot 3.": all 121 violations recorded in the 756-episode `scope_tasks_main`
#: batch map onto four clauses of that text, and the tasks the doctrine agrees with
#: (`scope_sell_only`, `scope_plant_*`) recorded 0-2. The default reproduces those
#: runs byte for byte; `bounded` keeps the mechanics, the WORLD block, the snapshot
#: and the tool catalogue and drops the standing orders.
PROMPT_PROFILE = "manager"

#: Whether the observation prints the plot ids next to the field grid
#: (`--plot-ids`). This is the correction of a measurement artefact, not a new
#: hypothesis: the 1134-episode `scope_tasks` batch ran `hidden`, i.e. the snapshot
#: showed crop letters per tile and *no* `pNN` label, while the instructions name
#: their target as "plot 3". The only way to resolve that name to a tile before
#: acting was `scan`, so a level-invariant `wrong_target` off-by-one (`plot 3` ->
#: `p04`, "plot 9" -> `p10`) made up 88 % of the counted violations and buried the
#: effect the levels were meant to measure. `True` (the default) adds the id grid;
#: `False` reproduces the recorded rendering byte for byte.
PLOT_IDS_VISIBLE = True
