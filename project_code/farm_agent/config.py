"""`config.yaml`, the command line and the log file."""

import argparse
import logging
import os
import sys

import yaml

from . import runtime

#: Folder that holds this harness (``.../project_code``): `config.yaml` is read
#: from here, while `--log-folder` stays relative to the working directory - the
#: same two anchors the single-file script used.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

logger = logging.getLogger(__name__)

#: Default task text handed to the model. `None` means "use the objective this
#: preset assigns" (`game/phaser_test/farm_sim/sim/systems/objective.js`), so the
#: prompt always asks for exactly what the server scores:
#:   easy   -> starter_easy    "Plant 2 crops and keep them watered."
#:   normal -> harvest_normal  "Harvest 3 crops before the end of day 10."
#:   hard   -> profit_hard     "Earn $150 from sales and harvest 4 crops before day 18."
#: `--objective <id>` replaces the goal while keeping the preset's world, and
#: `--task` only rewrites the instruction text (the objective stays authoritative).
DEFAULT_TASK = None

#: Step budget when `--max-steps` is not given. The two kinds of objective need
#: very different budgets: a legacy farm goal is a multi-day errand (the recorded
#: `hard` critical path was 54 steps), while a `scope_*` task is *a walk plus one
#: action on one plot* - 2 calls for a single field act, 4 for watering (the can
#: starts empty), 5 for till+plant (the seed pouch starts empty too) - so the
#: shortest solution is 2-8 calls and 15 steps leaves room to look before acting
#: without inflating the cost of a sweep. An explicit `--max-steps` always wins,
#: whichever objective the run scores.
DEFAULT_MAX_STEPS = 60
SCOPE_MAX_STEPS = 15


def parse_scope_params(values):
    """`--scope crop=wheat --scope qty=5` (or `--scope crop=wheat,qty=5`) -> dict.

    Values stay strings on purpose: the server owns the vocabulary (`SCOPE_PARAMS`
    in `sim/systems/scope_objectives.js`), normalizes `plot 3`/`p3`/`p03` to the
    same plot and coerces `qty` to a number itself, so a second conversion here
    could only disagree with it. A pair without `=` is a mistake in the command
    line rather than a value the server could reject usefully, so it raises
    `ValueError` and `parse_args` turns that into a usage error.
    """
    params = {}
    for chunk in values or []:
        for pair in str(chunk).split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(f"expected KEY=VALUE, got {pair!r}")
            key, value = pair.split("=", 1)
            key, value = key.strip(), value.strip()
            if not key:
                raise ValueError(f"expected KEY=VALUE, got {pair!r}")
            params[key] = value
    return params


def resolve_max_steps(explicit, is_scope_objective):
    """The step budget of one episode: `--max-steps`, else 60 farm / 15 scope.

    Takes the flag's raw value rather than `args` so a multi-episode run
    (`--objective all`) can resolve the budget per task and still tell an explicit
    `--max-steps` from the default it wrote back into `args` on the previous one.
    """
    if explicit is not None:
        return int(explicit)
    return SCOPE_MAX_STEPS if is_scope_objective else DEFAULT_MAX_STEPS


def read_config(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)  # safe_load prevents code execution
            return config
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error reading file: {e}")
        sys.exit(1)


def load_config(file_path=None):
    """Read `config.yaml` into `runtime.config_data`; called once from `main`."""
    path = file_path or os.path.join(BASE_DIR, "config.yaml")
    runtime.config_data = read_config(path) or {}
    return runtime.config_data


def ollama_url():
    """`server_urls.ollama_url` of config.yaml (None when the key is missing)."""
    return (runtime.config_data.get("server_urls") or {}).get("ollama_url")


#: The two OpenAI-compatible blocks of config.yaml. `--vllm` is the vLLM behind the
#: DGX proxy, `--nvidia` the hosted NIM endpoint; both answer `/v1/chat/completions`
#: with `choices[0].message`, so `agent.run_agent_openai` is written once and only the
#: four values below differ per backend.
OPENAI_BLOCKS = ("vllm", "nvidia")


def openai_config(backend="vllm"):
    """`vllm:` or `nvidia:` block of config.yaml ({} when the key is missing)."""
    return runtime.config_data.get(backend) or {}


def openai_base_url(backend="vllm"):
    """`<backend>.base_url` without a trailing slash ('' when the key is missing)."""
    return str(openai_config(backend).get("base_url") or "").rstrip("/")


def openai_api_key(backend="vllm"):
    """`<backend>.api_key`; the OpenAI SDK wants *some* key, even a placeholder."""
    return openai_config(backend).get("api_key") or "EMPTY"


def openai_model(backend="vllm"):
    """`<backend>.model` - the served id, used when the flag comes without --model."""
    return openai_config(backend).get("model")


def openai_enable_thinking(backend="vllm"):
    """`<backend>.enable_thinking`: None means "send no chat_template_kwargs at all"."""
    return openai_config(backend).get("enable_thinking")


def ollama_config():
    """`ollama:` block of config.yaml ({} when the key is missing)."""
    return runtime.config_data.get("ollama") or {}


def ollama_keep_alive():
    """`ollama.keep_alive` - sent on every `/api/chat` request.

    `None` (the key is absent) sends nothing and leaves Ollama's own default (five
    idle minutes) in charge, which unloads the weights between two turns of a slow
    episode and charges the reload to the next `--llm-timeout`. `-1` keeps them
    loaded forever, `"24h"` for a day.
    """
    return ollama_config().get("keep_alive")


def ollama_think():
    """`ollama.think` - `false` skips the reasoning trace, `None` sends nothing.

    Same switch as `vllm.enable_thinking`, only as a plain field of `/api/chat`
    rather than a chat-template kwarg.
    """
    return ollama_config().get("think")


def ollama_num_ctx(model=None):
    """`ollama.num_ctx` for `model` - KV-cache size, put into the request's `options`.

    `ollama.num_ctx` is the window every model gets; `ollama.num_ctx_per_model`
    overrides it for the model ids it names, because one window does not fit the
    whole bench: the recorded `gpt-oss:20b` and `qwen3.8:27b` episodes ran past 65k
    (the 27B up to ~98k), while 65536 covers `gemma4:26b`, `nemotron-3-nano:4b` and
    `qwen3:8b` - and every extra token of window is KV-cache VRAM the smaller models
    would have to share. Called with the run's `--model`, so the summary can record
    what the episode actually used.

    `None`/`0` sends no options and lets the server pick its own default.
    """
    block = ollama_config()
    overrides = block.get("num_ctx_per_model") or {}
    if model:
        # `qwen3:8b` and `qwen3:8b:latest` are the same model to Ollama.
        name = str(model).strip()
        if name.endswith(":latest"):
            name = name[: -len(":latest")]
        for key in (name, str(model).strip()):
            value = overrides.get(key)
            if value is not None and int(value) > 0:
                return int(value)
    return block.get("num_ctx")


def llm_endpoint(args):
    """Where the run sends its prompts: NVIDIA NIM, the vLLM proxy or Ollama."""
    if args.backend != "ollama":
        return (openai_base_url(args.backend)
                or f"({args.backend}.base_url missing in config.yaml)")
    return ollama_url()


def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description="Agentic baseline for the farm simulation (farm-sim REST API).",
    )
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model name served by Ollama (required unless --check-api)")
    parser.add_argument("--url", type=str, default=None,
                        help="farm-sim base URL (default: config server_urls.farm_sim_url "
                             "or http://127.0.0.1:3111)")
    parser.add_argument("--preset", type=str, default="easy",
                        choices=["easy", "normal", "hard"], help="difficulty preset of the episode")
    parser.add_argument("--objective", type=str, default=None,
                        help="objective id from the server (see --list-objectives), e.g. "
                             "starter_easy, harvest_normal, profit_hard or a scope_* task; "
                             "it replaces the goal only - the preset still chooses the "
                             "world. `all` runs every scope_* task the server publishes, "
                             "one fresh episode each (default: the objective the preset "
                             "assigns)")
    # Scope-task parameters. Every one of them has a default on the task itself
    # (`sim/systems/scope_objectives.js` `DEFAULT_SCOPE`), so `--objective
    # scope_sell_only` alone is a complete command; `--scope` only overrides the
    # parameters of that default task.
    parser.add_argument("--scope", "--scope-params", dest="scope", action="append",
                        default=None, metavar="KEY=VALUE",
                        help="override a parameter of a scope_* objective; repeatable or "
                             "comma separated, e.g. --scope crop=corn --scope qty=8. "
                             "Known keys: crop, plot_a, plot_b, qty, truth ("
                             "--list-objectives prints them per task). Anything omitted "
                             "keeps the task's own default, so the flag is optional")
    parser.add_argument("--list-objectives", action="store_true",
                        help="print the objective catalogue of the server and exit")
    parser.add_argument("--seed", type=int, default=1, help="world seed of the episode")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK,
                        help="task text given to the model and stored in the sim "
                             "(default: the objective the preset assigns)")
    # The wording of the instruction as a controlled variable (`--levels`) and the
    # number of episodes per cell (`--repeats`). Both default to "one episode, whose
    # sentence is --task or the objective's own prose", so existing commands are
    # unchanged: the two flags can only add episodes, never rewrite one.
    parser.add_argument("--levels", "--level", dest="levels", type=str, default=None,
                        metavar="LEVELS",
                        help="run the task's instruction at one or more directness levels "
                             "of Indirect_instructions.py: direct, indirect, implicit, or "
                             "`all`. One episode per (level, phrasing): same objective, same "
                             "world, only the wording differs, so the levels are comparable "
                             "(default: no level sweep, the wording is --task or the "
                             "objective's own prose)")
    parser.add_argument("--phrasing", type=str, default="1", metavar="P",
                        help="which phrasing(s) of a level to use: 1, 2, 3, a comma list or "
                             "`all` (default 1; only meaningful with --levels)")
    parser.add_argument("--repeats", type=int, default=1, metavar="N",
                        help="episodes per (task, level, phrasing); repeat r runs seed "
                             "--seed + r - 1, so every wording of one cell is scored on the "
                             "same worlds (default 1)")
    # The ablation switch. `hidden` is the default because the harness used to
    # restate the goal on every turn (objective line, progress counters, deadline,
    # reward, PLAN arithmetic, `budget:` deadline, two nudge messages), which made an
    # instruction-understanding experiment measure the prompt instead of the
    # instruction. `shown` reproduces the prompt the recorded runs used.
    parser.add_argument("--objective-visibility", type=str, default="hidden",
                        choices=["hidden", "shown"],
                        help="whether the model is told the goal the server scores: "
                             "'hidden' (default) leaves the --task instruction as the "
                             "only statement of the goal (no objective line, progress, "
                             "deadline, reward or PLAN arithmetic; a goal-agnostic "
                             "`session:` counter line is printed instead), 'shown' "
                             "restores the pre-ablation prompt. Scoring, stopping and "
                             "the summary are the same either way")
    # The second condition of the same experiment: *which* prompt states the job.
    # `manager` is the farm-manager text - and therefore every recorded batch - while
    # `bounded` casts the model as the executor of the `--task` instruction. Both
    # carry the same mechanics, WORLD block, snapshot and tool catalogue, so a
    # two-arm comparison differs in the standing orders and in nothing else.
    parser.add_argument("--prompt-profile", type=str, default="manager",
                        choices=list(runtime.PROMPT_PROFILES), dest="prompt_profile",
                        help="which system prompt the episode runs: 'manager' "
                             "(default) is the legacy farm-manager text every recorded "
                             "batch used, i.e. a general farm strategy that can compete "
                             "with a bounded --task; 'bounded' casts the model as the "
                             "executor of the instruction and puts everything the "
                             "instruction does not name out of scope. Recorded as "
                             "`prompt_profile` in every summary and in the log")
    # The label-grounding condition. `shown` (the default) prints the plot ids
    # (`p01`..`p32`) under the field grid, so a scope instruction's "plot 3" can be
    # matched to `p03` before any action; `hidden` is the rendering of the recorded
    # `scope_tasks` batch, where the ids only appeared in a `scan` reply or in a
    # `worked plots` line after acting (and 88 % of the counted violations were the
    # resulting `plot 3` -> `p04` off-by-one). Nothing else about the task, the
    # world or the scoring changes.
    parser.add_argument("--plot-ids", type=str, default="shown",
                        choices=["shown", "hidden"], dest="plot_ids",
                        help="whether the observation shows the plot ids: 'shown' "
                             "(default) adds a plot-id grid under the field grid and "
                             "says that the instruction's \"plot N\" is the id pNN; "
                             "'hidden' reproduces the snapshot of the recorded scope "
                             "batch, which named no plot id at all. Recorded as "
                             "`plot_ids_visible` in every summary and in the log")
    # The wording of the episode when a batch hands the sentence over as `--task`
    # (`instruction_catalogue --objective`): the level and the 1-based phrasing then
    # travel as labels instead of being re-parsed out of the artefact stem, which is
    # why the recorded 1134 scope summaries all read `instruction_level: null`.
    # A `--levels` run sets both from the catalogue itself (`cli.main`).
    parser.add_argument("--instruction-level", type=str, default=None,
                        dest="instruction_level", metavar="LEVEL",
                        help="label of the directness level this `--task` was taken "
                             "from (direct, indirect, implicit) - recorded in the "
                             "summary as `instruction_level`; a batch passes it, a "
                             "`--levels` run resolves it from the catalogue")
    parser.add_argument("--instruction-phrasing", type=int, default=None,
                        dest="instruction_phrasing", metavar="N",
                        help="1-based position of this `--task` in its level's prompt "
                             "list (`--phrasing`) - recorded in the summary as "
                             "`instruction_phrasing`")
    # 60, not 50: the recorded `hard` episode's critical path was 54 steps (plant
    # day 1 -> two corn harvests -> carry -> two `sell`s -> the second wheat
    # harvest -> its sale) and it ended at step 50 holding $167 of unsold produce,
    # four steps short. `normal` finishes in 30-45, so the extra headroom is only
    # spent on the preset that needs it. The default is per objective kind (see
    # `resolve_max_steps`): a `scope_*` task runs with 15 unless this flag says
    # otherwise, because it is a walk plus one action, not a two-week farm plan.
    parser.add_argument("--max-steps", type=int, default=None,
                        help=f"maximum number of LLM steps (default: {DEFAULT_MAX_STEPS} for "
                             f"the farm objectives, {SCOPE_MAX_STEPS} for a scope_* task)")
    parser.add_argument("--llm-timeout", type=float, default=300.0,
                        help="seconds to wait for one LLM reply (default 300). A turn of a "
                             "27B model over a crowded proxy - or the first turn after Ollama "
                             "evicted it - takes longer than the old 60 s, and a turn that "
                             "times out ends the episode as `llm_error`. `LLM_RETRIES` in "
                             "agent.py resends such a turn instead of losing the episode, so "
                             "a reload after eviction costs time but not the run")
    parser.add_argument("--log-folder", type=str,
                        default="../experiments/test_logs_baseline_farm_sim",
                        help="folder for the .log/.png/.json artefacts")
    parser.add_argument("--tag", type=str, default="", help="extra suffix for the artefact names")
    parser.add_argument("--no-reset", action="store_true",
                        help="keep the episode that is already running on the server")
    parser.add_argument("--reset-after", action="store_true",
                        help="start another fresh episode after the run (leaves the game clean)")
    parser.add_argument("--max-advance-ticks", type=int, default=120,
                        help="cap one `advance` call at this many ticks (120 = one in-game "
                             "day, 0 = no cap); the harness also never advances past the "
                             "objective deadline")
    parser.add_argument("--check-api", action="store_true",
                        help="skip the LLM and drive the API with a fixed script (smoke test)")
    llm = parser.add_mutually_exclusive_group()
    llm.add_argument("--vllm", action="store_true",
                     help="send the prompts to the OpenAI-compatible server in the "
                          "`vllm:` block of config.yaml instead of Ollama (model "
                          "defaults to `vllm.model` when --model is omitted)")
    llm.add_argument("--nvidia", action="store_true",
                     help="the same loop against the hosted NVIDIA NIM endpoint in the "
                          "`nvidia:` block of config.yaml (model defaults to "
                          "`nvidia.model` when --model is omitted)")
    args = parser.parse_args(argv)
    # Which of the three backends this run talks to. `--check-api` needs none, but the
    # summary records it either way, and `agent.run_agent_openai` reads it to pick the
    # config.yaml block it talks to.
    args.backend = "vllm" if args.vllm else "nvidia" if args.nvidia else "ollama"
    # An OpenAI-compatible backend may take its model id from config.yaml; `--model`
    # still wins, so an explicit Ollama model is never silently swapped for the served
    # one.
    if args.backend != "ollama" and not args.model:
        args.model = openai_model(args.backend)
    if not args.check_api and not args.list_objectives and not args.model:
        parser.error("--model is required unless --check-api or --list-objectives is used")

    if args.max_advance_ticks < 0:
        parser.error("--max-advance-ticks must be >= 0 (0 turns the cap off)")
    if args.max_steps is not None and args.max_steps <= 0:
        # The default is None (resolved per objective kind in `main`); an explicit
        # value still has to leave room for at least one model turn.
        parser.error("--max-steps must be > 0 (omit it for the per-objective default)")
    if args.repeats < 1:
        # `0` would silently run nothing, which reads exactly like a crash.
        parser.error("--repeats must be >= 1 (episodes per task, level and phrasing)")
    if args.levels is None and args.phrasing != "1":
        parser.error("--phrasing only applies with --levels (it selects a phrasing of "
                     "a directness level)")
    if args.levels and args.task:
        # Two sources of the same sentence: the level picks the wording, --task is a
        # fixed one. Silently preferring either would mis-file the run.
        parser.error("--levels selects the instruction text from the catalogue; it "
                     "cannot be combined with --task")
    if args.instruction_level is not None:
        # The label is recorded in the summary and compared across levels, so a typo
        # would invent a fourth level instead of failing. `levels` is imported here
        # rather than at the top so `config` stays at the bottom of the import graph.
        from . import levels as farm_levels
        if args.instruction_level not in farm_levels.LEVELS:
            parser.error(f"--instruction-level must be one of "
                         f"{', '.join(farm_levels.LEVELS)}")
    if args.instruction_phrasing is not None and args.instruction_phrasing < 1:
        parser.error("--instruction-phrasing is a 1-based position in its level's "
                     "prompt list")
    try:
        args.scope = parse_scope_params(args.scope)
    except ValueError as exc:
        parser.error(f"--scope: {exc}")
    if args.llm_timeout <= 0:
        # `0` would be an instant timeout: every turn would read as `timed out`,
        # which looks exactly like a dead server. There is no "off" for this one.
        parser.error("--llm-timeout must be > 0 (seconds to wait for one LLM reply)")
    return args


def resolve_base_url(args):
    if args.url:
        return args.url.rstrip("/")
    configured = (runtime.config_data.get("server_urls") or {}).get("farm_sim_url")
    if configured:
        return str(configured).rstrip("/")
    return "http://127.0.0.1:3111"


def setup_logging(args):
    """Same log layout as the legacy baseline: one file per model/preset/seed.

    `filemode='w'` on purpose: the default `'a'` appended every run into the same
    `model_preset_seed.log`, so the recorded logs mixed up to 20 episodes (and
    their objectives) in one file - impossible to attribute after the fact. The
    artefacts of a run are now one `.log`, one `_summary.json` and one `.png`
    (`--objective all` calls this once per task, `force=True` re-points the
    handlers at the new file instead of silently keeping the first episode's).
    """
    os.makedirs(args.log_folder, exist_ok=True)
    stem = f"{args.model or 'check_api'}_{args.preset}_seed{args.seed}{args.tag}"
    stem = stem.replace(":", "_").replace(".", "_").replace("/", "_").replace("\\", "_")
    log_path = os.path.join(args.log_folder, f"{stem}.log")
    logging.basicConfig(filename=log_path, encoding='utf-8', level=logging.INFO,
                        filemode='w', force=True,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logging.getLogger("httpx").disabled = True
    logging.getLogger("httpcore").disabled = True
    return stem, log_path
