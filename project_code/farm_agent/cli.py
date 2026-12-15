"""`main()` - argument handling, the fail-fast server check and the dispatch.

This is the body of the old script's `main`: everything here is orchestration,
the work lives in the modules it calls.
"""

import json
import logging
import time

from . import agent, api, check_api, config, episode, levels, objectives, rendering, reporting, served, tools
from . import runtime

logger = logging.getLogger(__name__)


def main(argv=None):
    # `config.yaml` feeds `--url` (server_urls.farm_sim_url) and the Ollama host,
    # so it is read before anything else - and a broken file still exits here.
    config.load_config()
    args = config.parse_args(argv)
    runtime.base_url = config.resolve_base_url(args)
    runtime.MAX_ADVANCE_TICKS = args.max_advance_ticks
    # The experimental condition, set before anything can build a prompt or an
    # observation: `hidden` (default) keeps the goal out of every text the model
    # reads, so the instruction is the only channel to it.
    runtime.OBJECTIVE_VISIBLE = args.objective_visibility == "shown"
    # ... and which prompt states the job at all (`--prompt-profile`): `manager` is
    # the legacy farm-manager text, `bounded` makes the instruction the only plan.
    runtime.PROMPT_PROFILE = args.prompt_profile
    # The label-grounding condition (`--plot-ids`), set before anything renders an
    # observation: `shown` prints the plot ids under the field grid, `hidden` is the
    # rendering of the recorded `scope_tasks` batch.
    runtime.PLOT_IDS_VISIBLE = args.plot_ids == "shown"

    print(f"farm-sim: {runtime.base_url}")
    print(f"model: {args.model or '(none - check-api)'} @ {config.llm_endpoint(args)}")

    # Fail fast: no log file or episode reset happens when the server is down.
    try:
        health = api.api_get("/api/v1/health")
    except Exception as exc:
        print(f"cannot reach the farm-sim server at {runtime.base_url}: {exc}")
        print('start it with: cd ../farm_sim && PORT=3111 npm start')
        return 1

    # The health payload is the ground truth for which world this run drives:
    # a server started with a different PORT/PRESET is a different game.
    print(api.describe_server(health))
    print(f"open {runtime.base_url} in the browser to watch this episode")
    if not health.get("clients"):
        print(f"note: no browser is connected to {runtime.base_url} yet")

    if args.list_objectives:
        objectives.print_objectives()
        return 0

    # Read the catalogue before anything is reset: the server replaces an unknown
    # objective id with `starter_easy`, so a typo would otherwise score something
    # else entirely. This also names the run's preset/objective mix up front.
    objectives.load_objective_catalogue()
    for validate in (objectives.validate_objective, objectives.validate_scope_params):
        exit_code = validate(args)
        if exit_code:
            return exit_code

    # `--objective all` turns this process into a sweep: one fresh episode per
    # scope task the server publishes, each with its own log, summary and budget.
    jobs = objectives.expand_objective(args)
    if not jobs:
        return 2

    # The served crop economics and preset constants, so the prompt quotes the
    # numbers this server actually scores instead of stale literals. Read before
    # the plan is made, because `--levels` without `--objective` phrases the
    # objective the preset assigns - which the server names here.
    served.load_server_config()

    # One run per episode: `--objective all` multiplies by the tasks, `--levels`
    # by (level, phrasing) and `--repeats` by the seeds. Without those two flags
    # this is exactly one run per job, i.e. the single-episode harness it was.
    runs = levels.plan_runs(args, jobs)
    if not runs:
        return 2
    if len(runs) > 1 and args.no_reset:
        print(f"this run starts {len(runs)} fresh episodes: it cannot be "
              f"combined with --no-reset")
        return 2
    if args.check_api and len(runs) > 1:
        print("--check-api drives the fixed till->plant->water->harvest->sell script, "
              "which scores the preset's own objective; it cannot be repeated, "
              "re-phrased or swept")
        return 2
    if args.scope and not any(objectives.is_scope_id(run.objective) for run in runs):
        print("note: --scope only parameterises scope_* objectives - ignored here")
    explicit_max_steps = args.max_steps
    explicit_task = args.task
    base_tag = args.tag

    exit_code = 0
    for index, run in enumerate(runs, start=1):
        # Everything below runs once per episode. `args` is mutated on purpose: the
        # reset, the prompt, the step budget and the summary all read it, and a
        # sweep is several episodes of one process, not several processes.
        args.objective = run.objective
        # Otherwise a sweep writes every episode into one log file (and every
        # summary to one path); the tag is the free slot of the artefact name.
        args.tag = base_tag + run.suffix
        # Repeat `r` of a cell runs seed `--seed + r - 1`: every wording of that
        # cell meets the same worlds, so a difference between levels cannot be a
        # difference between farms.
        args.seed = run.seed
        # The level's sentence replaces the task text; a run without `--levels`
        # keeps `--task` (or nothing, i.e. the objective's own prose).
        args.task = run.task if run.task is not None else explicit_task
        # Recorded in `_summary.json`: which wording and which repeat this was.
        # A `--levels` run names the wording itself; a batch sweep hands the sentence
        # over as `--task` and passes the two labels as flags (`--instruction-level`,
        # `--instruction-phrasing`), so they are only overwritten when this plan
        # carries them.
        if run.level is not None:
            args.instruction_level = run.level
            args.instruction_phrasing = run.phrasing
        args.repeat = run.repeat
        args.no_of_repeats = args.repeats
        args.max_steps = config.resolve_max_steps(explicit_max_steps,
                                                  objectives.is_scope_id(run.objective))
        if len(runs) > 1:
            print(f"\n=== episode {index}/{len(runs)}: {run.label} ===")
        stem, log_path = config.setup_logging(args)
        print(f"log file: {log_path}")
        logger.info(f"farm-sim base url: {runtime.base_url}")
        logger.info(api.describe_server(health))
        logger.info(f"Running model: {args.model} (backend: {args.backend})")
        logger.info(f"args: {vars(args)}")
        # Recorded in the log, not just in the prompt: a server restarted with other
        # constants makes every number below stale, and this is where that shows.
        crops = runtime.server_config.get("crops") or {}
        print(f"served config: {len(crops)} crops, "
              f"{runtime.server_config.get('minutes_per_tick', '?')} min/tick, "
              f"water_per_action={served.litres_per_watering()}")
        logger.info(f"served config keys: {sorted(runtime.server_config)}")
        logger.info(f"served crops: {json.dumps(crops, sort_keys=True)}")
        print(objectives.describe_objective(args))
        logger.info(objectives.describe_objective(args))
        print(f"advance cap: {runtime.MAX_ADVANCE_TICKS or 'off'} tick(s) per call, "
              f"deadline-aware")
        logger.info(f"advance cap: {runtime.MAX_ADVANCE_TICKS} tick(s) per call (0 = no cap)")
        # The same number the loop enforces, published in every observation so the
        # model can budget its steps instead of discovering the limit by being stopped.
        runtime.MAX_STEPS = args.max_steps
        print(f"step budget: {runtime.MAX_STEPS} LLM step(s), reported in every observation")
        logger.info(f"step budget: {runtime.MAX_STEPS} LLM step(s), "
                    f"reported in every observation")
        print(f"objective visibility: {args.objective_visibility}"
              + ("" if runtime.OBJECTIVE_VISIBLE else
                 " (the instruction is the only statement of the goal)"))
        logger.info(f"objective visibility: {args.objective_visibility}")
        print(f"prompt profile: {runtime.PROMPT_PROFILE}"
              + ("" if runtime.PROMPT_PROFILE == "manager" else
                 " (the task-scope policy replaces the farm-manager doctrine)"))
        logger.info(f"prompt profile: {runtime.PROMPT_PROFILE}")
        print(f"plot ids in the observation: {args.plot_ids}"
              + ("" if runtime.PLOT_IDS_VISIBLE else
                 " (the recorded scope-batch snapshot: no pNN labels)"))
        logger.info(f"plot ids in the observation: {args.plot_ids}")

        if args.check_api:
            started = time.time()
            exit_code = exit_code or check_api.run_scripted_check(args)
            runtime.episode_seconds = time.time() - started
            reporting.summarise_run(args, stem)
            continue

        try:
            episode.prepare_episode(args)
        except SystemExit as exc:
            # A refused reset (400 `BAD_SCOPE`) or an objective mismatch. One bad
            # task should not cost the other six of a sweep, so it is recorded and
            # the sweep moves on; a single-episode run keeps its exit code.
            code = exc.code if isinstance(exc.code, int) else 1
            print(f"episode not started (exit {code})")
            logger.error(f"episode not started: exit {code}")
            exit_code = exit_code or code
            if len(runs) == 1:
                return exit_code
            continue
        schemas = tools.fetch_tool_schemas()
        print(f"tools from the server: {[entry['function']['name'] for entry in schemas]}")
        logger.info(f"tools from the server: {[entry['function']['name'] for entry in schemas]}")
        # The console is not the model: the operator wants to know which goal the
        # episode scores even in the `hidden` condition.
        print(f"initial state:\n{rendering.state_to_text(runtime.state, include_objective=True)}")
        logger.info(f"initial state:\n"
                    f"{rendering.state_to_text(runtime.state, include_objective=True)}")

        started = time.time()
        # Ollama keeps its own loop; both OpenAI-compatible backends (`--vllm` and
        # `--nvidia`) share one, and `args.backend` tells it which config block to read.
        runner = agent.run_agent if args.backend == "ollama" else agent.run_agent_openai
        runner(args, schemas)
        # Recorded before the summary is written: `episode_time` is the agent loop
        # (every model turn plus every action request), not the bookkeeping around it -
        # the health check, the reset, the schema fetch and the plots are outside it.
        runtime.episode_seconds = time.time() - started
        reporting.summarise_run(args, stem)

        print(f"episode finished in {runtime.episode_seconds:.1f}s (agent loop)")
        logger.info(f"episode finished in {runtime.episode_seconds:.1f}s (agent loop)")

        # Only the last episode needs the courtesy reset of a sweep: the next one
        # starts with a reset of its own anyway.
        if args.reset_after and index == len(runs):
            episode.prepare_episode(args)
            print("episode reset after the run")
    return exit_code
