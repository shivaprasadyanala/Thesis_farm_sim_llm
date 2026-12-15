"""Pre-flight, one subprocess per episode, and the batch bookkeeping.

The episode is *always* a subprocess of the unchanged single-episode entry script
(``agentic_approach_baseline_farm_sim.py``) - never an in-process call. Three
reasons, all of them lessons from batching:

* the harness keeps one episode's state in module globals (`farm_agent.runtime`),
  so two episodes in one process would share counters, tokens and the visited
  tiles; a fresh interpreter per episode is the cheapest way to guarantee the
  isolation the summary promises;
* the child writes exactly the artefacts the single-episode docs describe
  (``.log``, ``_summary.json``, ``_latency.png``), one set per episode, because
  its own ``--tag`` makes the stem unique - no post-processing has to rename
  anything;
* a crashing or hanging episode (a backend that stalls, a server restart) costs
  one subprocess, not the batch.

The pre-flight deliberately repeats the single-episode checks instead of trusting
them: the matrix is expanded *before* any episode runs, so an objective id the
server does not know (which it silently replaces with ``starter_easy``) or a model
the endpoint does not serve is caught while the fix still costs nothing.
"""

import os
import subprocess
import sys
import time

import requests

from farm_agent import api, config as farm_config, objectives, runtime

from . import instructions, results

#: ``project_code``: where the entry script, ``config.yaml`` and ``farm_agent`` are,
#: and the working directory of every episode (so ``--log-folder`` relativises the
#: same way it does for a hand-started single episode).
PROJECT_CODE = instructions.BASE_DIR
EPISODE_SCRIPT = os.path.join(PROJECT_CODE, "agentic_approach_baseline_farm_sim.py")


def _ollama_models():
    base = farm_config.ollama_url()
    if not base:
        return "server_urls.ollama_url missing in config.yaml", None
    url = f"{str(base).rstrip('/')}/api/tags"
    try:
        payload = requests.get(url, timeout=10).json()
    except Exception as exc:
        return f"GET {url} failed: {exc}", None
    names = [entry.get("name") or entry.get("model")
             for entry in payload.get("models") or []]
    return url, [name for name in names if name]


def _openai_models(backend):
    base = farm_config.openai_base_url(backend)
    if not base:
        return f"{backend}.base_url missing in config.yaml", None
    url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    headers = {"Authorization": f"Bearer {farm_config.openai_api_key(backend)}"}
    try:
        payload = requests.get(url, headers=headers, timeout=10).json()
    except Exception as exc:
        return f"GET {url} failed: {exc}", None
    names = [entry.get("id") for entry in payload.get("data") or []]
    return url, [name for name in names if name]


def served_models(args):
    """``(source, model ids)`` the active backend reports, or ``(reason, None)``.

    Ollama answers ``/api/tags``, the two OpenAI-compatible endpoints
    ``/v1/models``. Only used for warnings: ``--model all`` is the curated list of
    ``models.yaml``, not "whatever the endpoint happens to serve" (a hosted NIM key
    can call dozens of models, and each one multiplies the matrix).
    """
    if getattr(args, "backend", "ollama") == "ollama":
        return _ollama_models()
    return _openai_models(args.backend)


def preflight(args, trials):
    """Check the server, the objectives and the models before episode 1.

    Exit codes match the single-episode CLI on purpose (1 = server unreachable,
    2 = an objective the server would silently replace), so a wrapper script sees
    the same numbers whether it started one episode or a hundred.
    """
    runtime.base_url = farm_config.resolve_base_url(args)
    print(f"farm-sim: {runtime.base_url}")
    endpoint = ("(scripted check, no LLM)" if args.smoke
                else f"@ {farm_config.llm_endpoint(args)}")
    print(f"LLM backend: {args.backend} {endpoint}")
    try:
        health = api.api_get("/api/v1/health")
    except Exception as exc:
        print(f"cannot reach the farm-sim server at {runtime.base_url}: {exc}")
        print("start it with: cd ../farm_sim; $env:PORT=3111; npm start")
        return 1
    print(api.describe_server(health))
    print(f"open {runtime.base_url} in the browser to watch the episodes")
    if not health.get("clients"):
        print(f"note: no browser is connected to {runtime.base_url} yet")

    objectives.load_objective_catalogue()
    if getattr(args, "objective", ""):
        exit_code = preflight_scope(args, trials)
        if exit_code:
            return exit_code
    else:
        ids = [entry["id"] for entry in runtime.objective_catalog]
        wanted = list(dict.fromkeys(trial.objective for trial in trials))
        if ids:
            unknown = [objective for objective in wanted if objective not in ids]
            if unknown:
                print(f"unknown objective(s): {', '.join(unknown)}")
                print(f"available: {', '.join(ids)}")
                print("the server replaces an unknown id with starter_easy, so the "
                      "batch stops here instead of scoring a different goal")
                return 2
            for objective in wanted:
                entry = next(item for item in runtime.objective_catalog
                             if item["id"] == objective)
                print(f"objective {objective}: deadline day "
                      f"{entry.get('deadline_day', '?')}, reward "
                      f"${entry.get('reward', '?')}")
        else:
            print("note: the server lists no objectives - skipping that validation")

    if args.smoke:
        return 0

    source, served = served_models(args)
    if served is None:
        print(f"note: cannot verify the models of the backend ({source})")
        return 0
    missing = [model for model in args.models if model not in served]
    if missing:
        print(f"warning: the backend does not report {', '.join(missing)} "
              f"(see --list-models); those episodes will probably fail")
    print(f"models: {len(args.models)} requested, "
          f"{len(args.models) - len(missing)} reported by the endpoint")
    return 0


def preflight_scope(args, trials):
    """The ``--objective`` half of the pre-flight: ids, ``--scope`` keys, pairing.

    Three ways a scope sweep can go wrong that a legacy batch cannot:

    * an objective id the server does not publish - it answers with
      ``starter_easy`` instead, i.e. the batch would spend model time scoring a
      different goal;
    * a ``--scope`` key the reset refuses with 400 ``BAD_SCOPE`` (which would cost
      the reset of *every* episode, not just one);
    * an instruction group the server pairs with a different objective than the
      batch rendered from - the sentence would describe one task while the reset
      sets up another, and no later check compares the two.
    """
    wanted = list(dict.fromkeys(trial.objective for trial in trials))
    ids = objectives.scope_ids()
    if not ids:
        print("note: the server publishes no scope objectives (older farm_sim?) - "
              "skipping that validation")
    else:
        unknown = [objective for objective in wanted if objective not in ids]
        if unknown:
            print(f"unknown scope objective(s): {', '.join(unknown)}")
            print(f"available: {', '.join(ids)}")
            print("the server replaces an unknown id with starter_easy, so the batch "
                  "stops here instead of scoring a different goal")
            return 2
    known = runtime.scope_params or []
    unknown_keys = [key for key in (getattr(args, "scope", None) or {})
                    if known and key not in known]
    if unknown_keys:
        print(f"unknown --scope parameter(s): {', '.join(unknown_keys)}")
        print(f"available: {', '.join(known)}")
        print("the reset would answer 400 BAD_SCOPE - --list-objectives prints the "
              "defaults per task")
        return 2
    groups = getattr(args, "scope_groups", None) or {}
    for objective in wanted:
        entry = objectives.scope_entry(objective)
        served, rendered = entry.get("scope_task"), groups.get(objective)
        if served and rendered and served != rendered:
            print(f"{objective}: the server pairs it with {served!r}, but the "
                  f"sentences were rendered from {rendered!r} - refusing to run a "
                  f"task whose instruction describes a different goal")
            return 2
        deadline = entry.get("deadline_day", "?")
        reward = entry.get("reward", "?")
        print(f"objective {objective}: {objectives.describe_scope(objective, args.scope)}"
              f" | deadline day {deadline}, reward ${reward}")
        if rendered:
            print(f"  instruction: {rendered} (level in the artefact name)")
    return 0


def build_command(args, trial):
    """The argv of one episode: fully resolved flags, no inherited defaults.

    ``--preset`` and ``--objective`` are both passed even when they agree with the
    preset's default, because the batch claims a specific world/goal pair per
    episode and the child's own verification then checks that claim.
    ``--objective-visibility`` is always passed too: the catalogue batch is the one
    caller that must never inherit the child's default, or half the matrix would
    silently run in the other condition. ``--prompt-profile`` travels the same way:
    the arm is a property of the batch, not of whichever default the child carries.

    A ``--objective`` sweep adds ``--scope k=v`` and nothing else: the instruction
    is already the final sentence (`Trial.prompt`), so a ``--levels`` flag would
    make the child phrase it a second time, and the level travels in ``--tag``
    instead - the same place the ``instruction_catalogue_main`` batches keep it.
    """
    command = [sys.executable, EPISODE_SCRIPT,
               "--preset", trial.preset,
               "--objective", trial.objective,
               "--seed", str(trial.seed),
               "--task", trial.prompt,
               "--tag", trial.tag,
               "--log-folder", trial.folder(args.log_folder, args.group_models),
               "--max-steps", str(args.max_steps),
               "--llm-timeout", str(args.llm_timeout),
               "--max-advance-ticks", str(args.max_advance_ticks),
               "--objective-visibility", args.objective_visibility,
               # `getattr`: a namespace built by an older caller still means the
               # recorded arm, exactly like the child's own default.
               "--prompt-profile", getattr(args, "prompt_profile", "manager"),
               # The label-grounding condition: without `--plot-ids` the child would
               # fall back to its own default, which is `shown` - and a batch that
               # meant to reproduce the recorded snapshot has to say so.
               "--plot-ids", getattr(args, "plot_ids", "shown"),
               # The wording labels of this episode. The sentence itself travels as
               # `--task` (`Trial.prompt`), so a `--levels` flag would phrase it a
               # second time; without these two the summary would record
               # `instruction_level: null` and the analysis would have to parse the
               # level back out of the artefact stem.
               "--instruction-level", trial.level,
               "--instruction-phrasing", str(trial.prompt_index)]
    scope = getattr(args, "scope", None) or {}
    if scope:
        # Only the explicit overrides: the task's own defaults stay the child's
        # business, exactly as for a hand-started `--objective scope_*` episode.
        command += ["--scope", ",".join(f"{key}={value}"
                                        for key, value in scope.items())]
    if args.smoke:
        command.append("--check-api")
    else:
        command += ["--model", trial.model]
    if args.backend == "vllm":
        command.append("--vllm")
    elif args.backend == "nvidia":
        command.append("--nvidia")
    if args.url:
        command += ["--url", args.url]
    return command


def archive_failed_artefacts(trial, log_folder, group_models, stop_reason):
    """Move the artefacts of a failed episode aside before it is run again.

    A retried episode rewrites its `.log` (``filemode='w'``) and its
    ``_summary.json``, so without this the evidence of *why* it failed - the
    timeout, the tokens it burned, the tool sequence before it died - would be the
    first thing a retry destroys. Everything named after the episode's stem moves
    into ``_failed_<stop_reason>/``, a sub-folder neither ``--resume`` (it looks up
    the episode's own stem) nor ``results.collect`` (it reads ``trial.summary_path``)
    ever reads. Returns the folder it moved them to, or ``None`` if there was
    nothing to move.
    """
    folder = trial.folder(log_folder, group_models)
    if not os.path.isdir(folder):
        return None
    stem = trial.artefact_stem()
    names = [name for name in os.listdir(folder)
             if name.startswith(stem) and os.path.isfile(os.path.join(folder, name))]
    if not names:
        return None
    target = os.path.join(folder, f"_failed_{stop_reason or 'failed'}")
    os.makedirs(target, exist_ok=True)
    for name in names:
        os.replace(os.path.join(folder, name), os.path.join(target, name))
    return target


def run(args, trials):
    """Pre-flight, one subprocess per episode, then the aggregate.

    Returns 0 only when every attempted episode exited 0 *and* recorded an
    episode that actually ran to a stopping rule: the single-episode script
    returns 0 for an episode the backend answered with ``llm_error`` too (the
    summary it writes is data about the model), and a batch of 300 such episodes
    must not report success. The aggregate is written either way.
    """
    exit_code = preflight(args, trials)
    if exit_code:
        return exit_code

    # A single episode treats `--log-folder` as relative to its own working
    # directory (`project_code`); the batch may be started from anywhere, so the
    # folder is frozen here and passed down absolute.
    args.log_folder = os.path.abspath(args.log_folder)
    os.makedirs(args.log_folder, exist_ok=True)
    summary = instructions.matrix_summary(trials)
    print(f"matrix: {summary['episodes']} episode(s) = {len(summary['models'])} "
          f"model(s) x {summary['prompts']} prompt(s) x "
          f"{summary['repeats']} repeat(s)")
    print(f"log folder: {args.log_folder}")
    print(f"objective visibility: {args.objective_visibility}"
          + ("" if args.objective_visibility == "shown" else
             " (the catalogue instruction is the only statement of the goal)"))
    profile = getattr(args, "prompt_profile", "manager")
    print(f"prompt profile: {profile}"
          + ("" if profile == "manager" else
             " (the task-scope policy replaces the farm-manager doctrine)"))
    plot_ids = getattr(args, "plot_ids", "shown")
    print(f"plot ids in the observation: {plot_ids}"
          + ("" if plot_ids == "shown" else
             " (the recorded scope snapshot: no pNN labels in the grid)"))
    if args.group_models:
        for model, folder in instructions.model_folders(args.models).items():
            print(f"  {model:<30} {os.path.join(args.log_folder, folder)}")
    print("")

    started = time.time()
    failures = []
    considered = []
    attempted = 0
    total = len(trials)
    for number, trial in enumerate(trials, 1):
        if args.limit and attempted >= args.limit:
            print(f"--limit {args.limit} reached; {total - number + 1} episode(s) "
                  f"not attempted")
            break
        summary_path = trial.summary_path(args.log_folder, args.group_models)
        recorded = None
        retry_note = ""
        if args.resume and os.path.isfile(summary_path):
            recorded = results.load_summary(summary_path)
            # A summary that exists is not an episode that played: a timed-out run
            # writes one too, with `stop_reason: llm_error`. `--retry-failed`
            # re-runs exactly those (and an unreadable file, which would otherwise
            # stay a hole in the matrix forever) - everything else is a skip.
            if args.retry_failed and (recorded is None
                                      or results.is_failed(recorded)):
                stored = (recorded or {}).get("stop_reason") or "unreadable"
                archived = archive_failed_artefacts(
                    trial, args.log_folder, args.group_models, stored)
                retry_note = f"retry ({stored}), "
                if archived:
                    print(f"[{number}/{total}] previous attempt archived: {archived}")
            else:
                considered.append(trial)
                attempted += 1
                stops = (recorded or {}).get("stop_reason") or "unreadable"
                print(f"[{number}/{total}] skip (recorded: {stops}): {trial.label}")
                continue
        considered.append(trial)
        attempted += 1
        print(f"[{number}/{total}] {retry_note}{trial.label}")
        print(f"      task: {trial.prompt}")
        episode_started = time.time()
        try:
            code = subprocess.run(build_command(args, trial), cwd=PROJECT_CODE,
                                  timeout=args.trial_timeout or None).returncode
        except subprocess.TimeoutExpired:
            code = -1
            print(f"      episode exceeded --trial-timeout {args.trial_timeout:.0f}s")
        except OSError as exc:
            code = -1
            print(f"      cannot start the episode: {exc}")
        elapsed = time.time() - episode_started

        stop_reason = None
        if code == 0:
            recorded = results.load_summary(
                trial.summary_path(args.log_folder, args.group_models))
            if recorded is None:
                # A zero exit without the artefact would make `--resume` re-run
                # the episode forever and hide it from the aggregate.
                code = -2
                print("      exited 0 but wrote no _summary.json - counting it "
                      "as a failure")
            else:
                stop_reason = recorded.get("stop_reason")
                if stop_reason in results.FAILED_STOP_REASONS:
                    code = -3
                    print(f"      exited 0 but the episode stopped with "
                          f"{stop_reason!r}")

        if code == 0:
            print(f"      ok in {elapsed:.1f}s (stop reason: {stop_reason})")
        else:
            failures.append(trial)
            print(f"      FAILED (code {code}) after {elapsed:.1f}s")
            if args.fail_fast:
                print("--fail-fast: stopping the batch")
                break
        print("")

    print(f"{attempted - len(failures)}/{attempted} episode(s) ok in "
          f"{time.time() - started:.1f}s")
    json_path, csv_path = results.write(args, considered)
    print("")
    print(f"aggregate: {json_path}")
    print(f"table:     {csv_path}")
    if args.figures:
        # The same code path the documented `python -m instruction_catalogue.plots`
        # runs, so a `--resume`/`--limit` batch ends with the figures of *all*
        # recorded episodes rather than of the slice that just ran.
        from . import plots
        print("")
        plots.main(["--log-folder", args.log_folder])
    if failures:
        print(f"{len(failures)} episode(s) failed: "
              f"{'; '.join(trial.label for trial in failures)}")
        return 1
    return 0