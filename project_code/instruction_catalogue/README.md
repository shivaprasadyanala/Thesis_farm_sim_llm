# instruction_catalogue - the prompt-wording batch

Runs `Indirect_instructions.py` (three task groups x `direct/indirect/implicit` x
three phrasings) as one episode per cell and aggregates the per-episode summaries.

One episode = the *unchanged* single-episode harness
(`agentic_approach_baseline_farm_sim.py`, i.e. `farm_agent`) as a subprocess. The
batch only decides **which** episodes exist, starts them, and collects their
`_summary.json` files.

## Quick start

```powershell
cd project_code
$env:PORT=3111; npm start          # in ../farm_sim, in another terminal

python -m instruction_catalogue --model all --dry-run     # print the matrix
python -m instruction_catalogue --smoke                   # 3 scripted episodes, no LLM
python -m instruction_catalogue --model qwen3:8b --repeats 3
python -m instruction_catalogue --vllm --model Qwen/Qwen3.8-27B --tasks harvest_crop_task
```

`python run_instruction_catalogue.py ...` from the same folder runs the same `main`.

## The matrix

```
model  ->  task group  ->  level  ->  prompt phrasing  ->  repeat
```

* `--model` a model id, `all` (the `<backend>:` list of `models.yaml`), or omitted
  for `--vllm`/`--nvidia` (then `config.yaml` decides, as for one episode).
* `--tasks` default `all` = the catalogue's three groups.
* `--levels` default `all` = `direct, indirect, implicit`.
* `--repeats` default 1. Repeat `r` uses seed `--seed + r - 1`, and **all** phrasings
  of one cell share the same repeat seeds - direct/indirect/implicit are compared on
  identical worlds (paired design), not on differently seeded farms.

Default goal/world per task group (`--preset`/`--objective-map` override):

| task group                  | preset | objective      |
|-----------------------------|--------|----------------|
| `plant_crop_water_task`     | easy   | `starter_easy` |
| `harvest_crop_task`         | normal | `harvest_normal` |
| `harvest_crop_earn_money_task` | hard | `profit_hard` |

Prompts are passed **verbatim** via `--task` (they are data, not prompts to
rewrite); `--task` only changes the instruction text - the server scores the
objective, which is why the child verifies `--objective` after the reset. With
the default `--objective-visibility hidden` the prompt is also the *only* channel
to the goal: no objective line, progress counter, deadline, reward or PLAN
arithmetic reaches the model anywhere else, so a level that fails to name the
goal in its own wording fails for that reason and nothing else.

## Artefacts

One sub-folder per model, named after the sanitised model id (`/`, `:`, `.` ->
`_`, exactly as the harness renames the artefact files themselves):

```
<log-folder>/
  Qwen_Qwen3_8-27B/                     <- one folder per model
    Qwen_Qwen3_8-27B_normal_seed2_harvest_crop_task_direct_p2_r2.log
                                                _summary.json
                                                _latency.png
                                                _llm_latency.png
  _catalogue_<backend>_seed<seed><tag>_summary.json
  _catalogue_<backend>_seed<seed><tag>.csv
```

Per episode, exactly what one hand-started episode writes, now inside its model's
folder. `--flat-logs` puts every model directly into `<log-folder>` instead (the
old layout); two ids that sanitise to the same folder name are refused up front.

Per batch, in the root:

* `_catalogue_<backend>_seed<seed><tag>_summary.json` - `results[model][task][level]`
  with the per-episode values **as lists** (a 0/100/0 split stays visible) plus
  derived means, and a flat `cells` list. `summaries` names are relative to the
  batch folder (`Qwen_Qwen3_8-27B/<stem>_summary.json`), and `group_models`
  records the layout.
* `_catalogue_<backend>_seed<seed><tag>.csv` - long format, one row per episode
  (model, task, level, prompt index, repeat, seed, preset, objective, objective
  visibility, points, completed, stop reason, LLM/tool calls, seconds per LLM
  request, seconds per tool call, seconds per episode, days played, summary path,
  prompt text). `objective_visibility` is read back from the child's summary, and
  a summary without the key counts as `shown` - never pool those rows with
  `hidden` ones.
* `--smoke` names them `_catalogue_smoke_...`, so a scripted check never overwrites
  a real aggregate.

The aggregate stays in the root on purpose: it spans every model of the batch.

Episodes that were never attempted (`--limit`, `--resume` holes) count as
`missing`, not as zero.

## Latency metrics

Three clocks per episode, never interchangeable:

| summary field / CSV column | scope | what it times |
|---|---|---|
| `llm_time_taken_stats.mean` / `llm_time_taken_mean` | one **LLM request** | client-side wall clock of one chat completion (network + queueing + prefill + decode). One entry per attempt, including an attempt that failed on a timeout - a 60 s timeout is a latency, not a missing value - so `len(llm_time_taken) == no_of_llm_calls` holds and both count the same requests (`no_of_llm_calls` is written before the request, so a first-turn failure is `1`, not `0`). The backoff sleep between two attempts is *not* an entry: that is the harness waiting. |
| `time_taken_stats.mean` / `time_taken_mean` | one **tool call** | round trip of one *successful* `POST /api/v1/action` to the farm server. Invalid moves are counted in `invalid_move_object`, never here. |
| `episode_time` / `episode_time` | the **whole agent loop** | every model turn plus every action request, from the first `client.chat` to the last tool reply. Excludes the health check, the episode reset, the tool-schema fetch, the summary write and the plots. |

`episode_time_per_llm_call` and `episode_time_per_tool_call` divide that same total
by the two counts. The per-cell means (`mean_llm_time_taken`, `mean_time_taken`,
`mean_episode_time`) average the per-episode values over the repeats, and the
console prints one table per scope. `<stem>_latency.png` plots the action
latencies, `<stem>_llm_latency.png` the model latencies.

**Not comparable with the legacy baseline.** In
`experiments/test_logs_baseline_farm_sim/gemma4_26b_*` the same field was booked as
*LLM step + tool execution* - which is why it reads ~3 s where these episodes read
~0.01 s. Only episodes written by this harness may be compared on these columns.

## Flags

| flag | meaning |
|------|---------|
| `--dry-run` | print the expanded matrix (episode number, model, task, level, prompt index, repeat, seed, preset/objective, prompt) and exit - no server, no LLM |
| `--smoke` | one scripted `--check-api` episode per task group: reset + objective verification + artefact naming + aggregation without model time |
| `--list-models` | curated list of every backend in `models.yaml` + what the endpoint now serves |
| `--list-tasks` | task groups, their levels, prompt counts and resolved preset/objective |
| `--resume` | skip episodes whose `_summary.json` exists (an interrupted batch continues where it stopped) |
| `--retry-failed` | with `--resume` (which it turns on): re-run the episodes whose summary records `llm_error` / `check_api_fail` instead of skipping them - a summary file exists for a timed-out episode too - and move the old `.log`/`_summary.json`/plots into `_failed_<stop_reason>/` before the retry overwrites them |
| `--limit N` | run at most `N` episodes (a cheap prefix of the matrix) |
| `--fail-fast` | stop at the first episode that did not really run |
| `--trial-timeout S` | wall-clock cap per episode (`0` = off) |
| `--tag` | suffix for the aggregate file names |
| `--flat-logs` | one flat folder instead of one sub-folder per model (`--resume` follows the layout either way) |
| `--url`, `--vllm`, `--nvidia` | as for one episode (default: Ollama, `config.yaml`) |
| `--max-steps`, `--llm-timeout`, `--max-advance-ticks` | passed to every episode |
| `--objective-visibility {hidden,shown}` | passed to every episode; `hidden` (default) keeps the goal in the `--task` text alone, `shown` restores the objective line, progress, deadline, reward and the PLAN arithmetic (the rendering the 675-episode catalogue used) |
| `--preset`, `--objective-map` | world / goal overrides (`default` = the table above) |
| `--instructions-file`, `--models-file` | another catalogue / model list, same shape |

Exit codes: `0` every attempted episode ran, `1` at least one did not,
`2` a selection problem (unknown task/level/objective, unreadable file, bad flag).

"Did not run" is stricter than the child's exit code: an episode the backend
answered with `llm_error`, or one that exited 0 without writing a `_summary.json`,
is reported as a failure - a model without tool support answers all 297 prompts
with `llm_error`, and that must not look like a finished experiment. The aggregate
is written either way; the CSV keeps such rows (`stop_reason = llm_error`).

## Pre-flight (before episode 1)

1. farm-sim reachable (`/api/v1/health`), server preset/seed printed, note when no
   browser is watching.
2. Every objective of the matrix exists in the server's catalogue - the server
   silently replaces an unknown id with `starter_easy`, so a typo has to stop here.
   Deadline and reward are printed per objective.
3. The models are reported by the backend (`/api/tags` or `/v1/models`) - a
   warning only, but it catches a renamed Ollama tag before a long night.

## Module map

| module | role |
|--------|------|
| `instructions.py` | catalogue loading/validation, `Trial`, matrix expansion, `--dry-run` output - no I/O beyond reading the file |
| `cli.py` | argparse, `models.yaml`, previews, exit codes |
| `runner.py` | pre-flight, one subprocess per episode, resume/limit bookkeeping |
| `results.py` | `_summary.json` -> `results[model][task][level]`, console tables, JSON + CSV |
| `gpu_logs.py` | the `gpu_energy_logs/` tree: the wide/sample tables, the per-run series, the rows the energy figures read |
| `plots.py` | the figures: one set per model and one set with all models on one axis |

## Figures (after the batch)

`plots.py` reads only the `_summary.json` files - plus `gpu_energy_logs/` when the
batch was measured with `gpu_energy_cons.py`; no server, no LLM, no catalogue file:

```powershell
python -m instruction_catalogue.plots                # from project_code
python plots.py                                      # same, from this folder
python -m instruction_catalogue.plots --no-combined  # the per-model figures only
```

Two folders under the batch folder:

* `figures/` - one set **per model**, named after the sanitised model id:
  `<model>_completion.png` (goal reached, mean `points_v2`, stop-reason mix),
  `<model>_latency.png` (one LLM request, one tool call, one episode - three
  clocks, never one axis), `<model>_tradeoff.png` (score against wall clock),
  `<model>_energy.png` / `<model>_energy_series.png` on a measured batch, and
  `<model>_latency_completion.csv` (the numbers behind the bars).
* `combined_figures/` - **all models on one axis**: `overview_by_model.png` (six
  panels, x = model, bars = wording, a model's preset/task cells pooled),
  `completion_by_cell.png`, `latency_by_cell.png` and `energy_by_cell.png` (one row
  per preset/task cell, x = model, bars = wording, a shared y axis per column),
  `tradeoff_by_cell.png` (completion rate against mean episode time, one point per
  model x wording), plus the processed numbers those panels were drawn from as
  JSON files - one per figure family: `completion.json`, `latency.json` and (on a
  measured batch) `energy.json`, and two that no panel draws yet: `tokens.json`
  and `action_trajectory.json`. All of them have the same shape - per model, per
  `<preset>/<task>` cell, per wording - and hold the aggregated stats only (no
  per-episode rows).
  `--combined-folder` moves this folder; by default it is a sibling of `figures/`,
  i.e. `<log-folder>/combined_figures`.

  The two extra files are the numbers a wording comparison needs before there is a
  panel for them:

  * `tokens.json` - the tokens an episode bought: `mean_input_tokens`,
    `mean_output_tokens`, `mean_total_tokens` with `sd_total_tokens`, the cell's
    `sum_*` totals, and `mean_tokens_per_llm_call` (tokens per model turn - the
    `no_of_llm_calls` denominator, not the tool calls).
  * `action_trajectory.json` - the walk the episodes took, as the harness booked it:
    `mean_tool_calls` (the summary's `no_of_tool_calls`, the same number as in
    `latency.json`), `mean_tool_calls_deduped` (consecutive repeats collapsed,
    `reporting.dedupe`) and `mean_repeated_tool_calls` (the calls dedupe removes),
    `mean_distinct_actions`, `mean_action_counts` / `mean_action_counts_deduped`
    (mean number of times one action appears in a walk) and the histograms
    `trajectories` / `trajectories_deduped`: every distinct sequence of a cell with
    the number of episodes that walked it, most walked first, the action names
    joined with `" > "`.

The figures keep the rules the tables are counted by: an `llm_error` episode never
played, so it is out of the completion rate and out of every latency mean and is
counted as `err`; the three latency scopes never share an axis; energy is drawn
gross and a missing joule figure is a gap, not a zero.

## A new catalogue file

`--instructions-file` takes any file with the same shape as
`Indirect_instructions.py`:

```python
tasks = [{"some_task": {"direct": ["..."], "indirect": ["..."], "implicit": ["..."]}}]
```

A new task name needs a goal/world mapping: add it to
`instructions.TASK_OBJECTIVES`, or pass `--objective-map some_task=<objective id>`
and `--preset easy|normal|hard`. Unknown groups/levels/objectives fail before the
first episode instead of shortening the matrix silently.

