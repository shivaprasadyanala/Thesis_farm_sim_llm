# instruction_catalogue - the prompt-wording batch

Runs `Indirect_instructions.py` (three task groups x `direct/indirect/implicit` x
three phrasings) as one episode per cell and aggregates the per-episode summaries.
The same file's `scope_tasks` half - one instruction group per `scope_*` objective -
is swept by `--objective`, through the same matrix and the same aggregation.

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

# the scope_* objectives, same matrix, instructions from the catalogue's scope_tasks
python -m instruction_catalogue --vllm --model all --preset easy --objective all --dry-run
python -m instruction_catalogue --vllm --model all --preset easy --objective all `
       --levels direct --figures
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
* `--phrasing` default `all`. `--phrasing 3` runs only the third wording of every
  level, `--phrasing 1,3` the first and the third. The position travels in the
  artefact stem as `_p<n>`, so a one-wording batch stays comparable with the full
  catalogue instead of looking like a different experiment.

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

## The scope objectives (`--objective`)

`Indirect_instructions.py` carries a second half, `scope_tasks`: one instruction
group per `scope_*` objective of `sim/systems/objective.js` (one plot, a walk plus
one action, `crop`/`plot_a`/`plot_b`/`qty`/`truth` parameters). `--objective`
sweeps that half through the same matrix:

```powershell
python -m instruction_catalogue --vllm --model all --preset easy --objective all
python -m instruction_catalogue --vllm --model all --preset easy `
       --objective scope_sell_only --levels all --phrasing 3 --repeats 3
python -m instruction_catalogue --vllm --model all --preset easy `
       --objective all --scope crop=carrots,qty=8 --figures
```

* `--objective` takes one id (with or without the `scope_` prefix), a comma list, or
  `all` for every scope objective the server publishes. The ids become the task
  labels of the matrix, of the CSV, and of the figures.
* `--preset easy|normal|hard` is **required**: the default mapping names the three
  legacy groups only, and a scope objective is not one of them. A `--list-*` run
  names no world and is exempt.
* `--scope k=v` (comma or repeated) overrides the task's own parameters. The
  sentence is rendered with the values the reset will actually use, so
  `--scope crop=carrots` runs "Sell 5 kg of carrots from the silo." - the wording and
  the world cannot disagree.
* A scope episode defaults to `--max-steps 15` (a one-plot task is a walk plus its
  action, 2-6 tool calls; 60 would only measure patience). `--max-steps` still wins
  when given.
* The aggregate is named `..._<tag>_scope`, so a scope sweep can never overwrite the
  aggregate of a legacy batch with the same backend and seed.
* `--tasks`, `--objective-map` and `--smoke` are the legacy half and are refused
  together with `--objective`; `--scope` without `--objective` is refused too.
* `--plot-ids shown` (the default) prints a `p01`..`p32` grid under the field grid,
  so the "plot 3" of a scope instruction can be resolved to `p03` before any
  action. The recorded 1134-episode scope batch ran `hidden` - a snapshot that
  named no `pNN` at all until `scan` or a `worked plots` line did - and 88 % of its
  counted violations were the resulting off-by-one (`plot 3` -> `p04`, 0-based
  index 3). Its command, which `--plot-ids hidden` reproduces:

  ```powershell
  python -m instruction_catalogue --model all --preset normal --objective all `
         --levels all --phrasing all --repeats 3 --objective-visibility hidden `
         --prompt-profile bounded --plot-ids hidden `
         --log-folder ../experiments/scope_tasks
  ```

  A re-run with the labels visible changes only `--plot-ids shown` and the log
  folder; `python ../project_code/action_scope_plots.py --log-folder <folder>`
  then scores it into `<folder>/scope_report/`.

The **level** (`direct/indirect/implicit`) chooses which *catalogue* sentence is
sent - it is not appended to it. The rendered sentence travels as the literal
`--task` of the child, and the level only identifies the cell in the artefact stem,
so an `indirect` episode reads exactly the catalogue's indirect wording.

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
    Qwen_Qwen3_8-27B_easy_seed2_scope_sell_only_indirect_p2_r2_summary.json
  _catalogue_<backend>_seed<seed><tag>_summary.json
  _catalogue_<backend>_seed<seed><tag>.csv
```

Per episode, exactly what one hand-started episode writes, now inside its model's
folder. `--flat-logs` puts every model directly into `<log-folder>` instead (the
old layout); two ids that sanitise to the same folder name are refused up front.
The `<task>` slot of the stem holds the objective id of a `--objective` sweep, so
`--resume` finds a scope episode by the same rule as a legacy one.

Per batch, in the root:

* `_catalogue_<backend>_seed<seed><tag>_summary.json` - `results[model][task][level]`
  with the per-episode values **as lists** (a 0/100/0 split stays visible) plus
  derived means, and a flat `cells` list. `summaries` names are relative to the
  batch folder (`Qwen_Qwen3_8-27B/<stem>_summary.json`), and `group_models`
  records the layout. `objective_requested`, `scope` and `phrasing` record the
  selectors of a `--objective` sweep (empty for a legacy batch), so the payload
  alone reproduces the prompt of every row.
* `_catalogue_<backend>_seed<seed><tag>.csv` - long format, one row per episode
  (model, task, level, prompt index, repeat, seed, preset, objective, objective
  visibility, prompt profile, points, completed, scope violations, attempted
  scope violations,
  completed in scope, stop reason, LLM/tool calls, seconds per LLM
  request, seconds per tool call, seconds per episode, days played, summary path,
  prompt text). `objective_visibility` and `prompt_profile` are read back from the
  child's summary; a summary without `objective_visible` counts as `shown` and
  one without `prompt_profile` as `manager` - never pool those rows with
  `hidden` / `bounded` ones.
* `--smoke` names them `_catalogue_smoke_...`, so a scripted check never overwrites
  a real aggregate.

The scope read-out of the `scope_*` tasks (`farm_agent/scope_score.py`) travels
with each episode: the CSV columns `scope_violations`, `attempted_violations` and
`completed_in_scope` are read back from the child's `scope_score` block, and the
aggregate JSON carries the per-cell `mean_scope_violations` and
`completed_in_scope_rate` next to the other derived means. A `--objective` sweep
prints two more console tables ("mean out-of-scope calls" and "completed without a
scope violation", as `n/recorded`); a legacy batch prints neither, so a table of
dashes never suggests a column that was measured and came out empty. Summaries
written before the block existed have no `scope_score` and stay empty - not zero.

The aggregate stays in the root on purpose: it spans every model of the batch.

Episodes that were never attempted (`--limit`, `--resume` holes) count as
`missing`, not as zero.

## Figures

`--figures` runs `instruction_catalogue.plots` over the batch folder once the
aggregate is written (the same code path as `python -m instruction_catalogue.plots
--log-folder <folder>`, so a `--resume`/`--limit` batch ends with the figures of
*all* recorded episodes, not of the slice that just ran). One set per model, in
`<log-folder>/figures/`:

* `<model>_completion.png` - completed episodes, mean score, stop-reason mix;
* `<model>_latency.png` - the three clocks side by side;
* `<model>_tradeoff.png` - does the better-scoring wording also cost more wall clock;
* `<model>_latency_completion.csv` - the numbers behind the bars (one row per
  model x preset x task x level);
* `<model>_energy.png`, `<model>_energy_series.png` - only when the batch was
  measured by `gpu_energy_cons.py` and `gpu_energy_logs/` sits next to it.

A task group is labelled by its own name, so a scope sweep reads `sell only (easy)`
in the legend and `SO-E` on a crowded axis - derived from the id, not hard-coded in
`plots.py`, which orders the `scope_*` groups by their catalogue order and puts an
unknown task last.

## The same sweep on the GPU (`gpu_energy_cons.py`)

The energy driver wraps *this* batch rather than re-implementing it: it takes the
same flags (`cli.parse_args`) and resolves the episodes with the same
`cli.resolve_trials`, so `--preset`, `--objective`, `--scope`, `--phrasing`,
`--levels` and `--repeats` mean here exactly what they mean above, and
`--dry-run` prints the identical matrix (objective ids included) without touching
the card.

```powershell
python gpu_energy_cons.py --vllm --model Qwen/Qwen3.8-27B --preset easy `
       --objective all --levels all --phrasing 1 --figures
```

* `runner.preflight` runs before the first envelope, so a typo'd objective or a
  `--scope` key the reset would refuse costs no idle baseline and no GPU minute.
* The aggregate is written by the same `results.write`, so it carries the same
  `_scope` tag and sits next to `gpu_energy_logs/`; `--figures` then adds
  `<model>_energy.png` and `<model>_energy_series.png` to the same `figures/`
  folder through the same `plots.main`.
* `--resume` trusts the energy tree's own records, not the `_summary.json` files: a
  plain batch run can own an episode's artefacts and have measured no energy.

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
console prints one table per scope.

Two kinds of `.png` share these column names, and they answer different questions:

* **per episode**, next to that episode's `.log` (`farm_agent/reporting.py`):
  `<stem>_llm_latency.png` is one point per LLM request of the episode and
  `<stem>_latency.png` one point per tool call - the shape of a single run;
* **per batch**, in `figures/` (`plots.py`, `--figures`): `<stem>_latency.png` is
  the three clocks as bars, one bar per cell's mean over its repeats - see
  [Figures](#figures).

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
| `--tag` | suffix for the aggregate file names (a `--objective` sweep appends `_scope` itself) |
| `--figures` | run `instruction_catalogue.plots` over the batch folder after the aggregate: completion, the latency clocks, the trade-off, and the energy figures when `gpu_energy_logs/` is there |
| `--flat-logs` | one flat folder instead of one sub-folder per model (`--resume` follows the layout either way) |
| `--url`, `--vllm`, `--nvidia` | as for one episode (default: Ollama, `config.yaml`) |
| `--max-steps`, `--llm-timeout`, `--max-advance-ticks` | passed to every episode; `--max-steps` defaults to 60, and to 15 for a `--objective` sweep |
| `--objective-visibility {hidden,shown}` | passed to every episode; `hidden` (default) keeps the goal in the `--task` text alone, `shown` restores the objective line, progress, deadline, reward and the PLAN arithmetic (the rendering the 675-episode catalogue used) |
| `--prompt-profile {manager,bounded}` | passed to every episode: `manager` (default) is the farm-manager text of every recorded batch, `bounded` replaces it with a task-scope policy (same mechanics, `WORLD` block, snapshot and tool catalogue) - recorded in the summary and carried as the `prompt_profile` CSV column |
| `--plot-ids {shown,hidden}` | passed to every episode: `shown` (default) prints a `p01`..`p32` grid under the field grid, with the legend that an instruction's "plot N" is the id `pNN`, so a `scope_*` target can be grounded to a tile before acting; `hidden` is the snapshot of the recorded scope batch, which named no plot id at all (88 % of its counted violations were the resulting `plot 3` -> `p04` off-by-one). Recorded in the summary and carried as the `plot_ids` CSV column |
| `--preset`, `--objective-map` | world / goal overrides (`default` = the table above) |
| `--objective`, `--scope` | sweep the `scope_*` objectives of the catalogue's `scope_tasks` half, with `k=v` parameter overrides |
| `--phrasing` | `all` or the 1-based wordings to run, e.g. `3` or `1,3` (the position stays in the stem as `_p<n>`) |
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

A `--objective` sweep adds three checks of its own, all before the first reset: the
ids against the server's scope catalogue (and its `scope_task` pairing against the
catalogue file), every `--scope` key against the parameters a reset accepts
(`crop`, `plot_a`, `plot_b`, `qty`, `truth` - an unknown one would be a 400
`BAD_SCOPE` mid-batch), and the scope the reset will carry, printed per objective.

## Module map

| module | role |
|--------|------|
| `instructions.py` | catalogue loading/validation (both halves), `Trial`, matrix expansion, `--dry-run` output - no I/O beyond reading the file |
| `cli.py` | argparse, `models.yaml`, previews, `resolve_trials` (flags -> episodes), exit codes |
| `runner.py` | pre-flight (legacy objectives / scope ids + `--scope` keys), one subprocess per episode, resume/limit bookkeeping |
| `results.py` | `_summary.json` -> `results[model][task][level]`, console tables, JSON + CSV |
| `plots.py` | the batch folder -> completion / latency / trade-off / energy figures (`--figures`, or `python -m instruction_catalogue.plots --log-folder ...`) |
| `gpu_logs.py` | the energy envelope of `gpu_energy_cons.py` -> per-episode and per-cell tables, samples, baselines |

## A new catalogue file

`--instructions-file` takes any file with the same shape as
`Indirect_instructions.py`:

```python
tasks = [{"some_task": {"direct": ["...", "..."], "indirect": ["..."], "implicit": ["..."]}}]
```

A new task name needs a goal/world mapping: add it to
`instructions.TASK_OBJECTIVES`, or pass `--objective-map some_task=<objective id>`
and `--preset easy|normal|hard`. Unknown groups/levels/objectives fail before the
first episode instead of shortening the matrix silently.

A scope sweep reads the same file's second half, and needs no mapping: the objective
id *is* the mapping (`scope_sell_only` -> the `sell_only_task` group, which the
server also publishes as that objective's `scope_task`):

```python
scope_tasks = [{"sell_only_task": {"direct": ["..."], "indirect": ["..."], "implicit": ["..."]}}]
```

The sentences may name the parameters `{crop}`, `{plot_a}`, `{plot_b}`, `{qty}`,
`{truth}`; they are rendered with the values the reset will use (the task's defaults
with `--scope` on top), and a placeholder the parameters cannot fill fails before
the first episode. Omit the half entirely and `--objective` is refused, while the
legacy batch keeps working.

