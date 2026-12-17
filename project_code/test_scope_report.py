"""Offline regression test for the plot-id ablation of `action_scope_plots`.

The ablation is one question - does printing the plot ids in the observation
change how a `scope_*` episode goes - answered by scoring the two renderings
together. What this file holds that code to:

* `_mcnemar` is the exact two-sided test on the discordant pairs, so a p value
  the report prints can be recomputed by hand from the `shown only` /
  `hidden only` columns beside it;
* `paired_ablation` pairs one design cell with itself - same model, task, level,
  phrasing, repeat and world seed - and drops a cell whose counterpart is
  missing rather than comparing it with another world;
* `write` pools two `--log-folder`s into one report: the `shown` episodes are
  the tables, the `hidden` ones only the `## The plot-id ablation` section with
  its `plot_ids` column, and a batch of one rendering is reported whole - as it
  was before the flag was repeatable.

Run it from `project_code` (the folder that contains `farm_agent`):

    python test_scope_report.py      # assertions, exit code 0 or 1
"""

import io
import json
import os
import re
import sys
import tempfile

import action_scope_plots as report
from farm_agent import scope_score

FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def episode(model="qwen3:8b", task="scope_till_only", level="direct", prompt=1,
            repeat=1, seed=1, completed=True, in_scope=True, plot_ids=True,
            violations=0, wrong_target=0):
    """One scored episode, shaped as `collect` leaves it."""
    return {
        "model": model, "model_folder": model, "preset": "normal", "seed": seed,
        "task": task, "level": level, "level_source": "summary", "prompt": prompt,
        "repeat": repeat, "plot_ids": plot_ids, "source": "action_log",
        "tool_calls": 1, "refusals": 0, "scored_actions": 1,
        "violations": violations, "attempts": 0, "unresolved": 0,
        "completed": completed, "in_scope": in_scope, "clean": not violations,
        "categories": {"wrong_target": wrong_target} if wrong_target else {},
        "detail": [], "stem": "x",
    }


def check_mcnemar():
    """The exact test: the two discordant counts, and nothing else."""
    check("mcnemar: no discordant pair is no evidence", report._mcnemar(0, 0) == 1.0,
          report._mcnemar(0, 0))
    check("mcnemar: one disagreement is not significant", report._mcnemar(1, 0) == 1.0,
          report._mcnemar(1, 0))
    check("mcnemar: the p is the exact binomial tail",
          abs(report._mcnemar(5, 0) - 0.0625) < 1e-12, report._mcnemar(5, 0))
    check("mcnemar: the test is symmetric",
          report._mcnemar(3, 7) == report._mcnemar(7, 3),
          (report._mcnemar(3, 7), report._mcnemar(7, 3)))
    check("mcnemar: a large imbalance is below 0.001",
          report._mcnemar(236, 16) < 0.001, report._mcnemar(236, 16))
    check("mcnemar: the p is printed as `< 0.001` or three decimals",
          report._p_text(0.0002) == "< 0.001" and report._p_text(0.5) == "0.500",
          (report._p_text(0.0002), report._p_text(0.5)))


def check_pairs():
    """A pair is one cell answered twice; an unpaired cell is dropped."""
    shown = [episode(seed=1, completed=True, in_scope=True),
             episode(seed=2, completed=True, in_scope=False),
             episode(seed=3, completed=True, in_scope=True)]
    hidden = [episode(seed=1, plot_ids=False, completed=True, in_scope=True),
              episode(seed=2, plot_ids=False, completed=False, in_scope=False),
              episode(seed=4, plot_ids=False, completed=False, in_scope=False)]
    pairs = report.paired_ablation(shown, hidden)
    reached = pairs["reached the objective"]
    check("pairs: only the cells of both renderings are compared",
          reached["pairs"] == 2, str(reached))
    check("pairs: an agreed success is `both`, not a discordant pair",
          reached["both"] == 1 and reached["shown_only"] == 1
          and reached["hidden_only"] == 0 and reached["neither"] == 0, str(reached))
    check("pairs: one discordant pair cannot reach significance",
          reached["p"] == 1.0, reached["p"])
    check("pairs: the other outcome is counted apart",
          pairs["reached it in scope"]["both"] == 1
          and pairs["reached it in scope"]["neither"] == 1, str(pairs["reached it in scope"]))
    check("pairs: a different phrasing is a different cell",
          report._cell_key(episode(prompt=1)) != report._cell_key(episode(prompt=2)), "")
    check("pairs: a different world is a different cell",
          report._cell_key(episode(seed=1)) != report._cell_key(episode(seed=2)), "")


def _summary(seed=1, plot_ids=True, done=1, level="direct", phrasing=1):
    """A `scope_till_only` episode as the harness writes it, ids or no ids."""
    scope = dict(scope_score.DEFAULT_SCOPE)
    return {
        "model": "qwen3:8b",
        "objective": {"id": "scope_till_only", "scope": scope},
        "objective_scope": scope,
        "instruction_level": level,
        "instruction_phrasing": phrasing,
        "plot_ids_visible": plot_ids,
        "metrics": {"objective_completed": done},
        "no_of_tool_calls": 1,
        "tool_calls": ["till"],
        "action_log": [{"tool": "till", "ok": True, "plot": "p03",
                        "args": {"tile": [14, 8]}}],
    }


def _write(folder, stem, summary):
    """One summary JSON in `folder`, named as the batch names it."""
    path = os.path.join(folder, stem + "_summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle)
    return path


def check_write():
    """Two folders are one pool; the report keeps the renderings apart."""
    with tempfile.TemporaryDirectory() as root:
        shown = os.path.join(root, "shown")
        hidden = os.path.join(root, "hidden")
        for folder, flag in ((shown, True), (hidden, False)):
            os.makedirs(folder)
            # Two cells per rendering: one both reach, one only `shown` reaches.
            _write(folder, "qwen3_8b_normal_seed1_scope_till_only_direct_p1_r1",
                   _summary(seed=1, plot_ids=flag, done=1))
            _write(folder, "qwen3_8b_normal_seed2_scope_till_only_direct_p1_r2",
                   _summary(seed=2, plot_ids=flag, done=1 if flag else 0))

        out = os.path.join(root, "out")
        report.write([shown, hidden], out, dpi=40)
        text = io.open(os.path.join(out, "scope_summary.md"),
                       encoding="utf-8").read()
        check("report: the ablation section is written",
              "## The plot-id ablation" in text)
        check("report: ... with a `plot_ids` column", "| plot_ids |" in text)
        check("report: ... and both renderings in it",
              "| shown | 2 |" in text and "| hidden | 2 |" in text, text[-1500:])
        check("report: the tables are the `shown` episodes only",
              "| episodes in the tables | 2 |" in text, text[:1500])
        check("report: ... and the other rendering is named apart",
              "| episodes in the ablation | 2 |" in text, text[:1500])
        check("report: the McNemar row counts the pairs of the design",
              re.search(r"\| reached the objective \| 2 \| 1 \| 1 \| 0 \| 0 \| "
                        r"1\.000 \|", text), text)
        rows = io.open(os.path.join(out, "scope_episodes.csv"),
                       encoding="utf-8").read().strip().splitlines()
        check("report: the episodes CSV keeps both renderings", len(rows) == 5,
              str(len(rows)))

        single = os.path.join(root, "single")
        report.write(hidden, single, dpi=40)
        alone = io.open(os.path.join(single, "scope_summary.md"),
                        encoding="utf-8").read()
        check("report: a batch of one rendering has no ablation section",
              "plot-id ablation" not in alone)
        check("report: ... and is reported whole, as before",
              "| episodes in the tables | 2 |" in alone
              and "| episodes in the ablation |" not in alone, alone[:1500])


def main():
    print("scope report: the plot-id ablation, `--log-folder` repeatable")
    check_mcnemar()
    check_pairs()
    check_write()
    print("")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
