"""Throwaway probe: stems, model ids, metrics of the main batch (deleted after use)."""
import glob
import json
import os
import re
from collections import Counter

from farm_agent import scope_score

print("CATEGORIES", getattr(scope_score, "CATEGORIES", None))

PATTERN = re.compile(r"_(default|easy|normal|hard)_seed(\d+)_"
                     r"(?P<task>[a-z_]+)_(direct|indirect|implicit)"
                     r"_p(\d+)_r(\d+)$")
files = sorted(glob.glob("../experiments/scope_tasks_main/**/*_summary.json",
                         recursive=True))
bad, models, tasks, levels, completed = [], Counter(), Counter(), Counter(), Counter()
for path in files:
    stem = os.path.basename(path)[:-len("_summary.json")]
    match = PATTERN.search(stem)
    if match is None:
        bad.append(stem)
        continue
    tasks[match.group("task")] += 1
    levels[match.group(0).split("_")[-3]] += 1
    with open(path, encoding="utf-8") as handle:
        summary = json.load(handle)
    models[repr(summary.get("model"))] += 1
    completed[repr((summary.get("metrics") or {}).get("objective_completed"))] += 1
print("files", len(files), "unparsed", len(bad), bad[:5])
print("models", dict(models))
print("tasks", dict(tasks))
print("levels", dict(levels))
print("completed", dict(completed))
