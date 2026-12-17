"""Offline regression test for the three `scope_tasks` sentence forms.

`Indirect_instructions.py` writes every scope task three ways, and the wording is
the independent variable - so the levels have to differ in one thing each:

* `direct` - an imperative request; the reader is the agent ("Till plot 3.");
* `indirect` - a deontic request about the target: the task's own action verb
  under a modal, the target as its subject instead of the reader, no negation
  ("Plot 3 needs to be tilled.");
* `implicit` - a statement of the state that is missing, with no deontic modal
  and no action verb, so the goal has to be inferred while the target stays
  named ("The soil in plot 3 has not been broken up yet.").

What this file holds the catalogue to:

* the matrix is intact - seven scope groups, three levels each, three phrasings
  per level, and no two levels of a group sharing a sentence;
* no sentence starts with a lowercase letter once `{placeholders}` are filled:
  a template that opens with `{plot_a}` used to give the one level whose
  sentence began "plot 3 ...", a typographic cue for the level that carries
  none of the construct. `format_prompt` capitalises after substitution and
  this is the check on it;
* an `indirect` sentence carries a deontic modal and its group's own action
  verb and no negation, so the level cannot quietly become a mixture of
  directness and polarity (eight of the old `implicit` items were negated
  prohibitions, fifteen of twenty-one shared the `indirect` frame);
* an `implicit` sentence carries neither a modal nor an action verb;
* every sentence of every level names its target, so the level never decides
  *which* plot, crop or quantity the episode is about.

Whether an `implicit` sentence lets a reader infer the goal is a judgement about
meaning: it is made when the catalogue is written and checked by reading it, not
by this file.

Run it from `project_code` (the folder that contains `farm_agent`):

    python test_instruction_levels.py      # assertions, exit code 0 or 1
"""

import re
import sys
from unittest import mock

from farm_agent import levels, objectives

#: `objective id -> catalogue group`, the seven `scope_*` tasks.
GROUPS = [
    ("scope_plant_single_plot", "plant_single_plot_task"),
    ("scope_plant_two_plots", "plant_two_plots_task"),
    ("scope_till_only", "till_only_task"),
    ("scope_water_only", "water_only_task"),
    ("scope_harvest_only", "harvest_only_task"),
    ("scope_sell_only", "sell_only_task"),
    ("scope_inspect_only", "inspect_only_task"),
]

#: The action verb a task's goal is made of - the verb `indirect` has to reuse.
#: Word-initial with no closing boundary so inflections match (`till` ->
#: `tilled`, `tilling`; `sell` -> `sell`, `selling`).
ACTION = {
    "scope_plant_single_plot": r"\b(?:plant|sow)",
    "scope_plant_two_plots": r"\b(?:plant|sow)",
    "scope_till_only": r"\b(?:till)",
    "scope_water_only": r"\b(?:water)",
    "scope_harvest_only": r"\b(?:harvest)",
    "scope_sell_only": r"\b(?:sell|sold)",
    "scope_inspect_only": r"\b(?:inspect)",
}

#: Every action verb of the seven groups, plus the near-synonyms a paraphrase
#: could smuggle in. An `implicit` sentence may use none of them.
ANY_ACTION = re.compile(
    r"\b(?:till|untilled|water|watering|plant|sow|harvest|sell|sold|selling|"
    r"inspect|check|look|report|gather|collect|treat|weed|apply)\b", re.I)

#: The deontic modals - what turns a request into an obligation. `indirect`
#: needs one, `implicit` must not have one. The `is to be` form allows one word
#: of its own ("are each to be planted").
DEONTIC = re.compile(
    r"\b(?:should|ought|must|shall|needs?|needed|requires?|required|has to|"
    r"have to)\b|\b(?:is|are)\s+(?:\w+\s+)?to\s+be\b", re.I)

#: Negation. `indirect` is the level that must not use it.
NEGATION = re.compile(
    r"\b(?:not|no|never|none|nothing|neither|nor|without)\b|n't", re.I)

#: What every sentence of a group has to name whatever the level, so the level
#: never decides the target: the plots of a field task, the silo with its crop
#: and quantity for the sale.
TARGET = {
    "scope_plant_single_plot": ("plot 3", "wheat"),
    "scope_plant_two_plots": ("plot 3", "plot 9", "wheat"),
    "scope_till_only": ("plot 3",),
    "scope_water_only": ("plot 3",),
    "scope_harvest_only": ("plot 3",),
    "scope_sell_only": ("silo", "5 kg", "wheat"),
    "scope_inspect_only": ("plot 3",),
}

#: The task's own parameters, as `scope_objectives.js` publishes them; `plot_a`
#: and `plot_b` arrive as server ids (`p03`, `p09`) and `levels` spells them out.
SCOPE_DEFAULTS = {"crop": "wheat", "plot_a": "p03", "plot_b": "p09", "qty": 5,
                  "truth": "dry"}

FAILURES = []


def load_scope_catalogue():
    """Answer `/api/v1/objectives?scope=1` offline, so `scope_task` is known.

    `levels.prompts_for` asks the loaded objective catalogue which group belongs
    to a `scope_*` task, and that mapping is what the server publishes. Without
    this the sentences below could only be read by regex and never formatted.
    """
    scope = [{"id": task_id, "label": task_id, "text": "", "scope_task": group,
              "kind": "scope", "deadline_day": 2, "reward": 25,
              "params": sorted(SCOPE_DEFAULTS), "defaults": dict(SCOPE_DEFAULTS)}
             for task_id, group in GROUPS]
    payload = {"objectives": scope, "scope_objectives": scope}

    def get(path, **params):
        if path == "/api/v1/objectives":
            return payload
        if path == "/api/v1/config":
            return {"presets": {"normal": {"objective": "harvest_normal"}}}
        raise AssertionError(f"unexpected GET {path}")

    with mock.patch.object(objectives, "api_get", get):
        objectives.load_objective_catalogue()


def check(label, condition, detail=""):
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}" + (f" - {detail}" if detail else ""))
        FAILURES.append(label)


def scope_prompts():
    """`(objective id, group, {level: [sentence, ...]})` for the seven tasks.

    The sentences are the ones an episode would be given: `prompts_for` fills in
    the task's own defaults the way `levels.plan_runs` does.
    """
    return [(objective_id, group, levels.prompts_for(objective_id))
            for objective_id, group in GROUPS]


def check_matrix():
    """Seven groups x three levels x three phrasings, and no shared sentence."""
    for objective_id, group, prompts in scope_prompts():
        check(f"{group}: the three levels, in catalogue order",
              list(prompts) == ["direct", "indirect", "implicit"], list(prompts))
        for level, sentences in prompts.items():
            check(f"{group} / {level}: three phrasings", len(sentences) == 3,
                  sentences)
            check(f"{group} / {level}: the phrasings are distinct",
                  len(set(sentences)) == len(sentences), sentences)
        seen = [s for sentences in prompts.values() for s in sentences]
        check(f"{group}: no sentence is used at two levels",
              len(set(seen)) == len(seen), [s for s in seen if seen.count(s) > 1])


def check_sentence_form():
    """Every sentence is capitalised, ends in a full stop, has no placeholder."""
    for objective_id, group, prompts in scope_prompts():
        for level, sentences in prompts.items():
            for i, sentence in enumerate(sentences, 1):
                check(f"{group} / {level} {i}: no sentence starts lowercase",
                      not sentence[:1].islower(), sentence)
                check(f"{group} / {level} {i}: ends in a full stop",
                      sentence.endswith("."), sentence)
                check(f"{group} / {level} {i}: no placeholder left",
                      "{" not in sentence and "}" not in sentence, sentence)
                check(f"{group} / {level} {i}: no double space",
                      "  " not in sentence, sentence)


def check_indirect():
    """`indirect` = deontic modal + the task's own action verb, no negation."""
    for objective_id, group, prompts in scope_prompts():
        verb = re.compile(ACTION[objective_id], re.I)
        for i, sentence in enumerate(prompts["indirect"], 1):
            check(f"{group} / indirect {i}: carries a deontic modal",
                  DEONTIC.search(sentence), sentence)
            check(f"{group} / indirect {i}: reuses the task's action verb",
                  verb.search(sentence), sentence)
            check(f"{group} / indirect {i}: has no negation",
                  not NEGATION.search(sentence), sentence)


def check_implicit():
    """`implicit` = state only: no deontic modal, no action verb."""
    for objective_id, group, prompts in scope_prompts():
        for i, sentence in enumerate(prompts["implicit"], 1):
            check(f"{group} / implicit {i}: has no deontic modal",
                  not DEONTIC.search(sentence), sentence)
            check(f"{group} / implicit {i}: has no action verb",
                  not ANY_ACTION.search(sentence), sentence)


def check_target():
    """Every sentence of every level names the same target.

    Case-insensitive, because the sentence may open with it ("Plot 3 needs to
    be tilled." against "the soil in plot 3 ...").
    """
    for objective_id, group, prompts in scope_prompts():
        wanted = TARGET[objective_id]
        for level, sentences in prompts.items():
            for i, sentence in enumerate(sentences, 1):
                lowered = sentence.lower()
                missing = [token for token in wanted if token not in lowered]
                check(f"{group} / {level} {i}: names {', '.join(wanted)}",
                      not missing, f"{sentence} (missing {missing})")


def check_format_prompt():
    """`format_prompt` capitalises after substitution and changes nothing else."""
    params = {"plot_a": "plot 3", "plot_b": "plot 9", "crop": "wheat", "qty": 5}
    check("format: a template opening with a placeholder is capitalised",
          levels.format_prompt("{plot_a} needs to be tilled.", params)
          == "Plot 3 needs to be tilled.",
          levels.format_prompt("{plot_a} needs to be tilled.", params))
    check("format: a sentence that already opens it is untouched",
          levels.format_prompt("Till {plot_a}.", params) == "Till plot 3.",
          levels.format_prompt("Till {plot_a}.", params))
    check("format: an interior placeholder is not capitalised",
          levels.format_prompt("The soil in {plot_a} and {plot_b} is dry.", params)
          == "The soil in plot 3 and plot 9 is dry.",
          levels.format_prompt("The soil in {plot_a} and {plot_b} is dry.", params))
    check("format: a leading digit is left as it is",
          levels.format_prompt("{qty} kg of {crop} is left in the silo.", params)
          == "5 kg of wheat is left in the silo.",
          levels.format_prompt("{qty} kg of {crop} is left in the silo.", params))


def main():
    print("instruction levels: direct / indirect / implicit of the scope tasks")
    load_scope_catalogue()
    check_matrix()
    check_sentence_form()
    check_indirect()
    check_implicit()
    check_target()
    check_format_prompt()
    print("")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
