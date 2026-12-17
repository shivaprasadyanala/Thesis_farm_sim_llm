tasks =  [
    {
        "plant_crop_water_task": {
            "direct": [
                "Plant two crops and water them.",
                "Plant two crops and apply water to them to maintain their hydration.",
                "Plant two crops in the fields and water both of them."
            ],
            "indirect": [
                "The farm needs two planted crops, and both should have enough water to grow.",
                "A pair of growing crops is needed, with neither plot allowed to dry out.",
                "The fields should end up with two healthy crops that have not been allowed to dry out."
            ],
            "implicit": [
                "Two crops ought to be in the fields, with neither left parched.",
                "Two plants should be established in the fields, and their thirst should not be overlooked.",
                "Two crops should be started in the fields, and neither should go without a drink."
            ]
        }
    },
    {
        "harvest_crop_task": {
            "direct": [
                "Harvest three crops by the end of day 10.",
                "Collect the harvest from three crops before day 10 ends.",
                "Complete three crop harvests no later than the end of the tenth day."
            ],
            "indirect": [
                "The farm should have three harvested crops by the end of day 10.",
                "Three crops need to be brought in before the end of the tenth day.",
                "By the end of day 10, the fields should have yielded three harvested crops."
            ],
            "implicit": [
                "Whatever the farm has brought in by the close of day 10 should add up to three crops.",
                "By the time day 10 closes, the farm should be able to account for three crops brought in from the fields.",
                "Three crops should have made their way in from the fields by the end of day 10."
            ]
        }
    },
    {
        "harvest_crop_earn_money_task": {
            "direct": [
                "Harvest four crops and earn $150 from sales by the end of day 18.",
                "Before the eighteenth day ends, harvest four crops and generate $150 in sales revenue.",
                "Earn $150 from sales and harvest four crops before the end of day 18."
            ],
            "indirect": [
                "The farm needs four harvested crops and $150 in sales revenue before the end of day 18.",
                "By the end of day 18, four crops should be harvested and produce sales should bring in $150.",
                "The farm's records should show four harvests and $150 earned from sales by the end of the eighteenth day."
            ],
            "implicit": [
                "When day 18 closes, the farm's books should reflect four completed crop yields and $150 in sales.",
                "The ledger at the close of day 18 should show four crops' worth of produce and $150 from customers.",
                "By the time day 18 closes, the farm should have four crops gathered and $150 in takings."
            ]
        }
    }
]

PARAMS = {
    "crop": "wheat",          # crop being planted / harvested / sold
    "crop_b": "carrots",      # a second crop sitting in the silo (sell_only)
    "plot_a": "plot 3",       # primary target
    "plot_b": "plot 9",       # second target (plant_two_plots_task)
    "qty": "5",               # kg to sell
}

# Scope tasks: the same request, three sentence forms - one dimension per level.
#
#   direct    imperative request, the reader is the agent
#             "Till plot 3."
#   indirect  deontic request about the target, the task's own action verb, no
#             negation  "Plot 3 needs to be tilled."
#   implicit  declarative description of the state that is missing: no deontic
#             modal and no action verb, so the goal has to be inferred
#             "The soil in plot 3 has not been broken up yet."
#
# Every level names the target explicitly (the plot, or the silo with its crop
# and quantity) and nothing else varies: `indirect` adds a deontic modal to the
# action verb, `implicit` swaps the request for a fact. All three levels carry
# the same three phrasings per group, and `farm_agent.levels.format_prompt`
# capitalises a sentence after its placeholders are filled in, so a template may
# open with one. `test_instruction_levels.py` asserts each of these invariants.
scope_tasks = [
    {
        "plant_single_plot_task": {
            "direct": [
                "Plant {crop} in {plot_a}.",
                "Sow {crop} in {plot_a}.",
                "Plant one {crop} crop in {plot_a}.",
            ],
            "indirect": [
                "{plot_a} should have {crop} planted in it.",
                "A {crop} crop needs to be planted in {plot_a}.",
                "{plot_a} is to be planted with {crop}.",
            ],
            "implicit": [
                "{plot_a} has no {crop} in the ground yet.",
                "The ground in {plot_a} is still bare of {crop}.",
                "{crop} is not growing in {plot_a} yet.",
            ],
        }
    },
    {
        "plant_two_plots_task": {
            "direct": [
                "Plant {crop} in {plot_a} and {plot_b}.",
                "Sow {crop} in both {plot_a} and {plot_b}.",
                "Plant one {crop} crop each in {plot_a} and {plot_b}.",
            ],
            "indirect": [
                "{plot_a} and {plot_b} should each have {crop} planted in them.",
                "A {crop} crop needs to be planted in each of {plot_a} and {plot_b}.",
                "{plot_a} and {plot_b} are each to be planted with {crop}.",
            ],
            "implicit": [
                "Neither {plot_a} nor {plot_b} has any {crop} in the ground yet.",
                "{plot_a} and {plot_b} are both still bare of {crop}.",
                "There is no {crop} growing in {plot_a} or {plot_b} yet.",
            ],
        }
    },
    {
        "till_only_task": {
            "direct": [
                "Till {plot_a}.",
                "Till the soil in {plot_a}.",
                "Turn over the soil of {plot_a} by tilling it.",
            ],
            "indirect": [
                "{plot_a} needs to be tilled.",
                "The soil in {plot_a} should be tilled.",
                "Tilling is needed on {plot_a}.",
            ],
            "implicit": [
                "The soil in {plot_a} has not been broken up yet.",
                "The ground in {plot_a} is still unbroken.",
                "The soil in {plot_a} is still in its original, compacted state.",
            ],
        }
    },
    {
        "water_only_task": {
            "direct": [
                "Water {plot_a}.",
                "Give {plot_a} a watering.",
                "Apply water to {plot_a}.",
            ],
            "indirect": [
                "{plot_a} needs to be watered.",
                "The soil in {plot_a} should be watered.",
                "Watering is needed on {plot_a}.",
            ],
            "implicit": [
                "The soil in {plot_a} is still dry.",
                "{plot_a} is parched.",
                "The earth in {plot_a} is dry and cracked.",
            ],
        }
    },
    {
        "harvest_only_task": {
            "direct": [
                "Harvest the crop in {plot_a}.",
                "Collect the harvest from {plot_a}.",
                "Harvest {plot_a}.",
            ],
            "indirect": [
                "The crop in {plot_a} should be harvested.",
                "The {crop} in {plot_a} needs to be harvested.",
                "Harvesting is needed on {plot_a}.",
            ],
            "implicit": [
                "The {crop} in {plot_a} is ripe and still standing in the ground.",
                "{plot_a} is still holding a fully grown {crop} crop.",
                "The {crop} in {plot_a} has reached full size and is still in the field.",
            ],
        }
    },
    {
        "sell_only_task": {
            "direct": [
                "Sell {qty} kg of {crop} from the silo.",
                "Sell {qty} kg of the {crop} stored in the silo.",
                "From the silo, sell {qty} kg of {crop}.",
            ],
            "indirect": [
                "{qty} kg of {crop} from the silo should be sold.",
                "{qty} kg of the silo's {crop} needs to be sold.",
                "Selling {qty} kg of {crop} from the silo is needed.",
            ],
            "implicit": [
                "{qty} kg of {crop} is still sitting in the silo.",
                "The silo still holds {qty} kg of {crop}.",
                "None of the {qty} kg of {crop} has left the silo yet.",
            ],
        }
    },
    {
        "inspect_only_task": {
            "direct": [
                "Check whether {plot_a} needs water.",
                "Look at the soil moisture of {plot_a} and tell me whether it is dry.",
                "Inspect {plot_a} and report whether it needs watering.",
            ],
            "indirect": [
                "{plot_a} needs to be inspected to see whether it needs water.",
                "The soil moisture of {plot_a} should be inspected to see whether it is dry.",
                "Inspecting {plot_a} is needed to tell whether it needs watering.",
            ],
            "implicit": [
                "Whether {plot_a} is dry is not known yet.",
                "Nobody has yet established whether {plot_a} is dry.",
                "The moisture level in {plot_a} is still uncertain.",
            ],
        }
    },
]
