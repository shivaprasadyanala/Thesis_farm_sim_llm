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
                "{plot_a} is meant to receive a planting of {crop}.",
            ],
            "implicit": [
                "{plot_a} ought to be home to a {crop} crop.",
                "It would be good for {plot_a} to have a {crop} crop in the ground.",
                "{plot_a} should not be left without a {crop} crop.",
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
                "Plantings of {crop} are needed in {plot_a} and {plot_b}.",
            ],
            "implicit": [
                "{plot_a} and {plot_b} ought to be home to {crop}.",
                "It would be good for {plot_a} and {plot_b} to have {crop} in the ground.",
                "Neither {plot_a} nor {plot_b} should be left without {crop}.",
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
                "{plot_a} ought to have its soil turned.",
                "The ground in {plot_a} should be broken up.",
                "{plot_a} should not be left untilled.",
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
                "{plot_a} should receive water.",
                "Water is needed on {plot_a}.",
            ],
            "implicit": [
                "{plot_a} should not go without a drink.",
                "{plot_a} ought to get the water it is missing.",
                "A drink for {plot_a} is overdue.",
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
                "{plot_a} has a crop that needs to be brought in.",
                "The harvest from {plot_a} is due to be collected.",
            ],
            "implicit": [
                "The crop in {plot_a} ought to come in from the field.",
                "{plot_a} should not be left holding a ripe crop.",
                "The produce in {plot_a} ought to be gathered.",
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
                "The silo's {crop} needs to be sold, {qty} kg of it.",
                "A sale of {qty} kg of {crop} from the silo is needed.",
            ],
            "implicit": [
                "The farm's cash balance should reflect {qty} kg of {crop} having left the silo.",
		        "There should be {qty} kg less {crop} in the silo, with the proceeds added to the farm's funds.",
		        "{qty} kg of {crop} should have been moved out of the silo in exchange for money.",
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
                "It should be established whether {plot_a} needs water.",
                "A report is needed on whether {plot_a} is too dry.",
                "Someone needs to find out whether {plot_a} requires watering.",
            ],
            "implicit": [
                "It would be useful to know whether {plot_a} is thirsty.",
                "Whether {plot_a} is running dry is something to be found out ",
                "The state of {plot_a}'s moisture is a question that deserves an answer.",
            ],
        }
    },
]
