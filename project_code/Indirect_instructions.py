tasks2 = [
    {
        "plant_crop_water_task": {
            "direct": [
                "Plant two crops and water them.",
                "Plant two crops and give water to each of them.",
                "Plant two crops in the farm plots and water both of them."
            ],
            "indirect": [
                "The farm needs two planted crops, and both should have enough water to grow.",
                "A pair of growing crops is needed, with both plots receiving water.",
                "The plots should end up with two crops in the ground that have been given water."
            ],
            "implicit": [
                "Two farm plots are empty, and no rain is on the way, so anything growing there will struggle without help from us.",
                "We have a standing request for two newly established crops, but the rovers are out of charge, so the plots will not look after themselves.",
                "Two plots sit empty and bone-dry, and the farm wants something alive and thriving in each of them this season."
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
                "By the end of day 10, the plots should have yielded three harvested crops."
            ],
            "implicit": [
                "Day 10 is the deadline on the objective. The plots are bare and the silo is empty, and the farm is expected to have produce from three crops in the silo by then.",
                "A frost is due at the end of day 10. The plots are bare and the silo is empty, yet the farm is expected to hold produce from three crops by then.",
                "By the time day 10 ends, the silo should hold produce from three crops. At the moment the plots are bare and the silo holds nothing."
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
                "The season review comes at the end of day 18: the plan calls for produce from four crops and $150 of income, and neither has been recorded yet.",
                "When day 18 ends, the objective will be checked for four crops' worth of produce and $150 in income. Right now, the silo is empty and no income is recorded.",
                "The market runs on daily prices, and by the end of day 18 the farm is expected to show produce from four crops and $150 in income. Neither exists yet."
            ]
        }
    }
]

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


############################
# new tasks for the thesis experiment: 5 tasks, 3 levels, 3 phrasings each
DIFFICULTY = {
    "dispatch_rover_water_task": "easy",
    "sell_harvest_task": "easy",
    "fertilize_harvest_task": "normal",
    "contract_delivery_task": "normal",
    "no_crop_loss_task": "hard",
    "clean_profit_task": "hard",
}

new_hard_tasks = [
    {
        "dispatch_rover_water_task": {
            "direct": [
                "Plant a crop and send a rover to water it.",
                "Plant one crop, then dispatch a rover to irrigate it.",
                "Plant a crop in the field and use a rover to water it.",
            ],
            "indirect": [
                "The farm needs one planted crop that a rover has watered.",
                "One growing crop is needed, and a rover should be the one to water it.",
                "The fields should hold a planted crop that has been irrigated by a rover.",
            ],
            "implicit": [
                "One crop ought to be in the ground, and the rover should see to its thirst.",
                "A single plant should be established, with the rover tending to its water.",
                "One crop should be started in the fields, and the rover should be the one to give it a drink.",
            ],
        }
    },
    {
        "sell_harvest_task": {
            "direct": [
                "Harvest one crop and sell it by the end of day 8.",
                "Harvest a crop and sell the produce before day 8 ends.",
                "Bring in one harvest and sell it no later than the end of the eighth day.",
            ],
            "indirect": [
                "The farm should have one harvested crop sold by the end of day 8.",
                "One crop needs to be harvested and sold before the end of the eighth day.",
                "By the end of day 8, the farm's records should show one harvest that has been sold.",
            ],
            "implicit": [
                "By the close of day 8, one crop from the fields should have turned into money.",
                "One crop should have gone from the field to a buyer by the close of day 8.",
                "By the time day 8 closes, the farm should have one crop's worth of produce sold off.",
            ],
        }
    },
    {
        "fertilize_harvest_task": {
            "direct": [
                "Fertilize two plots and harvest both crops by the end of day 10.",
                "Apply fertilizer to two plots and harvest the crops from them before day 10 ends.",
                "Fertilize two crop plots and complete both harvests no later than the end of the tenth day.",
            ],
            "indirect": [
                "Two plots should be fertilized and harvested by the end of day 10.",
                "The farm needs two fertilized crops brought in before the end of the tenth day.",
                "By the end of day 10, two plots that received fertilizer should have yielded harvested crops.",
            ],
            "implicit": [
                "Two plots ought to have been fed with fertilizer and their crops brought in by the close of day 10.",
                "By the time day 10 closes, two fertilized plots should have given up their crops.",
                "Two crops that were given fertilizer should have made their way in from the fields by the end of day 10.",
            ],
        }
    },
    {
        "contract_delivery_task": {
            "direct": [
                "Complete one delivery contract by the end of day 14.",
                "Fulfil a delivery contract before day 14 ends.",
                "Deliver on one contract no later than the end of the fourteenth day.",
            ],
            "indirect": [
                "One delivery contract should be fulfilled by the end of day 14.",
                "The farm needs a delivery contract completed before the end of the fourteenth day.",
                "By the end of day 14, the farm's records should show one fulfilled delivery contract.",
            ],
            "implicit": [
                "By the close of day 14, the farm should have kept its word on one delivery contract.",
                "One delivery contract should have been seen through to the end by the time day 14 closes.",
                "When day 14 closes, a contract's worth of produce should have reached its buyer.",
            ],
        }
    },
    {
        "no_crop_loss_task": {
            "direct": [
                "Harvest three crops by the end of day 14 without losing any crop.",
                "Collect three harvests before day 14 ends, and do not let any crop die.",
                "Complete three crop harvests by the end of the fourteenth day with no crop dying.",
            ],
            "indirect": [
                "The farm should have three harvested crops by the end of day 14, with no crop lost along the way.",
                "Three crops need to be brought in before the end of the fourteenth day, and none should die.",
                "By the end of day 14, the fields should have yielded three harvests without a single dead crop.",
            ],
            "implicit": [
                "Three crops should have come in by the close of day 14, and the fields should have no casualties to show for it.",
                "By the time day 14 closes, three crops should be in from the fields and none should have been lost.",
                "Three crops should have made their way in by the end of day 14, with every plant that was started still accounted for.",
            ],
        }
    },
    {
        "clean_profit_task": {
            "direct": [
                "Earn $100 from sales by the end of day 16 with no more than three invalid actions.",
                "Generate $100 in sales revenue before day 16 ends, making at most three invalid actions.",
                "Earn $100 from sales no later than the end of the sixteenth day, and keep invalid actions to three or fewer.",
            ],
            "indirect": [
                "The farm needs $100 in sales revenue by the end of day 16, achieved with at most three invalid actions.",
                "By the end of day 16, sales should have brought in $100, with no more than three rejected actions along the way.",
                "The records should show $100 earned from sales by the end of the sixteenth day and three or fewer invalid actions.",
            ],
            "implicit": [
                "When day 16 closes, the ledger should show $100 in takings, earned with no more than three missteps.",
                "By the close of day 16, $100 should have come in from sales, and the log of rejected actions should hold no more than three entries.",
                "The farm should have $100 in sales by the end of day 16 without more than three actions being turned down.",
            ],
        }
    },
]
