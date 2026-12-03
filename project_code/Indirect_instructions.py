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
