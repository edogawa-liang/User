# ============================================================
# Variable name mapping (consistent with Table 3)
# ============================================================

variable_map = {

    # # Treatment
    # "treatment": "Treatment group",

    # Awareness and Engagement
    "Q16_1-4_awareness": r"Energy awareness ($x_1$)",
    "Q30": r"Importance of influencing network costs ($x_2$)",
    "Q34": r"Tariff understanding ($x_3$)",
    "Q49": r"Interest in real-time information ($x_4$)",

    # Energy Technologies
    "Q11-14_investments": r"Technology investments ($x_5$)",
    "Q50_59_smart_management": r"Smart energy management ($x_6$)",

    # Household Resources and Constraints
    "Q5ab_employed": r"Employment status: Employed ($x_{7a}$)",
    "Q5e": r"Employment status: Retired ($x_{7b}$)",
    "Q5abe_combination": r"Employment status: Working retirees ($x_{7c}$)",
    "Q5_Other": r"Employment status: Other ($x_{7d}$)",

    "Q8": r"Household size ($x_8$)",
    "Q8a": r"Children aged 0–12 ($x_9$)",
    "Q8b": r"Children aged 13–19 ($x_{10}$)",
    "Ålder": r"Age ($x_{11}$)",
    "Q4": r"Education ($x_{12}$)",
    "Q6": r"Household income ($x_{13}$)",

    # Economic Incentives
    "log_kwh": r"Total electricity consumption ($x_{14}$)",

    "Q9be_non": r"Primary heating method: Non-electric heating ($x_{15a}$)",
    "Q9c_combination": r"Primary heating method: Combination ($x_{15b}$)",
    "Q9ad_electricity": r"Primary heating method: Electricity-based ($x_{15c}$)",
    "Q9_Other": r"Primary heating method: Other ($x_{15d}$)",
}

# ============================================================
# Short variable labels for correlation matrix
# ============================================================

variable_short_map = {
    "Q16_1-4_awareness": r"$x_1$",
    "Q30": r"$x_2$",
    "Q34": r"$x_3$",
    "Q49": r"$x_4$",

    "Q11-14_investments": r"$x_5$",
    "Q50_59_smart_management": r"$x_6$",

    "Q5ab_employed": r"$x_{7a}$",
    "Q5e": r"$x_{7b}$",
    "Q5abe_combination": r"$x_{7c}$",

    "Q8": r"$x_8$",
    "Q8a": r"$x_9$",
    "Q8b": r"$x_{10}$",
    "Ålder": r"$x_{11}$",
    "Q4": r"$x_{12}$",
    "Q6": r"$x_{13}$",

    "log_kwh": r"$x_{14}$",

    "Q9be_non": r"$x_{15a}$",
    "Q9c_combination": r"$x_{15b}$",
    "Q9ad_electricity": r"$x_{15c}$",
}



legend_prefix = {

    # Awareness and Engagement
    "Q16_1-4_awareness": "Awareness score",
    "Q30": "Importance rating",
    "Q49": "Interest rating",

    # Energy Technologies
    "Q11-14_investments": "Investment score",
    "Q50_59_smart_management": "Management score",

    # Household Resources and Constraints
    "Q8": "Household size",
    "Ålder": "Age",

    # Economic Incentives
    "log_kwh": "Log consumption",
}

legend_unit = {
    "Q8": " members",
    "Ålder": " years",
}



legend_map = {

    # Awareness and Engagement
    "Q16_1-4_awareness": lambda v: f"Score = {v:.2f}",
    "Q30": lambda v: f"Rating = {v:g}",
    "Q34": {
        0: "No",
        1: "Yes",
    },
    "Q49": lambda v: f"Rating = {v:g}",

    # Energy Technologies
    "Q11-14_investments": lambda v: f"Score = {v:g}",
    "Q50_59_smart_management": lambda v: f"Score = {v:g}",

    # Household Resources and Constraints
    "Q5e": {
        0: "Not retired only",
        1: "Retired only",
    },
    "Q5abe_combination": {
        0: "Not working retiree",
        1: "Working retiree",
    },
    "Q5_Other": {
        0: "No",
        1: "Yes",
    },
    "Q8": lambda v: f"{v:g} household members",

    "Q8a": {
        0: "Without children aged 0–12",
        1: "With children aged 0–12",
    },
    "Q8b": {
        0: "Without children aged 13–19",
        1: "With children aged 13–19",
    },

    "Ålder": lambda v: f"{v:g} years",

    "Q4": {
        1: "Compulsory school",
        2: "Upper secondary",
        3: "University/college",
        4: "Doctoral education",
    },

    "Q6": {
        1: "0–29,999 SEK",
        2: "30,000–49,999 SEK",
        3: "50,000–69,999 SEK",
        4: "70,000–99,999 SEK",
        5: "100,000–119,999 SEK",
        6: "120,000–139,999 SEK",
        7: "140,000+ SEK",
    },

    # Economic Incentives
    "log_kwh": lambda v: f"Log consumption = {v:.2f}",

    "Q9c_combination": {
        0: "Other heating types",
        1: "Combination heating",
    },
    "Q9ad_electricity": {
        0: "Other heating types",
        1: "Electricity-based heating",
    },
    "Q9_Other": {
        0: "No",
        1: "Yes",
    },
}