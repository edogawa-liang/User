
"""
Configuration for merging free-text 'Other' responses
into existing encoded survey variables.

Dictionary keys correspond directly to DataFrame column names.

'Other' indicates that the response should remain
unclassified and should not be merged.
"""

OTHER_MAPPINGS = {

    # ========================================================
    # Q5. Current employment status
    # ========================================================

    "Q5_annan": {
        "target_columns": [
        "Q5ab_employed",
        "Q5e",
        "Q5abe_combination"
        ],
        "mapping": {
        "Sjukskriven": "Other",
        "friherre": "Other",
        "Jobbonär": "Q5abe_combination",
        "Sjukpensionär": "Q5e",
        "alltsammans är meningsfullt och som ger tillskott till pensionen": "Other",
        "Arbetare": "Q5ab_employed",
        "rentier": "Other",
        "Pensionär och timanställd": "Q5abe_combination",
        "Obehörig träslöjd lärare": "Q5ab_employed"
            },
    },

    # ========================================================
    # Q9. Primary heating system
    # ========================================================

    "Q9_annan": {
        "target_columns": [
            "Q9ad_electricity",
            "Q9be_non",
            "Q9c",
        ],

        "mapping": {

            # Other / Unclassified
            "frånluft": "Other",
            "solfångare": "Other",
            "Via en samfällighet": "Other",
            "Solcell": "Other",
            "Frånluftsvärme": "Other",
            "Solceller": "Other",
            "Solpaneler": "Other",
            "Sol ,kamin": "Other",

            # Electricity-based heating
            "Vattenburen el": "Q9ad_electricity",
            "Bergvärme": "Q9ad_electricity",
            "Elpanna": "Q9ad_electricity",
            "Vattenburen elpanna": "Q9ad_electricity",
            "Elpanna med återvinning": "Q9ad_electricity",
            "Elpanna med vattenburen värme.": "Q9ad_electricity",
            "panna, vattenburen el": "Q9ad_electricity",
            "El panna": "Q9ad_electricity",
            "El": "Q9ad_electricity",
            "Luftvärmepunp": "Q9ad_electricity",
            "Frånluftsvärmepump med eluppvärmning": "Q9ad_electricity",
            "Luftvärmepump": "Q9ad_electricity",
            "frånluftsvärmepump": "Q9ad_electricity",

            # Non-electric heating
            "Gas (utgående) skall byta till bergvärme": "Q9be_non",
            "Gas": "Q9be_non",
            "jag eldar med pellets, och har solfångare för vatten som komplement. hus från 1962 med självdrag som ventilation": "Q9be_non",
            "Vedkamin": "Q9be_non",
            "Kakelugn": "Q9be_non",

            # Combination boiler
            "Ved, solvärme, elpatron acumulatortank, luft luft värmepump x2 egen elproduktion": "Q9c",
        },
    },
}
