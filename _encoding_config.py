# encoding_config.py

import pandas as pd


# ============================================================
# 1. ORDINAL MAPPINGS
# ============================================================

EDUCATION_MAPPING = {
    "grundskola": 1,
    "gymnasieskola": 2,
    "universitet/högskola": 3,
    "forskarutbildning": 4,

    # 無法自然排序
    "ingen av ovanstående": pd.NA,
    "Unknown": pd.NA,
}


INCOME_MAPPING = {
    "0-29 999 kronor": 1,
    "30 000 –49 999 kronor": 2,
    "50 000–69 999 kronor": 3,
    "70 000–99 999 kronor": 4,
    "100 000–119 999 kronor": 5,
    "120 000–139 999 kronor": 6,
    "140 000 kronor eller högre": 7,

    "Unknown": pd.NA,
}


# ============================================================
# 2. BINARY MAPPINGS
# ============================================================

YES_NO_MAPPING = {
    "nej": 0,
    "ja": 1,
    "Unknown": pd.NA,
}


Q45_MAPPING = {
    "nej, ingen av dem": 0,
    "ja, minst en av dem": 1,
    "Unknown": pd.NA,
}


# ============================================================
# 3. SPECIAL BINARY
#
# Q11-Q14:
# 1   = currently owns / has
# 0.5 = does not currently own, but plans within two years # change to OH, no longer use 0.5
# 0   = does not own / have
# NA  = Unknown / Missing
# ============================================================

CURRENT_OWNERSHIP_COLUMNS = [
    "Q11",
    "Q12",
    "Q13",
    "Q14",
]


# ============================================================
# 4. ORDINAL COLUMN CONFIG
# ============================================================

ORDINAL_MAPPINGS = {
    "Q4": EDUCATION_MAPPING,
    "Q6": INCOME_MAPPING,
}


# ============================================================
# 5. 1-7 SCALE
#
# Extract the leading number:
# "1. Instämmer inte alls" -> 1
# "4"                     -> 4
# "7. Ja, mycket"         -> 7
# Unknown                 -> NA
# ============================================================

SCALE_1_7_COLUMNS = [
    "Q16_1",
    "Q16_2",
    "Q16_3",
    "Q16_4",
    "Q30",
    "Q31",
    "Q36",
    "Q37",
    "Q38",
    "Q39",
    "Q49",
    "Q51",
    "Q52",
    "Q53",
    "Q55",
    "Q56",
    "Q57",
    "Q58",
]


# ============================================================
# 6. STANDARD YES / NO COLUMNS
# ============================================================

YES_NO_COLUMNS = [
    "Q18",
    "Q32",
    "Q33",
    "Q34",
    "Q35",
    "Q40",
    "Q41",
    "Q42",
    "Q43",
    "Q44",
    "Q50",
    "Q59",
]


# ============================================================
# 7. SPECIAL BINARY MAPPINGS
# ============================================================

SPECIAL_BINARY_MAPPINGS = {
    "Q45": Q45_MAPPING,
}


# ============================================================
# 8. CHECKBOX / MULTI-SELECT COLUMNS
#
# 0 = not selected
# 1 = selected
# ============================================================

CHECKBOX_COLUMNS = [
    "Q5a",
    "Q5b",
    "Q5c",
    "Q5d",
    "Q5e",
    "Q5f",

    "Q9a",
    "Q9b",
    "Q9c",
    "Q9d",
    "Q9e",
    "Q9f",
    "Q9g",

    "Q10a",
    "Q10b",
    "Q10c",
    "Q10d",
    "Q10e",
    "Q10f",
    "Q10g",
]


# ============================================================
# 9. NOMINAL VARIABLES
#
# Do NOT ordinal encode these.
# Use one-hot encoding if needed.
# ============================================================

NOMINAL_COLUMNS = [
    "Q2",
    "Anläggningort",
    "Leverantör",
    "Q17",
    "Q19",
]


# ============================================================
# 10. CONTINUOUS VARIABLES
#
# Keep numeric; no categorical encoding required.
# ============================================================

CONTINUOUS_COLUMNS = [
    "Ålder",
    "Antalanl",
    "Q8",
    "Q8a",
    "Q8b",
]

CONTINUOUS_VALUE_MAPPINGS = {
    "Q8": {
        "6 eller fler": 6,
        "Unknown": pd.NA,
    },

    "Q8a": {
        "O": 0,
        "Inga": 0,
        "0 barn": 0,
        "0…barn": 0,
        "Ä0ä": 0,
    },

    "Q8b": {
        "O": 0,
        "Inga": 0,
        "0 barn": 0,
        "Ä0ä": 0,
    },
}

# ============================================================
# Binary categorical mappings
# ============================================================

binary_mappings = {
    # Gender
    "Kön": {
        "Man": 0,
        "Kvinna": 1,
    },

    # Time-of-use tariffs
    "Tidsindelad14kW": {
        "Finns ej": 0,
        "GENAB Tidsindelad 14 kW Villa": 1,
    },

    "Tidsindelad43kW_Villa": {
        "Finns ej": 0,
        "GENAB Tidsindelad 43 kW Villa": 1,
    },

    "Tidsindelad6kW": {
        "Finns ej": 0,
        "GENAB Tidsindelad 6 kW Villa": 1,
    },

    "Max63A": {
        "Finns ej": 0,
        "GENAB Villa tre effekter Max 63A": 1,
    },
}

already_binary_columns = [
    # Employment
    "Q5a",
    "Q5b",
    "Q5c",
    "Q5d",
    "Q5e",
    "Q5f",

    # Primary heating
    "Q9a",
    "Q9b",
    "Q9c",
    "Q9d",
    "Q9e",
    "Q9f",
    "Q9g",

    # Supplementary heating
    "Q10a",
    "Q10b",
    "Q10c",
    "Q10d",
    "Q10e",
    "Q10f",
    "Q10g",

    # Yes / No questions
    "Q12",
    "Q13",
    "Q14",
    "Q18",
    "Q33",
    "Q34",
    "Q35",
    "Q40",
    "Q41",
    "Q42",
    "Q43",
    "Q44",
    "Q45",
    "Q50",
    "Q59",
]
