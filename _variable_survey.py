# 1. 變數選項合併 (做了)

# 2. function 指定要合併欄位 並選擇方法 Ex: 平均, Factor score (做了, factor score還沒加)

# 3. 輸入題號 檢查欲合併組別的Cronbach's α Check (做了)

# 4. EFA (做了)

# 5. encoding survey columns (做了, 但還要檢查)



from typing import Any, Optional, Sequence, Iterable, Literal
import pandas as pd
import numpy as np
from scipy import stats



def merge_categories(
    df: pd.DataFrame,
    column: str,
    categories: Sequence[Any],
    new_category: Any,
) -> pd.DataFrame:
    """
    Merge multiple categories into a new category.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    column : str
        Column to modify.

    categories : sequence
        Categories to merge.

    new_category : Any
        New category name.

    Returns
    -------
    pandas.DataFrame
        DataFrame with merged categories.
    """
    df = df.copy()

    df.loc[
        df[column].isin(categories),
        column,
    ] = new_category

    return df


def merge_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    method: str,
    new_column: str,
) -> pd.DataFrame:

    df = df.copy()

    values = df[list(columns)].apply(
        pd.to_numeric, errors="coerce"
    )

    if method == "mean":
        df[new_column] = values.mean(axis=1)

    elif method == "any":
        df[new_column] = values.eq(1).any(axis=1).astype(int)

    else:
        raise ValueError(
            f"Unsupported method: {method}"
        )

    return df.drop(columns=list(columns))


import pandas as pd
import numpy as np
from scipy import stats

def check_post_treatment(data, variable):
    """
    Compare a transformed model variable between respondents who completed
    the survey before vs. on/after their tariff start date.

    PreSurvey = 1: survey completed before tariff start
    PreSurvey = 0: survey completed on/after tariff start

    All variables are assumed to have already been encoded/transformed
    for use in the final model.

    Welch's t-test is used to compare the two groups.

    This is a diagnostic check for possible post-treatment measurement.
    It does NOT establish that the tariff caused the difference.
    """

    # Keep only observations with non-missing values
    df = data[["PreSurvey", variable]].dropna().copy()

    if df.empty:
        return {
            "variable": variable,
            "error": "No non-missing observations"
        }

    # Split into survey-before-tariff and survey-after-tariff groups
    before = df.loc[
        df["PreSurvey"] == 1,
        variable
    ]

    after = df.loc[
        df["PreSurvey"] == 0,
        variable
    ]

    # Both groups must contain observations
    if len(before) == 0 or len(after) == 0:
        return {
            "variable": variable,
            "n_before": len(before),
            "n_after": len(after),
            "error": "One PreSurvey group has no observations"
        }

    # Welch's two-sample t-test
    t_stat, p_value = stats.ttest_ind(
        after,
        before,
        equal_var=False,
        nan_policy="omit"
    )

    return {
        "variable": variable,
        "n_before": len(before),
        "n_after": len(after),
        "mean_before": round(before.mean(), 4),
        "mean_after": round(after.mean(), 4),
        "difference_after_minus_before": round(
            after.mean() - before.mean(), 4
        ),
        "t_stat": round(t_stat, 4),
        "p_value": round(p_value, 4)
    }