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




from typing import Sequence, Optional
import pandas as pd


def merge_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    method: str,
    new_column: str,
    drop_original: bool = True,
    weights: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """
    Merge multiple columns into a new column.

    Methods:
        mean : Row-wise mean (weighted mean if weights provided).
        sum  : Row-wise sum (weighted sum if weights provided).
        any  : Return 1 if at least one column equals 1.
        both : Return 1 if all specified columns equal 1.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : Sequence[str]
        Columns to merge.

    method : str
        Merging method: 'mean', 'sum', 'any', or 'both'.

    new_column : str
        Name of the merged column.

    drop_original : bool, default True
        Whether to drop the original columns.

    weights : Sequence[float], optional
        Weights corresponding to columns, in the same order.
        Supported for 'sum' and 'mean' only.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing the merged column.
    """

    df = df.copy()
    columns = list(columns)

    if not columns:
        raise ValueError("At least one column must be specified.")

    values = df[columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if weights is not None:
        if method not in ("sum", "mean"):
            raise ValueError(
                "Weights are only supported for 'sum' and 'mean'."
            )

        if len(weights) != len(columns):
            raise ValueError(
                "Number of weights must match number of columns."
            )

        weights = pd.Series(
            weights,
            index=columns,
            dtype=float
        )

    if method == "sum":
        if weights is None:
            df[new_column] = values.sum(axis=1, min_count=1)
        else:
            df[new_column] = values.mul(weights).sum(
                axis=1, min_count=1
            )

    elif method == "mean":
        if weights is None:
            df[new_column] = values.mean(axis=1)
        else:
            weighted_values = values.mul(weights)
            valid_weights = values.notna().mul(weights)

            numerator = weighted_values.sum(axis=1, min_count=1)
            denominator = valid_weights.sum(axis=1)

            df[new_column] = numerator.div(
                denominator.where(denominator.ne(0))
            )

    elif method == "any":
        df[new_column] = values.eq(1).any(axis=1).astype(int)

    elif method == "both":
        df[new_column] = values.eq(1).all(axis=1).astype(int)

    else:
        raise ValueError(
            f"Unsupported method: {method}"
        )

    if drop_original:
        df = df.drop(columns=columns)

    return df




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


import pandas as pd

OPTION_LABELS = {
    # Q5 - Employment status
    "Q5a": "Employed",
    "Q5b": "Self-employed",
    "Q5c": "Unemployed / Looking for work",
    "Q5d": "Student",
    "Q5e": "Retired",
    "Q5f": "Other",

    # Q9 - Primary heating system
    "Q9a": "Direct electric heating",
    "Q9b": "Boiler",
    "Q9c": "Combination boiler",
    "Q9d": "Heat pump",
    "Q9e": "District heating",
    "Q9f": "Don't know",
    "Q9g": "Other",
}


def count_option_combinations(df, columns):
    """
    Count respondents for each exact combination of selected options.

    Option labels are automatically retrieved from OPTION_LABELS.
    Only values equal to 1 are treated as selected.
    """

    # Check that all requested columns exist
    missing_cols = [col for col in columns if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    # Convert values to numeric
    options = df[columns].apply(pd.to_numeric, errors="coerce")

    # Format option names using the predefined labels
    def format_option(col):
        label = OPTION_LABELS.get(col)
        return f"{col} ({label})" if label else col

    # Create a combination label for each respondent
    combinations = options.eq(1).apply(
        lambda row: (
            " + ".join(format_option(col) for col in row.index[row])
            if row.any()
            else "None"
        ),
        axis=1
    )

    # Count each exact combination
    result = (
        combinations
        .value_counts()
        .rename_axis("Combination")
        .reset_index(name="Respondents")
    )

    return result