# 1. 變數選項合併 (做了)

# 2. function 指定要合併欄位 並選擇方法 Ex: 平均, Factor score (做了, factor score還沒加)

# 3. 輸入題號 檢查欲合併組別的Cronbach's α Check (做了)

# 4. EFA (做了)

# 5. encoding survey columns (做了, 但還要檢查)



from typing import Any, Optional, Sequence, Iterable, Literal
import pandas as pd
import numpy as np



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
    """
    Merge multiple columns into a new column.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : sequence of str
        Columns to merge.

    method : str
        Merge method.
        Currently supported:
        - "mean"

    new_column : str
        Name of the new column.

    Returns
    -------
    pandas.DataFrame
        DataFrame with the merged column.
    """
    df = df.copy()

    if method == "mean":
        numeric_df = (
            df[columns]
            .astype(str)
            .str.extract(r"^(\d+)")
            .astype(float)
        )

        df[new_column] = numeric_df.mean(axis=1)

    else:
        raise ValueError(
            f"Unsupported method: {method}"
        )

    df = df.drop(columns=columns)

    return df



# missing

from typing import Optional, Sequence



