# 1. 欄位名稱重新命名(做了)
# 2. 刪掉不必要的欄位(做了)
# 3. 製作欄位對應瑞典語問題, 英語問題的dict(做了)
# 4. 指定欄位類別(做了)
# 5. 把變數選項 cat ord 改成數字, ex: 1=非常不同意, 2=不同意, 3=中立, 4=同意, 5=非常同意 (還要檢查)


from typing import Any, Optional, Sequence
import pandas as pd


def rename_columns_from_mapping(
    df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    current_name_col: str,
    new_name_col: str,
    inplace: bool = False,
    strip_names: bool = True,
    show_unmatched: bool = True,
) -> pd.DataFrame:
    """
    Rename DataFrame columns using a mapping DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame whose columns will be renamed.
    mapping_df : pd.DataFrame
        DataFrame containing the old and new column names.
    current_name_col : str
        Column in mapping_df containing the current column names.
    new_name_col : str
        Column in mapping_df containing the new column names.
    inplace : bool, default False
        If True, modify the original DataFrame.
        If False, return a renamed copy.
    strip_names : bool, default True
        Whether to remove leading and trailing whitespace
        from column names before matching.
    show_unmatched : bool, default True
        Whether to print DataFrame columns that were not found
        in the mapping table.

    Returns
    -------
    pd.DataFrame
        DataFrame with renamed columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if not isinstance(mapping_df, pd.DataFrame):
        raise TypeError("mapping_df must be a pandas DataFrame.")

    required_columns = {current_name_col, new_name_col}
    missing_mapping_columns = required_columns - set(mapping_df.columns)

    if missing_mapping_columns:
        raise KeyError(
            "The following columns are missing from mapping_df: "
            f"{sorted(missing_mapping_columns)}"
        )

    result_df = df if inplace else df.copy()
    mapping = mapping_df[[current_name_col, new_name_col]].copy()

    # Remove rows with missing old or new column names
    mapping = mapping.dropna(
        subset=[current_name_col, new_name_col]
    )

    # Convert mapping values to strings
    mapping[current_name_col] = (
        mapping[current_name_col].astype(str)
    )
    mapping[new_name_col] = (
        mapping[new_name_col].astype(str)
    )

    if strip_names:
        # Remove leading and trailing whitespace
        mapping[current_name_col] = (
            mapping[current_name_col].str.strip()
        )
        mapping[new_name_col] = (
            mapping[new_name_col].str.strip()
        )

        result_df.columns = [
            str(column).strip()
            for column in result_df.columns
        ]

    # Check whether one current name maps to multiple new names
    duplicated_current_names = mapping.loc[
        mapping[current_name_col].duplicated(keep=False),
        current_name_col,
    ].unique()

    if len(duplicated_current_names) > 0:
        raise ValueError(
            "Duplicate current column names were found in mapping_df: "
            f"{duplicated_current_names.tolist()}"
        )

    # Create the rename dictionary
    rename_dict = dict(
        zip(
            mapping[current_name_col],
            mapping[new_name_col],
        )
    )

    # Find columns without a matching value in the mapping table
    unmatched_columns = [
        column
        for column in result_df.columns
        if column not in rename_dict
    ]

    if show_unmatched and unmatched_columns:
        print("Columns not found in the mapping table:")
        print(unmatched_columns)

    # Rename matching columns
    result_df.rename(
        columns=rename_dict,
        inplace=True,
    )

    return result_df


def drop_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """
    Drop specified columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : sequence of str
        Columns to remove.

    Returns
    -------
    pandas.DataFrame
        DataFrame with the specified columns removed.
    """
    return df.drop(
    columns=columns,
    errors="ignore",
)

