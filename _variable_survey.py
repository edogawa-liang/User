# 1. 變數選項合併 (做了)

# 2. function 指定要合併欄位 並選擇方法 Ex: 平均, Factor score (做了, factor score還沒加)

# 3. 輸入題號 檢查欲合併組別的Cronbach's α Check (做了)

# 4. EFA (做了)



from typing import Any, Optional, Sequence
import pandas as pd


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






def encode_survey_columns(
    df: pd.DataFrame,
    survey_column_df: pd.DataFrame,
    question_column: str = "Question",
    type_column: str = "Type",
    ordinal_orders: Optional[
        dict[str, list[Any]]
    ] = None,
) -> tuple[pd.DataFrame, dict[str, dict[Any, int]]]:
    """
    Convert categorical and ordinal survey columns into numeric values.

    Rules
    -----
    Cat.:
        - Yes/No columns are converted to Yes=1 and No=0.
        - Other categorical columns are one-hot encoded.

    Ord.:
        - Values are converted according to their specified order.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    survey_column_df : pandas.DataFrame
        Survey metadata containing question names and types.

    question_column : str, default "Question"
        Column in survey_column_df containing DataFrame column names.

    type_column : str, default "Type"
        Column in survey_column_df containing survey variable types.

    ordinal_orders : dict, optional
        Additional or replacement ordinal orders.
        Keys are question column names and values are ordered lists.

    Returns
    -------
    tuple
        encoded_df:
            DataFrame with encoded columns.

        encoding_dict:
            Dictionary containing the numeric mapping used for each
            ordinal or binary categorical column.
    """
    encoded_df = df.copy()

    default_ordinal_orders = {
        "age": [
            "Under 30",
            "30–39",
            "40–49",
            "50–59",
            "60–69",
            "70+",
        ],
        "education": [
            "Primary",
            "Upper Secondary/Vocational",
            "College/University",
            "Graduate",
            "Other",
        ],
        "income": [
            "SEK 0–29,999",
            "30,000–49,999",
            "50,000–69,999",
            "70,000–99,999",
            "100,000–119,999",
            "120,000–139,999",
            "140,000+",
            "Prefer not to answer",
        ],
        "scale_1_7": [
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
        ],
    }

    if ordinal_orders is None:
        ordinal_orders = {}

    encoding_dict = {}

    type_dict = (
        survey_column_df
        .set_index(question_column)[type_column]
        .to_dict()
    )

    columns_to_remove = []
    one_hot_dataframes = []

    for column in df.columns:
        column_type = type_dict.get(column)

        if column_type == "Cat.":
            unique_values = (
                df[column]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
                .tolist()
            )

            normalized_values = {
                value.lower(): value
                for value in unique_values
            }

            yes_no_values = set(
                normalized_values.keys()
            )

            if (
                len(unique_values) == 2
                and yes_no_values == {"ja", "nej"}
            ):
                mapping = {
                    normalized_values["nej"]: 0,
                    normalized_values["ja"]: 1,
                }

                encoded_df[column] = (
                    df[column]
                    .astype("string")
                    .str.strip()
                    .map(mapping)
                )

                encoding_dict[column] = mapping

            else:
                one_hot_df = pd.get_dummies(
                    df[column],
                    prefix=column,
                    dummy_na=False,
                    dtype=int,
                )

                one_hot_dataframes.append(
                    one_hot_df
                )

                columns_to_remove.append(
                    column
                )

        elif column_type == "Ord.":
            if column in ordinal_orders:
                order = ordinal_orders[column]

            else:
                column_values = set(
                    df[column]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .unique()
                )

                matching_orders = [
                    order
                    for order in default_ordinal_orders.values()
                    if column_values.issubset(
                        set(order)
                    )
                ]

                if len(matching_orders) == 0:
                    raise ValueError(
                        f"No ordinal order was found for "
                        f"column: {column}"
                    )

                order = matching_orders[0]

            mapping = {
                value: index + 1
                for index, value in enumerate(order)
            }

            encoded_df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .map(mapping)
            )

            encoding_dict[column] = mapping

    if columns_to_remove:
        encoded_df = encoded_df.drop(
            columns=columns_to_remove
        )

    if one_hot_dataframes:
        encoded_df = pd.concat(
            [
                encoded_df,
                *one_hot_dataframes,
            ],
            axis=1,
        )

    return encoded_df, encoding_dict