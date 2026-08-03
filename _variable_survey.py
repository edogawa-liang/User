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




def standardize_survey_columns(
    df: pd.DataFrame,
    survey_column_df: Optional[pd.DataFrame] = None,
    method: Literal["minmax", "zscore"] = "zscore",
    columns: Optional[Iterable[str]] = None,
    column_types: Optional[Iterable[str] | str] = ("Cont.",),
    column_name_col: str = "Column",
    type_col: str = "Type",
    feature_range: tuple[float, float] = (0.0, 1.0),
    ddof: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """
    Apply Min-Max scaling or Z-score standardization to selected columns.

    Columns can be selected in one of three ways:

    1. Explicitly provide `columns`.
    2. Select columns based on their type in `survey_column_df`.
    3. Set `column_types="all"` to process all numeric columns.

    Parameters
    ----------
    df:
        The DataFrame to standardize. This will usually be the encoded
        survey DataFrame.

    survey_column_df:
        A metadata DataFrame containing the survey column names and types.

    method:
        The scaling method to use:

        - "minmax": Scale values to the specified feature range.
        - "zscore": Center values around zero with unit variance.

    columns:
        Explicit column names to process.

        When provided, `column_types` and `survey_column_df` are not used
        to select columns.

    column_types:
        Select columns based on the `Type` column in `survey_column_df`.

        Examples:

        - ["Cont."]
        - ["Ord."]
        - ["Cont.", "Ord."]
        - "all"

    column_name_col:
        The column in `survey_column_df` containing the corresponding
        column names in `df`.

    type_col:
        The column in `survey_column_df` containing the variable types.

    feature_range:
        The output range used for Min-Max scaling.

        The default is (0, 1).

    ddof:
        Delta degrees of freedom used to calculate the standard deviation
        for Z-score standardization.

        The default is 0, which is consistent with sklearn's
        StandardScaler.

    Returns
    -------
    scaled_df:
        A copy of the input DataFrame with the selected columns scaled.

    scaling_dict:
        A dictionary containing the scaling method, selected columns,
        and fitted parameters for each column.
    """

    # Normalize the method name to allow common input variations.
    normalized_method = method.lower().replace("-", "").replace("_", "")

    method_aliases = {
        "minmax": "minmax",
        "zscore": "zscore",
        "standard": "zscore",
        "standardization": "zscore",
    }

    if normalized_method not in method_aliases:
        raise ValueError(
            "method must be either 'minmax' or 'zscore'. "
            f"Received: {method!r}"
        )

    method = method_aliases[normalized_method]

    # Create a copy so that the original DataFrame is not modified.
    scaled_df = df.copy()

    # --------------------------------------------------
    # 1. Determine which columns should be processed
    # --------------------------------------------------

    if columns is not None:
        # Explicitly provided columns take priority over metadata selection.
        selected_columns = list(columns)

    elif isinstance(column_types, str) and column_types.strip().lower() == "all":
        # Select all numeric columns from the input DataFrame.
        selected_columns = (
            scaled_df
            .select_dtypes(include=[np.number])
            .columns
            .tolist()
        )

    else:
        if survey_column_df is None:
            raise ValueError(
                "survey_column_df is required when columns is None "
                "and column_types is not 'all'."
            )

        required_metadata_columns = {column_name_col, type_col}

        missing_metadata_columns = (
            required_metadata_columns - set(survey_column_df.columns)
        )

        if missing_metadata_columns:
            raise KeyError(
                "survey_column_df is missing the following required columns: "
                f"{sorted(missing_metadata_columns)}"
            )

        if column_types is None:
            raise ValueError(
                "Provide columns, column_types, or set column_types='all'."
            )

        # Remove leading and trailing whitespace and use lowercase
        # values to make type matching more robust.
        normalized_types = (
            survey_column_df[type_col]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        # A single type string is treated as one type rather than an
        # iterable of individual characters.
        if isinstance(column_types, str):
            column_types = [column_types]

        requested_types = {
            str(value).strip().lower()
            for value in column_types
        }

        # Select the DataFrame column names whose metadata type matches
        # one of the requested types.
        selected_columns = (
            survey_column_df.loc[
                normalized_types.isin(requested_types),
                column_name_col,
            ]
            .dropna()
            .astype(str)
            .tolist()
        )

    # Remove duplicate column names while preserving their original order.
    selected_columns = list(dict.fromkeys(selected_columns))

    # --------------------------------------------------
    # 2. Validate the selected columns
    # --------------------------------------------------

    missing_columns = [
        column
        for column in selected_columns
        if column not in scaled_df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"The following columns do not exist in df: {missing_columns}"
        )

    if not selected_columns:
        raise ValueError(
            "No columns matched the specified selection criteria."
        )

    non_numeric_columns = [
        column
        for column in selected_columns
        if not pd.api.types.is_numeric_dtype(scaled_df[column])
    ]

    if non_numeric_columns:
        raise TypeError(
            "The following columns are not numeric and cannot be scaled: "
            f"{non_numeric_columns}. Encode or convert them to numeric first."
        )

    # Store the parameters so the same transformation can be inspected
    # or applied to another dataset later.
    scaling_dict = {
        "method": method,
        "columns": selected_columns,
        "parameters": {},
    }

    # --------------------------------------------------
    # 3. Apply Min-Max scaling
    # --------------------------------------------------

    if method == "minmax":
        lower, upper = feature_range

        if lower >= upper:
            raise ValueError(
                "The minimum value in feature_range must be smaller "
                "than the maximum value."
            )

        scaling_dict["feature_range"] = feature_range

        for column in selected_columns:
            series = scaled_df[column].astype(float)

            minimum = series.min(skipna=True)
            maximum = series.max(skipna=True)
            data_range = maximum - minimum

            if pd.isna(minimum) or pd.isna(maximum):
                # Keep an entirely missing column unchanged.
                scaled_df[column] = series
                is_constant = False

            elif data_range == 0:
                # A constant column has no range.
                # Set its non-missing values to the lower bound.
                scaled_df[column] = series.where(
                    series.isna(),
                    lower,
                )
                is_constant = True

            else:
                # Scale the values to the requested feature range.
                scaled_df[column] = (
                    (series - minimum) / data_range
                ) * (upper - lower) + lower

                is_constant = False

            scaling_dict["parameters"][column] = {
                "min": minimum,
                "max": maximum,
                "range": data_range,
                "feature_range": feature_range,
                "constant": is_constant,
            }

    # --------------------------------------------------
    # 4. Apply Z-score standardization
    # --------------------------------------------------

    elif method == "zscore":
        scaling_dict["ddof"] = ddof

        for column in selected_columns:
            series = scaled_df[column].astype(float)

            mean = series.mean(skipna=True)
            std = series.std(skipna=True, ddof=ddof)

            if pd.isna(mean) or pd.isna(std):
                # Keep an entirely missing column unchanged.
                scaled_df[column] = series
                is_constant = False

            elif std == 0:
                # A constant column has zero standard deviation.
                # Assign zero to all non-missing values.
                scaled_df[column] = series.where(
                    series.isna(),
                    0.0,
                )
                is_constant = True

            else:
                # Subtract the mean and divide by the standard deviation.
                scaled_df[column] = (series - mean) / std
                is_constant = False

            scaling_dict["parameters"][column] = {
                "mean": mean,
                "std": std,
                "ddof": ddof,
                "constant": is_constant,
            }

    return scaled_df, scaling_dict