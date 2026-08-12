# 1. 欄位名稱重新命名(做了)
# 2. 刪掉不必要的欄位(做了)
# 3. 製作欄位對應瑞典語問題, 英語問題的dict(做了)
# 4. 指定欄位類別(做了)
# 5. 把變數選項 cat ord 改成數字, ex: 1=非常不同意, 2=不同意, 3=中立, 4=同意, 5=非常同意 (還要檢查)


from typing import Any, Optional, Sequence, Iterable, Literal
import pandas as pd
import numpy as np  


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


from typing import Sequence
import pandas as pd


def drop_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    drop_prefix: bool = False,
) -> pd.DataFrame:
    """
    Drop specified columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : sequence of str
        Columns to remove.

        If drop_prefix=False, only exact column names are removed.

        If drop_prefix=True, all columns starting with any of the
        specified strings are removed.

    drop_prefix : bool, default False
        Whether to treat `columns` as prefixes.

    Returns
    -------
    pandas.DataFrame
        DataFrame with the specified columns removed.
    """

    if drop_prefix:
        columns_to_drop = [
            col
            for col in df.columns
            if any(col.startswith(prefix) for prefix in columns)
        ]
    else:
        columns_to_drop = list(columns)

    return df.drop(
        columns=columns_to_drop,
        errors="ignore",
    )


import re

import pandas as pd


def normalize_text(value):
    """
    Normalize text for category matching.

    - Preserve missing values
    - Convert to lowercase
    - Remove leading/trailing whitespace
    - Collapse repeated whitespace
    """
    if pd.isna(value):
        return value

    value = str(value)
    value = re.sub(r"\s+", " ", value).strip().lower()

    return value


def clean_survey_categories(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Clean and combine survey categories.

    Processing
    ----------
    1. Combine specified responses and missing values into "Unknown".
    2. Fill missing checkbox/multi-select variables with 0.
    3. Group installation locations into Göteborg/Suburban/Rural.
    4. Keep the top 2 electricity suppliers and combine the rest
       into "Other".

    Parameters
    ----------
    df : pandas.DataFrame
        Input survey DataFrame.

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame.
    """

    cleaned_df = df.copy()

    # ========================================================
    # 1. Combine categories into Unknown
    # ========================================================

    unknown_mapping = {
        "Q2": [
            "vill inte svara",
            "osäker",
            "annat alternativ",
        ],
        "Q6": [
            "vill inte ange",
        ],
        "Q8": [
            "vill inte ange",
        ],
        "Q11": ["vet ej"],
        "Q13": ["vet ej"],
        "Q14": ["vet ej"],
        "Q17": ["vet ej"],
        "Q18": ["vet ej"],
        "Q19": ["vet ej"],
        "Q32": ["vet ej"],
        "Q35": ["vet ej"],
        "Q50": ["vet ej"],
        "Q59": ["vet ej"],
    }

    for column, categories in unknown_mapping.items():

        if column not in cleaned_df.columns:
            continue

        normalized = cleaned_df[column].map(
            normalize_text
        )

        normalized_categories = {
            normalize_text(category)
            for category in categories
        }

        mask = (
            normalized.isna()
            | normalized.isin(normalized_categories)
        )

        cleaned_df.loc[
            mask,
            column,
        ] = "Unknown"

    # ========================================================
    # 2. Checkbox / multi-select:
    #    Missing -> 0
    # ========================================================

    binary_columns = [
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

    for column in binary_columns:

        if column not in cleaned_df.columns:
            continue

        cleaned_df[column] = (
            cleaned_df[column]
            .fillna(0)
        )

    # ========================================================
    # 3. Installation location
    # ========================================================

    location_mapping = {
        "göteborg": "Göteborg",

        "angered": "Suburban",
        "västra frölunda": "Suburban",
        "torslanda": "Suburban",
        "hisings backa": "Suburban",
        "hisings kärra": "Suburban",
        "kungälv": "Suburban",
        "bohus": "Suburban",

        "säve": "Rural",
        "gunnilse": "Rural",
        "olofstorp": "Rural",
        "agnesberg": "Rural",
    }

    if "Anläggningort" in cleaned_df.columns:

        original_location = (
            cleaned_df["Anläggningort"].copy()
        )

        normalized_location = (
            original_location.map(normalize_text)
        )

        mapped_location = (
            normalized_location.map(
                location_mapping
            )
        )

        cleaned_df["Anläggningort"] = (
            mapped_location.where(
                mapped_location.notna(),
                original_location,
            )
        )

    # ========================================================
    # 4. Electricity supplier:
    #    keep top 2, rest -> Other
    # ========================================================

    if "Leverantör" in cleaned_df.columns:

        normalized_supplier = (
            cleaned_df["Leverantör"]
            .map(normalize_text)
        )

        top2_suppliers = (
            normalized_supplier
            .value_counts(dropna=True)
            .nlargest(2)
            .index
        )

        cleaned_df["Leverantör"] = (
            normalized_supplier.where(
                normalized_supplier.isin(
                    top2_suppliers
                ),
                "Other",
            )
        )

        # Preserve actual missing values
        cleaned_df.loc[
            normalized_supplier.isna(),
            "Leverantör",
        ] = pd.NA

    return cleaned_df



def standardize_survey_columns(
    df: pd.DataFrame,
    method: Literal["minmax", "zscore"] = "zscore",
    columns: Optional[Iterable[str]] = None,
    exclude_columns: Optional[Iterable[str]] = None,
    feature_range: tuple[float, float] = (0.0, 1.0),
    ddof: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """
    Apply Min-Max scaling or Z-score standardization to numeric columns.

    Parameters
    ----------
    df:
        The DataFrame to standardize.

    method:
        Scaling method:

        - "minmax": Min-Max scaling.
        - "zscore": Z-score standardization.

    columns:
        Columns to standardize.

        If None, all numeric columns are selected automatically.

    exclude_columns:
        Columns that should NOT be standardized.

        This is useful for numeric identifier columns such as ID.

    feature_range:
        Output range for Min-Max scaling.

        Default is (0, 1).

    ddof:
        Delta degrees of freedom used for Z-score standard deviation.

        Default is 0, consistent with sklearn's StandardScaler.

    Returns
    -------
    scaled_df:
        Copy of the input DataFrame with selected columns standardized.

    scaling_dict:
        Dictionary containing the scaling method, processed columns,
        excluded columns, and fitted parameters.
    """

    # --------------------------------------------------
    # 1. Normalize method
    # --------------------------------------------------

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

    # Work on a copy.
    scaled_df = df.copy()

    # --------------------------------------------------
    # 2. Determine columns to standardize
    # --------------------------------------------------

    if columns is None:
        # Automatically select all numeric columns.
        selected_columns = (
            scaled_df
            .select_dtypes(include=[np.number])
            .columns
            .tolist()
        )
    else:
        selected_columns = list(columns)

    # Remove duplicates while preserving order.
    selected_columns = list(dict.fromkeys(selected_columns))

    # --------------------------------------------------
    # 3. Remove excluded columns
    # --------------------------------------------------

    if exclude_columns is None:
        exclude_columns = []
    else:
        exclude_columns = list(exclude_columns)

    exclude_set = set(exclude_columns)

    selected_columns = [
        column
        for column in selected_columns
        if column not in exclude_set
    ]

    # --------------------------------------------------
    # 4. Validate columns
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
            "No numeric columns remain to be standardized."
        )

    non_numeric_columns = [
        column
        for column in selected_columns
        if not pd.api.types.is_numeric_dtype(scaled_df[column])
    ]

    if non_numeric_columns:
        raise TypeError(
            "The following columns are not numeric and cannot be scaled: "
            f"{non_numeric_columns}."
        )

    # --------------------------------------------------
    # 5. Store scaling information
    # --------------------------------------------------

    scaling_dict = {
        "method": method,
        "columns": selected_columns,
        "excluded_columns": exclude_columns,
        "parameters": {},
    }

    # --------------------------------------------------
    # 6. Min-Max scaling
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

                # Entire column is missing.
                scaled_df[column] = series
                is_constant = False

            elif data_range == 0:

                # Constant column.
                scaled_df[column] = series.where(
                    series.isna(),
                    lower,
                )

                is_constant = True

            else:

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
    # 7. Z-score standardization
    # --------------------------------------------------

    elif method == "zscore":

        scaling_dict["ddof"] = ddof

        for column in selected_columns:

            series = scaled_df[column].astype(float)

            mean = series.mean(skipna=True)
            std = series.std(skipna=True, ddof=ddof)

            if pd.isna(mean) or pd.isna(std):

                # Entire column is missing.
                scaled_df[column] = series
                is_constant = False

            elif std == 0:

                # Constant column.
                scaled_df[column] = series.where(
                    series.isna(),
                    0.0,
                )

                is_constant = True

            else:

                scaled_df[column] = (
                    series - mean
                ) / std

                is_constant = False

            scaling_dict["parameters"][column] = {
                "mean": mean,
                "std": std,
                "ddof": ddof,
                "constant": is_constant,
            }

    return scaled_df, scaling_dict
