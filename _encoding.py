# encoding.py

import pandas as pd
from typing import Optional, Any, Sequence, Iterable, Literal



from _encoding_config import (
    ORDINAL_MAPPINGS,
    SCALE_1_7_COLUMNS,
    YES_NO_COLUMNS,
    YES_NO_MAPPING,
    CURRENT_OWNERSHIP_COLUMNS,
    SPECIAL_BINARY_MAPPINGS,
    CHECKBOX_COLUMNS,
    binary_mappings,
    CONTINUOUS_VALUE_MAPPINGS
)


def normalize_text(series: pd.Series) -> pd.Series:
    """
    Normalize categorical text before encoding.
    """
    return (
        series
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def encode_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode ordinal, binary, Likert-scale,
    ownership, checkbox, and configured binary variables.

    Nominal variables are intentionally left unchanged.
    """

    df = df.copy()

    # ========================================================
    # 1. Ordinal variables
    # ========================================================

    for column, mapping in ORDINAL_MAPPINGS.items():

        if column not in df.columns:
            continue

        s = normalize_text(df[column])

        df[column] = (
            s.map(mapping)
            .astype("Int64")
        )

    # ========================================================
    # 2. 1-7 Likert scale
    # ========================================================

    for column in SCALE_1_7_COLUMNS:

        if column not in df.columns:
            continue

        s = normalize_text(df[column])

        df[column] = (
            s
            .str.extract(r"^([1-7])", expand=False)
            .astype("Int64")
        )

    # ========================================================
    # 3. Standard Yes / No
    # ========================================================

    yes_no_mapping_lower = {
        str(k).lower(): v
        for k, v in YES_NO_MAPPING.items()
    }

    for column in YES_NO_COLUMNS:

        if column not in df.columns:
            continue

        s = (
            normalize_text(df[column])
            .str.lower()
        )

        df[column] = (
            s.map(yes_no_mapping_lower)
            .astype("Int64")
        )

    # ========================================================
    # 4. Current ownership
    #
    # ja -> 1
    # nej -> 0
    # nej, men planerar... -> 0
    # Unknown -> NA
    # ========================================================


    for column in CURRENT_OWNERSHIP_COLUMNS:

        if column not in df.columns:
            continue

        s = (
            normalize_text(df[column])
            .str.lower()
        )

        encoded = pd.Series(
            pd.NA,
            index=df.index,
            dtype="Float64",
        )

        # Currently owns
        encoded.loc[s == "ja"] = 1.0

        # Explicit no
        encoded.loc[s == "nej"] = 0.0

        # Does not currently own, but plans within two years
        encoded.loc[
            s.str.startswith("nej, men", na=False)
        ] = 0.5

        df[column] = encoded

    # ========================================================
    # 5. Special binary mappings
    # ========================================================

    for column, mapping in SPECIAL_BINARY_MAPPINGS.items():

        if column not in df.columns:
            continue

        s = normalize_text(df[column])

        df[column] = (
            s.map(mapping)
            .astype("Int64")
        )

    # ========================================================
    # 6. Configured binary mappings
    #
    # e.g.
    # Kön:
    #     Man -> 0
    #     Kvinna -> 1
    #
    # Tariff:
    #     Finns ej -> 0
    #     Has tariff -> 1
    # ========================================================

    for column, mapping in binary_mappings.items():

        if column not in df.columns:
            continue

        s = (
            df[column]
            .astype("string")
            .str.strip()
            .str.replace(
                r"\s+",
                " ",
                regex=True,
            )
        )

        df[column] = (
            s.map(mapping)
            .astype("Int64")
        )

    # ========================================================
    # 7. Checkbox / multi-select
    #
    # Existing 0 -> 0
    # Any selected category -> 1
    # ========================================================

    for column in CHECKBOX_COLUMNS:

        if column not in df.columns:
            continue

        s = df[column]

        df[column] = (
            s.ne(0)
            & s.notna()
        ).astype("Int64")



    # ========================================================
    # 8. Continuous variables with special text values
    # ========================================================

    for column, mapping in CONTINUOUS_VALUE_MAPPINGS.items():

        if column not in df.columns:
            continue

        s = normalize_text(df[column])

        df[column] = pd.to_numeric(
            s.replace({k: str(v) for k, v in mapping.items()}),
            errors="coerce"
        ).astype("Int64")



    return df



def one_hot_encode_columns(
    df: pd.DataFrame,
    columns: list[str],
    drop_original: bool = True,
    drop_first: bool = False,
) -> pd.DataFrame:
    """
    One-hot encode selected categorical columns.

    New column names follow:
        original_column_category

    Example
    -------
    Q2 = ["man", "kvinna", "Unknown"]

    becomes:

        Q2_man
        Q2_kvinna
        Q2_Unknown

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : list[str]
        Columns to one-hot encode.

    drop_original : bool, default True
        Whether to remove the original categorical columns.

    drop_first : bool, default False
        Whether to drop the first dummy category.
        Useful for regression to avoid perfect multicollinearity.

    Returns
    -------
    pandas.DataFrame
        DataFrame with selected columns one-hot encoded.
    """

    encoded_df = df.copy()

    one_hot_dataframes = []
    columns_to_remove = []

    for column in columns:

        if column not in encoded_df.columns:
            print(f"Warning: {column} not found in DataFrame.")
            continue

        # Normalize text
        series = (
            encoded_df[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        # One-hot encoding
        one_hot_df = pd.get_dummies(
            series,
            prefix=column,
            prefix_sep="_",
            dummy_na=False,
            drop_first=drop_first,
            dtype=int,
        )

        one_hot_dataframes.append(one_hot_df)

        if drop_original:
            columns_to_remove.append(column)

    # Remove original columns
    if columns_to_remove:
        encoded_df = encoded_df.drop(
            columns=columns_to_remove
        )

    # Add one-hot columns
    if one_hot_dataframes:
        encoded_df = pd.concat(
            [
                encoded_df,
                *one_hot_dataframes,
            ],
            axis=1,
        )

    return encoded_df




def impute_missing_values(
    df: pd.DataFrame,
    survey_column_df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    question_column: str = "Question",
    type_column: str = "Type",
) -> pd.DataFrame:
    """
    Impute missing values according to survey_column_df["Type"].

    Rules
    -----
    Cat.:
        - Missing values are filled with 0.
        - Create <column>_unknown only if missing exists.

    Ord.:
        - Missing values are filled with the column median.
        - Create <column>_unknown only if missing exists.

    Cont.:
        - Missing values are filled with the column median.
        - No missing indicator is created.

    Other:
        - No changes.

    Notes
    -----
    Newly created <column>_unknown columns are appended
    to the end of the DataFrame.
    """

    imputed_df = df.copy()

    # ========================================================
    # Select columns
    # ========================================================

    if columns is None:
        selected_columns = imputed_df.columns.tolist()
    else:
        selected_columns = [
            column
            for column in columns
            if column in imputed_df.columns
        ]

    # ========================================================
    # Create {Question: Type} dictionary
    # ========================================================

    type_dict = (
        survey_column_df
        .set_index(question_column)[type_column]
        .to_dict()
    )

    # ========================================================
    # Process each column
    # ========================================================

    for column in selected_columns:

        if column not in type_dict:
            continue

        question_type = str(
            type_dict[column]
        ).strip()

        missing_mask = imputed_df[column].isna()

        # ====================================================
        # Cat.
        # ====================================================

        if question_type == "Cat.":

            if missing_mask.any():
                unknown_column = f"{column}_unknown"

                imputed_df[unknown_column] = (
                    missing_mask.astype("Int64")
                )

            imputed_df[column] = (
                imputed_df[column]
                .fillna(0)
            )

        # ====================================================
        # Ord.
        # ====================================================

        elif question_type == "Ord.":

            if missing_mask.any():
                unknown_column = f"{column}_unknown"

                imputed_df[unknown_column] = (
                    missing_mask.astype("Int64")
                )

            numeric_series = pd.to_numeric(
                imputed_df[column],
                errors="coerce",
            )

            median_value = numeric_series.median()

            if pd.isna(median_value):
                print(
                    f"Warning: '{column}' has no valid "
                    "numeric values. Median imputation skipped."
                )
                continue

            imputed_df[column] = (
                numeric_series
                .fillna(median_value)
            )

        # ====================================================
        # Cont.
        # ====================================================

        elif question_type == "Cont.":

            numeric_series = pd.to_numeric(
                imputed_df[column],
                errors="coerce",
            )

            median_value = numeric_series.median()

            if pd.isna(median_value):
                print(
                    f"Warning: '{column}' has no valid "
                    "numeric values. Median imputation skipped."
                )
                continue

            imputed_df[column] = (
                numeric_series
                .fillna(median_value)
            )

    return imputed_df