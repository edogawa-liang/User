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

from _other_config import OTHER_MAPPINGS


def normalize_text(series: pd.Series) -> pd.Series:
    """
    Normalize categorical text before encoding.

    - Remove leading and trailing whitespace.
    - Remove all internal whitespace.
    - Convert text to lowercase.
    """

    return (
        series
        .astype("string")
        .str.lower()
        .str.replace(r"\s+", "", regex=True)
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

        normalized_mapping = {
            normalize_text(pd.Series([k])).iloc[0]: v
            for k, v in mapping.items()
        }

        df[column] = (
            s.map(normalized_mapping)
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
    # 4. Current ownership (Dummy variables)
    #
    # _Owned: 1 = currently owns, 0 = otherwise
    # _Plan:  1 = plans within two years, 0 = otherwise
    # Reference group: Does not own
    # ========================================================

    for column in CURRENT_OWNERSHIP_COLUMNS:

        if column not in df.columns:
            continue

        s = normalize_text(df[column])

        owned = pd.Series(pd.NA, index=df.index, dtype="Int64")
        plan = pd.Series(pd.NA, index=df.index, dtype="Int64")

        is_yes = s.eq("ja").fillna(False)
        is_no = s.eq("nej").fillna(False)
        is_plan = s.str.startswith("nej,men", na=False)

        valid = is_yes | is_no | is_plan

        owned.loc[valid] = is_yes.loc[valid].astype(int)
        plan.loc[valid] = is_plan.loc[valid].astype(int)

        df[f"{column}_Owned"] = owned
        df[f"{column}_Plan"] = plan

        df = df.drop(columns=[column])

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




from _other_config import OTHER_MAPPINGS

def merge_other_responses(
    df: pd.DataFrame,
    other_col: str,
    check_columns: Sequence[str],
    other_binary_col: str,
    drop_other_text: bool = False,
    show_merge_summary: bool = True,
) -> pd.DataFrame:
    """
    Merge one free-text Other column directly into existing binary columns.

    Rules
    -----
    1. Update each target using OR (any) logic:
       original == 1 OR Other text maps to the target.
    2. Set the Other binary column to 0 if any specified
       check column or mapped target equals 1.
    3. Optionally remove the original Other text column.

    No additional binary or merge indicator columns are created.
    """

    merged_df = df.copy()

    if other_col not in OTHER_MAPPINGS:
        raise ValueError(f"No mapping configured for '{other_col}'.")

    config = OTHER_MAPPINGS[other_col]
    target_columns = config["target_columns"]

    required_columns = list(dict.fromkeys(
        [other_col, other_binary_col]
        + list(check_columns)
        + list(target_columns)
    ))

    missing_columns = [
        col for col in required_columns
        if col not in merged_df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Normalize mapping keys and survey responses consistently
    mapping = {
        normalize_text(pd.Series([key])).str.casefold().iloc[0]: target
        for key, target in config["mapping"].items()
    }

    other_text = (
        normalize_text(merged_df[other_col])
        .str.casefold()
    )

    mapped_targets = other_text.map(mapping)

    # Update original target columns directly
    for target_col in target_columns:

        original_values = pd.to_numeric(
            merged_df[target_col],
            errors="coerce"
        ).astype("Int64")

        match_mask = (
            mapped_targets.eq(target_col)
            .fillna(False)
        )

        # OR logic: original selection OR mapped Other response
        merged_df[target_col] = (
            original_values.eq(1).fillna(False)
            | match_mask
        ).astype("Int64")

        if show_merge_summary:
            before_count = int(original_values.eq(1).sum())
            after_count = int(merged_df[target_col].eq(1).sum())

            print(
                f"{target_col}: "
                f"Before = {before_count}, "
                f"After = {after_count}, "
                f"Added = {after_count - before_count}"
            )

    # Set Other to 0 when any specified category is selected
    columns_to_check = list(dict.fromkeys(
        list(check_columns) + list(target_columns)
    ))

    has_classified_option = (
        merged_df[columns_to_check]
        .apply(pd.to_numeric, errors="coerce")
        .eq(1)
        .any(axis=1)
    )

    original_other = pd.to_numeric(
        merged_df[other_binary_col],
        errors="coerce"
    ).astype("Int64")

    merged_df[other_binary_col] = original_other.mask(
        has_classified_option, 0
    )

    if show_merge_summary:
        print(
            f"{other_binary_col}: "
            f"Before = {int(original_other.eq(1).sum())}, "
            f"After = {int(merged_df[other_binary_col].eq(1).sum())}"
        )

    if drop_other_text:
        merged_df = merged_df.drop(columns=[other_col])

    return merged_df


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def knn_impute_categorical(
    df,
    exclude_columns=None,
    predictor_columns=None,
    n_neighbors=5
):
    """
    KNN majority-vote imputation for binary and ordinal variables.

    - Automatically finds columns with missing values.
    - Predicts existing categories (0/1, 1-5, 1-7, etc.).
    - Only fills missing values.
    - Preserves observed values.
    - Excludes specified columns.
    """

    result = df.copy()

    exclude_columns = exclude_columns or []

    # Find columns with missing values
    missing_columns = [
        col for col in result.columns
        if result[col].isna().any()
        and col not in exclude_columns
    ]

    # Select predictor columns
    if predictor_columns is None:
        predictor_columns = [
            col for col in result.select_dtypes(
                include="number"
            ).columns
            if col not in exclude_columns
            and col not in missing_columns
        ]

    if not predictor_columns:
        raise ValueError("No predictor columns available.")

    # Prepare predictors
    X = result[predictor_columns].astype(float)

    # Fill missing predictors with median
    imputer = SimpleImputer(strategy="median")
    X_filled = imputer.fit_transform(X)

    # Standardize predictors
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_filled)

    # Impute each column
    for col in missing_columns:

        known = result[col].notna()
        missing = result[col].isna()

        if known.sum() == 0:
            print(f"{col}: skipped (all values missing)")
            continue

        y = result.loc[known, col]

        knn = KNeighborsClassifier(
            n_neighbors=min(n_neighbors, known.sum()),
            weights="uniform"
        )

        knn.fit(X_scaled[known], y.astype(str))

        predicted = knn.predict(X_scaled[missing])

        # Restore numeric values
        result.loc[missing, col] = pd.to_numeric(predicted)

        print(f"{col}: filled {missing.sum()} missing values")

    return result