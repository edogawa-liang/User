# cronbach_alpha_check
# factor analysis

# pip install factor-analyzer

from typing import Any, Optional, Sequence

import matplotlib.pyplot as plt
import pandas as pd

from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import (
    calculate_bartlett_sphericity,
    calculate_kmo,
)


def run_efa(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    exclude_columns: Optional[Sequence[str]] = None,
    n_factors: Optional[int] = None,
    rotation: Optional[str] = "varimax",
    method: str = "minres",
    missing: str = "drop",
    plot_scree: bool = True,
    print_summary: bool = True,
) -> dict[str, Any]:
    """
    Perform exploratory factor analysis.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : sequence of str, optional
        Columns to include. If None, all columns are used.

    exclude_columns : sequence of str, optional
        Columns to exclude from the analysis.

    n_factors : int, optional
        Number of factors. If None, the number of eigenvalues
        greater than 1 is used.

    rotation : str or None, default "varimax"
        Factor rotation method, such as:
        - "varimax"
        - "promax"
        - "oblimin"
        - None

    method : str, default "minres"
        Factor extraction method, such as:
        - "minres"
        - "ml"
        - "principal"

    missing : str, default "drop"
        Method for handling missing values:
        - "drop": remove rows containing missing values
        - "mean": replace missing values with column means

    plot_scree : bool, default True
        Whether to display a scree plot.

    print_summary : bool, default True
        Whether to print the EFA summary.

    Returns
    -------
    dict
        Dictionary containing:
        - selected_columns
        - data
        - n_factors
        - model
        - loadings
        - communalities
        - uniquenesses
        - factor_variance
        - eigenvalues
        - factor_scores
        - kmo
        - bartlett
    """
    if columns is None:
        selected_columns = df.columns.tolist()
    else:
        selected_columns = list(columns)

    if exclude_columns is not None:
        selected_columns = [
            column
            for column in selected_columns
            if column not in exclude_columns
        ]

    if len(selected_columns) < 2:
        raise ValueError(
            "EFA requires at least two selected columns."
        )

    missing_columns = [
        column
        for column in selected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Columns not found in df: {missing_columns}"
        )

    efa_data = pd.DataFrame(
        index=df.index
    )

    for column in selected_columns:
        series = df[column]

        # First try converting the entire value to numeric
        numeric_series = pd.to_numeric(
            series,
            errors="coerce",
        )

        # For ordinal values such as "1 Strongly disagree",
        # extract the number at the beginning
        extracted_series = pd.to_numeric(
            series
            .astype("string")
            .str.extract(
                r"^\s*(-?\d+(?:\.\d+)?)",
                expand=False,
            ),
            errors="coerce",
        )

        efa_data[column] = numeric_series.fillna(
            extracted_series
        )

    all_missing_columns = efa_data.columns[
        efa_data.isna().all()
    ].tolist()

    if all_missing_columns:
        raise ValueError(
            "The following columns could not be converted "
            f"to numeric values: {all_missing_columns}"
        )

    constant_columns = [
        column
        for column in efa_data.columns
        if efa_data[column].nunique(dropna=True) <= 1
    ]

    if constant_columns:
        raise ValueError(
            "EFA cannot use columns with no variation: "
            f"{constant_columns}"
        )

    if missing == "drop":
        efa_data = efa_data.dropna()

    elif missing == "mean":
        efa_data = efa_data.fillna(
            efa_data.mean()
        )

    else:
        raise ValueError(
            "missing must be either 'drop' or 'mean'."
        )

    if efa_data.empty:
        raise ValueError(
            "No rows remain after handling missing values."
        )

    if len(efa_data) < 2:
        raise ValueError(
            "EFA requires at least two complete rows."
        )

    # Fit an unrotated model first to obtain eigenvalues
    eigenvalue_model = FactorAnalyzer(
        n_factors=len(selected_columns),
        rotation=None,
        method=method,
    )

    eigenvalue_model.fit(efa_data)

    eigenvalues, common_eigenvalues = (
        eigenvalue_model.get_eigenvalues()
    )

    eigenvalues_df = pd.DataFrame(
        {
            "factor": range(
                1,
                len(eigenvalues) + 1,
            ),
            "eigenvalue": eigenvalues,
            "common_factor_eigenvalue": (
                common_eigenvalues
            ),
        }
    )

    if n_factors is None:
        n_factors = int(
            (eigenvalues > 1).sum()
        )

        # Ensure that at least one factor is selected
        n_factors = max(
            n_factors,
            1,
        )

    if n_factors > len(selected_columns):
        raise ValueError(
            "n_factors cannot be greater than the "
            "number of selected columns."
        )

    if n_factors < 1:
        raise ValueError(
            "n_factors must be at least 1."
        )

    factor_model = FactorAnalyzer(
        n_factors=n_factors,
        rotation=rotation,
        method=method,
    )

    factor_model.fit(efa_data)

    factor_names = [
        f"Factor_{factor_number}"
        for factor_number in range(
            1,
            n_factors + 1,
        )
    ]

    loadings = pd.DataFrame(
        factor_model.loadings_,
        index=selected_columns,
        columns=factor_names,
    )

    communalities = pd.DataFrame(
        {
            "communality": (
                factor_model.get_communalities()
            )
        },
        index=selected_columns,
    )

    uniquenesses = pd.DataFrame(
        {
            "uniqueness": (
                factor_model.get_uniquenesses()
            )
        },
        index=selected_columns,
    )

    variance, proportional_variance, cumulative_variance = (
        factor_model.get_factor_variance()
    )

    factor_variance = pd.DataFrame(
        {
            "factor": factor_names,
            "variance": variance,
            "proportional_variance": (
                proportional_variance
            ),
            "cumulative_variance": (
                cumulative_variance
            ),
        }
    )

    factor_scores = pd.DataFrame(
        factor_model.transform(efa_data),
        index=efa_data.index,
        columns=factor_names,
    )

    kmo_per_variable, kmo_total = calculate_kmo(
        efa_data
    )

    kmo = pd.DataFrame(
        {
            "variable": selected_columns,
            "kmo": kmo_per_variable,
        }
    )

    bartlett_chi_square, bartlett_p_value = (
        calculate_bartlett_sphericity(
            efa_data
        )
    )

    bartlett = pd.Series(
        {
            "chi_square": bartlett_chi_square,
            "p_value": bartlett_p_value,
        }
    )

    if print_summary:
        print("=" * 70)
        print("Exploratory Factor Analysis")
        print("=" * 70)
        print(f"Rows used: {len(efa_data)}")
        print(
            f"Variables used: {len(selected_columns)}"
        )
        print(f"Number of factors: {n_factors}")
        print(f"Rotation: {rotation}")
        print(f"Extraction method: {method}")

        print("\nSelected columns:")
        print(selected_columns)

        print("\nKMO:")
        print(f"Overall KMO = {kmo_total:.4f}")

        print("\nBartlett's test:")
        print(bartlett.to_string())

        print("\nFactor loadings:")
        print(
            loadings
            .round(3)
            .to_string()
        )

        print("\nCommunalities:")
        print(
            communalities
            .round(3)
            .to_string()
        )

        print("\nFactor variance:")
        print(
            factor_variance
            .round(3)
            .to_string(index=False)
        )

    if plot_scree:
        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            eigenvalues_df["factor"],
            eigenvalues_df["eigenvalue"],
            marker="o",
        )

        ax.axhline(
            y=1,
            linestyle="--",
        )

        ax.set_title("Scree Plot")
        ax.set_xlabel("Factor")
        ax.set_ylabel("Eigenvalue")
        ax.set_xticks(
            eigenvalues_df["factor"]
        )

        fig.tight_layout()
        plt.show()

    return {
        "selected_columns": selected_columns,
        "data": efa_data,
        "n_factors": n_factors,
        "model": factor_model,
        "loadings": loadings,
        "communalities": communalities,
        "uniquenesses": uniquenesses,
        "factor_variance": factor_variance,
        "eigenvalues": eigenvalues_df,
        "factor_scores": factor_scores,
        "kmo": kmo,
        "kmo_total": kmo_total,
        "bartlett": bartlett,
    }


from typing import Any, Sequence

import numpy as np
import pandas as pd


def cronbach_alpha_check(
    df: pd.DataFrame,
    columns: Sequence[str],
    missing: str = "drop",
    print_summary: bool = True,
) -> dict[str, Any]:
    """
    Calculate Cronbach's alpha for a group of items.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame. All selected columns must be numeric.

    columns : sequence of str
        Columns to include.

    missing : str, default "drop"
        Missing value handling.
        - "drop"
        - "mean"

    print_summary : bool, default True
        Whether to print the results.

    Returns
    -------
    dict
        Dictionary containing:
        - alpha
        - item_statistics
        - n_rows
    """
    data = df[list(columns)].copy()

    if missing == "drop":
        data = data.dropna()

    elif missing == "mean":
        data = data.fillna(data.mean())

    else:
        raise ValueError(
            "missing must be either 'drop' or 'mean'."
        )

    if data.shape[1] < 2:
        raise ValueError(
            "At least two columns are required."
        )

    if data.empty:
        raise ValueError(
            "No rows remain after handling missing values."
        )

    constant_columns = [
        column
        for column in data.columns
        if data[column].nunique(dropna=True) <= 1
    ]

    if constant_columns:
        raise ValueError(
            f"Columns have no variation: {constant_columns}"
        )

    def calculate_alpha(
        x: pd.DataFrame,
    ) -> float:
        n_items = x.shape[1]

        item_variance = (
            x.var(ddof=1)
            .sum()
        )

        total_variance = (
            x.sum(axis=1)
            .var(ddof=1)
        )

        return (
            n_items
            / (n_items - 1)
            * (
                1
                - item_variance
                / total_variance
            )
        )

    alpha = calculate_alpha(data)

    item_results = []

    for column in data.columns:
        remaining = data.drop(
            columns=column
        )

        corrected_item_total = data[
            column
        ].corr(
            remaining.sum(axis=1)
        )

        alpha_if_deleted = (
            calculate_alpha(
                remaining
            )
            if remaining.shape[1] >= 2
            else np.nan
        )

        item_results.append(
            {
                "column": column,
                "item_total_correlation": (
                    corrected_item_total
                ),
                "alpha_if_deleted": (
                    alpha_if_deleted
                ),
            }
        )

    item_statistics = (
        pd.DataFrame(item_results)
        .set_index("column")
    )

    if print_summary:
        print("=" * 60)
        print("Cronbach's Alpha")
        print("=" * 60)
        print(f"Items: {len(columns)}")
        print(f"Rows: {len(data)}")
        print(f"Alpha: {alpha:.4f}")

        print("\nItem Statistics")
        print(
            item_statistics
            .round(4)
            .to_string()
        )

    return {
        "alpha": alpha,
        "item_statistics": item_statistics,
        "n_rows": len(data),
    }