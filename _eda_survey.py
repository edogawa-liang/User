# 1. function, 每個問題(欄位)都要列出 Unique values, N unique, 或是可以指定欄位(list)
# 2. function 每個問題(欄位)都要有選項分布的數量和比例 類別型畫長條圖,連續型畫boxplot 一個欄位一張 , 或是可以指定欄位(list)

from typing import Optional, Sequence, Any

import pandas as pd
import matplotlib.pyplot as plt
import textwrap
from matplotlib.backends.backend_pdf import PdfPages


def wrap_title(
    column: str,
    english: str,
    width: int = 50,
) -> str:
    return textwrap.fill(
        f"{column}: {english}",
        width=width,
    )

def _select_columns(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> list[str]:
    """
    Validate and return columns to analyze.
    """
    if columns is None:
        return df.columns.tolist()

    selected_columns = list(columns)

    missing_columns = [
        column
        for column in selected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Columns not found in df: {missing_columns}"
        )

    return selected_columns


def _create_type_dict(
    survey_column_df: pd.DataFrame,
    question_column: str = "Question",
    type_column: str = "Type",
) -> dict:
    """
    Create a dictionary such as:
    {"Q1": "Cat.", "Q2": "Ord.", "Q3": "Cont."}
    """
    survey_column_df = survey_column_df.copy()

    # Remove BOM and whitespace from column headers
    survey_column_df.columns = (
        survey_column_df.columns
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    return (
        survey_column_df
        .set_index(question_column)[type_column]
        .to_dict()
    )


from typing import Optional, Sequence

import pandas as pd


DEFAULT_SURVEY_COLUMN_ORDER = [
    "Q1", "Q2", "Q3", "Q4",
    "Q5a", "Q5b", "Q5c", "Q5d", "Q5e", "Q5f",
    "Q6", "Q7", "Q8", "Q8a", "Q8b",
    "Q9a", "Q9b", "Q9c", "Q9d", "Q9e", "Q9f", "Q9g",
    "Q10a", "Q10b", "Q10c", "Q10d", "Q10e", "Q10f", "Q10g",
    "Q11", "Q12", "Q13", "Q14",
    "Q16_1", "Q16_2", "Q16_3", "Q16_4",
    "Q17", "Q18", "Q19",
    "Q30", "Q31", "Q32", "Q33", "Q34", "Q35",
    "Q36", "Q37", "Q38", "Q39",
    "Q40", "Q41", "Q42", "Q43", "Q44", "Q45", "Q46",
    "Q49", "Q50", "Q51", "Q52", "Q53",
    "Q55", "Q56", "Q57", "Q58", "Q59",
    "Q5_annan", "Q9_annan", "Q10_annan", "Q19_annan",
    "Respondent_name",
    "Answer_created",
    "Answer_complete",
    "ID",
    "Anläggningort",
    "Ålder",
    "Kön",
    "Leverantör",
    "Antalanl",
    "Normaltariff",
    "Tidsindelad14kW",
    "Tidsindelad43kW_Villa",
    "Tidsindelad6kW",
    "Max63A",
]


def summarize_columns(
    df: pd.DataFrame,
    survey_column_df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    question_column: str = "Question",
    type_column: str = "Type",
    english_column: str = "English",
    include_na: bool = True,
    column_order: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Summarize columns according to survey_column_df["Type"].

    Cat., Ord., Text:
        - Return all unique values

    Cont.:
        - Minimum
        - Maximum
        - Mean
        - Median
        - 75th percentile

    Date:
        - Minimum date
        - Maximum date
        - Unique months

    Columns not found in survey_column_df:
        - english = None
        - type = None
        - n_missing, n_unique, and unique_values are calculated
        - placed at the end of the summary

    Column order:
        - Uses DEFAULT_SURVEY_COLUMN_ORDER by default.
        - Columns not included in the order are placed at the end.
        - Columns listed in the order but absent from the DataFrame
          are silently ignored.
    """

    selected_columns = _select_columns(
        df=df,
        columns=columns,
    )

    type_dict = _create_type_dict(
        survey_column_df=survey_column_df,
        question_column=question_column,
        type_column=type_column,
    )

    english_dict = (
        survey_column_df
        .set_index(question_column)[english_column]
        .to_dict()
    )

    results = []

    for column in selected_columns:

        series = df[column]

        # ====================================================
        # Get metadata
        # ====================================================

        if column in type_dict:
            question_type = str(
                type_dict[column]
            ).strip()

            english = english_dict.get(
                column,
                None,
            )

        else:
            # New variable not defined in survey_column_df
            question_type = None
            english = None

        # ====================================================
        # Basic summary
        # ====================================================

        result = {
            "column": column,
            "english": english,
            "type": question_type,
            "n_missing": int(
                series.isna().sum()
            ),
            "n_unique": int(
                series.nunique(
                    dropna=not include_na
                )
            ),
            "unique_values": None,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "percentile_75": None,
        }

        # ====================================================
        # Continuous
        # ====================================================

        if question_type == "Cont.":

            numeric_series = pd.to_numeric(
                series,
                errors="coerce",
            ).dropna()

            if not numeric_series.empty:

                result["minimum"] = (
                    numeric_series.min()
                )

                result["maximum"] = (
                    numeric_series.max()
                )

                result["mean"] = (
                    numeric_series.mean()
                )

                result["median"] = (
                    numeric_series.median()
                )

                result["percentile_75"] = (
                    numeric_series.quantile(0.75)
                )

        # ====================================================
        # Date
        # ====================================================

        elif question_type == "Date":

            date_series = pd.to_datetime(
                series,
                errors="coerce",
            ).dropna()

            if not date_series.empty:

                result["minimum"] = (
                    date_series.min()
                )

                result["maximum"] = (
                    date_series.max()
                )

                result["unique_values"] = (
                    date_series
                    .dt.to_period("M")
                    .drop_duplicates()
                    .sort_values()
                    .astype(str)
                    .tolist()
                )

        # ====================================================
        # Cat., Ord., Text
        # ====================================================

        elif question_type in {
            "Cat.",
            "Ord.",
            "Text",
        }:

            if include_na:

                result["unique_values"] = (
                    series
                    .astype("object")
                    .where(
                        series.notna(),
                        "Missing",
                    )
                    .drop_duplicates()
                    .tolist()
                )

            else:

                result["unique_values"] = (
                    series
                    .dropna()
                    .drop_duplicates()
                    .tolist()
                )

        # ====================================================
        # New / unknown variables
        # ====================================================

        else:

            if include_na:

                result["unique_values"] = (
                    series
                    .astype("object")
                    .where(
                        series.notna(),
                        "Missing",
                    )
                    .drop_duplicates()
                    .tolist()
                )

            else:

                result["unique_values"] = (
                    series
                    .dropna()
                    .drop_duplicates()
                    .tolist()
                )

        results.append(result)

    # ========================================================
    # Create summary DataFrame
    # ========================================================

    summary_df = pd.DataFrame(results)

    if summary_df.empty:
        return summary_df

    # ========================================================
    # Sort columns
    # ========================================================

    if column_order is None:
        column_order = DEFAULT_SURVEY_COLUMN_ORDER

    existing_columns = (
        summary_df["column"]
        .tolist()
    )

    # Columns defined in the default/custom order
    ordered_columns = [
        column
        for column in column_order
        if column in existing_columns
    ]

    # New / unspecified columns -> end
    remaining_columns = [
        column
        for column in existing_columns
        if column not in column_order
    ]

    final_order = (
        ordered_columns
        + remaining_columns
    )

    order_mapping = {
        column: index
        for index, column in enumerate(final_order)
    }

    summary_df["_sort_order"] = (
        summary_df["column"]
        .map(order_mapping)
    )

    summary_df = (
        summary_df
        .sort_values("_sort_order")
        .drop(columns="_sort_order")
        .reset_index(drop=True)
    )

    return summary_df


def analyze_column_distributions(
    df: pd.DataFrame,
    survey_column_df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    skip_plot_columns: Optional[Sequence[str]] = None,
    question_column: str = "Question",
    type_column: str = "Type",
    include_na: bool = True,
    sort_categories: bool = True,
    figsize: tuple[float, float] = (9, 5),
    rotation: int = 45,
    show_percentage: bool = True,
    show_plots: bool = True,
    print_summary: bool = True,
    pdf_path: Optional[str] = None,
    tariff_column: Optional[str] = None,
    split_by_tariff: bool = False,
    xtick_rotation="auto",
    category_sort: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    """
    Analyze and plot columns according to survey_column_df["Type"].

    Cat., Ord., Text:
    - Count and percentage
    - Bar chart

    Cont.:
    - Descriptive statistics
    - Boxplot

    Date:
    - Count and percentage by month
    - Bar chart

    Parameters
    ----------
    skip_plot_columns : sequence of str, optional
        Columns to analyze but not plot.

    print_summary : bool, default True
        Whether to print the analysis results.
    """
    selected_columns = _select_columns(
        df=df,
        columns=columns,
    )

    if skip_plot_columns is None:
        skip_plot_columns = []

    skip_plot_columns = set(skip_plot_columns)

    type_dict = _create_type_dict(
        survey_column_df=survey_column_df,
        question_column=question_column,
        type_column=type_column,
    )

    english_dict = (
        survey_column_df
        .set_index(question_column)["English"]
        .to_dict()
    )
        # Value labels mapping
    if "Value Labels" in survey_column_df.columns:
        value_label_dict = (
            survey_column_df
            .set_index(question_column)["Value Labels"]
            .to_dict()
        )
    else:
        value_label_dict = {}

    pdf = PdfPages(pdf_path) if pdf_path else None
    results: dict[str, dict[str, Any]] = {}

    tariff_mask = None
    if split_by_tariff:
        if tariff_column is None:
            raise ValueError(
                "tariff_column must be provided when "
                "split_by_tariff=True."
            )

        if tariff_column not in df.columns:
            raise ValueError(
                f"Tariff column '{tariff_column}' is not found in df."
            )

        tariff_values = df[tariff_column]

        # Case 1: Boolean (True / False)
        if pd.api.types.is_bool_dtype(tariff_values):
            tariff_mask = tariff_values.fillna(False)

        # Case 2: Binary numeric (0 / 1)
        elif (
            pd.api.types.is_numeric_dtype(tariff_values)
            and tariff_values.dropna().isin([0, 1]).all()
            and tariff_values.notna().any()
        ):
            tariff_mask = tariff_values.eq(1)

        # Case 3: Original logic
        # Non-missing = Tariff, Missing = No tariff
        else:
            tariff_mask = tariff_values.notna()
    

    for column in selected_columns:
        if column not in type_dict:
            print(
                f"Warning: '{column}' is not found in "
                "survey_column_df. Skipped."
            )
            continue

        series = df[column]
        question_type = str(type_dict[column]).strip()
        english = english_dict[column]

        if print_summary:
            print("=" * 70)
            print(f"Column: {column}")
            print(f"Type: {question_type}")
            print(f"Dtype: {series.dtype}")

        # Continuous variables
        if question_type == "Cont.":
            numeric_series = pd.to_numeric(
                series,
                errors="coerce",
            ).dropna()

            statistics = pd.Series(
                {
                    "count": int(numeric_series.count()),
                    "missing": int(series.isna().sum()),
                    "n_unique": int(
                        numeric_series.nunique()
                    ),
                    "minimum": (
                        numeric_series.min()
                        if not numeric_series.empty
                        else None
                    ),
                    "maximum": (
                        numeric_series.max()
                        if not numeric_series.empty
                        else None
                    ),
                    "mean": (
                        numeric_series.mean()
                        if not numeric_series.empty
                        else None
                    ),
                    "median": (
                        numeric_series.median()
                        if not numeric_series.empty
                        else None
                    ),
                    "percentile_75": (
                        numeric_series.quantile(0.75)
                        if not numeric_series.empty
                        else None
                    ),
                }
            )

            results[column] = {
                "type": question_type,
                "dtype": str(series.dtype),
                "statistics": statistics,
            }

            if print_summary:
                print(statistics.to_string())

            if (
                show_plots
                and column not in skip_plot_columns
            ):
                if numeric_series.empty:
                    print(
                        f"No valid numeric values for '{column}'."
                    )
                    continue

                fig, ax = plt.subplots(
                    figsize=figsize
                )

                if split_by_tariff:
                    numeric_all = pd.to_numeric(
                        series,
                        errors="coerce",
                    )

                    tariff_numeric = numeric_all[
                        tariff_mask
                    ].dropna()

                    no_tariff_numeric = numeric_all[
                        ~tariff_mask
                    ].dropna()

                    ax.boxplot(
                        [
                            no_tariff_numeric,
                            tariff_numeric,
                        ],
                        vert=True,
                    )

                    ax.set_xticks([1, 2])
                    ax.set_xticklabels(["No tariff", "Tariff"])
         
                else:
                    ax.boxplot(
                        numeric_series,
                        vert=True,
                    )
                    ax.set_xticks([1])
                    ax.set_xticklabels([column])

                ax.set_title(
                    wrap_title(column, english)
                )

                ax.set_ylabel(column)

                fig.tight_layout()
                if pdf is not None:
                    pdf.savefig(fig)
                plt.show()

        # Date variables
        elif question_type == "Date":
            date_series = pd.to_datetime(
                series,
                errors="coerce",
            )

            month_series = (
                date_series
                .dt.to_period("M")
                .astype("object")
            )

            if include_na:
                month_series = month_series.where(
                    month_series.notna(),
                    "Missing",
                )
            else:
                month_series = month_series.dropna()

            counts = month_series.value_counts(
                dropna=False
            )

            normal_months = [
                value
                for value in counts.index
                if value != "Missing"
            ]

            normal_months = sorted(
                normal_months
            )

            ordered_values = normal_months

            if (
                include_na
                and "Missing" in counts.index
            ):
                ordered_values.append("Missing")

            counts = counts.reindex(
                ordered_values
            )

            total = counts.sum()

            if total == 0:
                percentages = counts.astype(float)
            else:
                percentages = counts / total * 100

            distribution = pd.DataFrame(
                {
                    "value": [
                        str(value)
                        for value in counts.index
                    ],
                    "count": counts.values,
                    "percentage": percentages.values,
                }
            )

            results[column] = {
                "type": question_type,
                "dtype": str(series.dtype),
                "n_rows": len(series),
                "n_valid": int(
                    date_series.notna().sum()
                ),
                "n_missing": int(
                    date_series.isna().sum()
                ),
                "distribution": distribution,
            }

            if print_summary:
                print(
                    distribution.to_string(
                        index=False
                    )
                )

            if (
                show_plots
                and column not in skip_plot_columns
            ):
                if distribution.empty:
                    print(
                        f"No valid dates for '{column}'."
                    )
                    continue

                fig, ax = plt.subplots(
                    figsize=figsize
                )

                bars = ax.bar(
                    distribution["value"],
                    distribution["count"],
                )

                ax.set_title(
                    wrap_title(column, english)
                )
                ax.set_xlabel("Month")
                ax.set_ylabel("Count")
                ax.tick_params(
                    axis="x",
                    rotation=rotation,
                )

                for bar, count, percentage in zip(
                    bars,
                    distribution["count"],
                    distribution["percentage"],
                ):
                    if show_percentage:
                        label = (
                            f"{count}\n"
                            f"({percentage:.1f}%)"
                        )
                    else:
                        label = str(count)

                    ax.text(
                        bar.get_x()
                        + bar.get_width() / 2,
                        bar.get_height(),
                        label,
                        ha="center",
                        va="bottom",
                    )

                ax.margins(y=0.2)

                fig.tight_layout()
                if pdf is not None:
                    pdf.savefig(fig)
                else:
                    plt.show()

        # Cat., Ord., Text
        else:
            if include_na:
                categorical_series = (
                    series
                    .astype("object")
                    .where(
                        series.notna(),
                        "Missing",
                    )
                )
            else:
                categorical_series = (
                    series.dropna()
                )

            # Count categories
            counts = categorical_series.value_counts(
                sort=sort_categories,
                dropna=False,
            )

            # Determine sorting mode
            if category_sort is None:
                # Keep original behavior
                pass

            else:
                mode = category_sort

                if mode == "auto":
                    mode = (
                        "value"
                        if question_type == "Ord."
                        else "frequency"
                    )

                if mode == "frequency":
                    counts = counts.sort_values(
                        ascending=False,
                        kind="stable"
                    )

                elif mode in ("value", "value_desc"):

                    # Numeric sorting: 1, 2, 3 ... 7
                    # Missing and non-numeric categories go last
                    categories = pd.DataFrame({
                        "category": counts.index.tolist(),
                        "count": counts.to_numpy()
                    })

                    categories["numeric"] = pd.to_numeric(
                        categories["category"],
                        errors="coerce"
                    )

                    categories = categories.sort_values(
                        by="numeric",
                        ascending=(mode == "value"),
                        na_position="last",
                        kind="stable"
                    )

                    counts = pd.Series(
                        categories["count"].to_numpy(),
                        index=pd.Index(categories["category"].tolist()),
                        name="count"
                    )

                else:
                    raise ValueError(
                        "category_sort must be None, 'auto', "
                        "'frequency', 'value', or 'value_desc'."
                    )

            total = counts.sum()

            if total == 0:
                percentages = counts.astype(float)
            else:
                percentages = counts / total * 100

            distribution = pd.DataFrame(
                {
                    "value": counts.index,
                    "count": counts.values,
                    "percentage": percentages.values,
                }
            )

            results[column] = {
                "type": question_type,
                "dtype": str(series.dtype),
                "n_rows": len(series),
                "n_valid": int(
                    series.notna().sum()
                ),
                "n_missing": int(
                    series.isna().sum()
                ),
                "n_unique": int(
                    series.nunique(
                        dropna=not include_na
                    )
                ),
                "distribution": distribution,
            }

            if print_summary:
                print(
                    distribution.to_string(
                        index=False
                    )
                )

            if (
                show_plots
                and column not in skip_plot_columns
            ):
                if distribution.empty:
                    print(
                        f"No values for '{column}'."
                    )
                    continue

                fig, ax = plt.subplots(
                    figsize=figsize
                )

                # Get value labels for current variable
                labels_map = value_label_dict.get(column, {})

                if not isinstance(labels_map, dict):
                    labels_map = {}

                wrapped_labels = [
                    textwrap.fill(
                        str(labels_map.get(value, value)),
                        width=25
                    )
                    for value in distribution["value"]
                ]

                if split_by_tariff:
                    categories = list(
                        distribution["value"]
                    )

                    tariff_counts = (
                        categorical_series[tariff_mask]
                        .value_counts(dropna=False)
                        .reindex(categories, fill_value=0)
                    )

                    no_tariff_counts = (
                        categorical_series[~tariff_mask]
                        .value_counts(dropna=False)
                        .reindex(categories, fill_value=0)
                    )

                    x = list(range(len(categories)))
                    width = 0.38

                    bars_tariff = ax.bar(
                        [i - width / 2 for i in x],
                        tariff_counts.values,
                        width,
                        label="Tariff",
                    )

                    bars_no_tariff = ax.bar(
                        [i + width / 2 for i in x],
                        no_tariff_counts.values,
                        width,
                        label="No tariff",
                    )

                    ax.set_xticks(x)
                    ax.set_xticklabels(wrapped_labels)

                    if xtick_rotation == "auto":
                        # Estimate whether labels are too long for available space
                        max_label_length = max(
                            (len(str(label).replace("\n", "")) for label in wrapped_labels),
                            default=0
                        )

                        n_categories = len(wrapped_labels)

                        if max_label_length <= 15 and n_categories <= 4:
                            rotation = 0
                        elif max_label_length <= 25 and n_categories <= 6:
                            rotation = 30
                        else:
                            rotation = 45

                    else:
                        rotation = xtick_rotation

                    plt.setp(
                        ax.get_xticklabels(),
                        rotation=rotation,
                        ha="center" if rotation == 0 else "right",
                        rotation_mode="anchor"
                    )
                    ax.legend(loc="best")

                    tariff_total = tariff_counts.sum()
                    no_tariff_total = no_tariff_counts.sum()

                    for bar, count in zip(
                        bars_tariff,
                        tariff_counts.values,
                    ):
                        if show_percentage and tariff_total > 0:
                            percentage = count / tariff_total * 100
                            label = (
                                f"{count}\n"
                                f"({percentage:.1f}%)"
                            )
                        else:
                            label = str(count)

                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height(),
                            label,
                            ha="center",
                            va="bottom",
                        )

                    for bar, count in zip(
                        bars_no_tariff,
                        no_tariff_counts.values,
                    ):
                        if show_percentage and no_tariff_total > 0:
                            percentage = count / no_tariff_total * 100
                            label = (
                                f"{count}\n"
                                f"({percentage:.1f}%)"
                            )
                        else:
                            label = str(count)

                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height(),
                            label,
                            ha="center",
                            va="bottom",
                        )

                else:
                    bars = ax.bar(
                        wrapped_labels,
                        distribution["count"],
                    )

                    ax.tick_params(
                        axis="x",
                        rotation=rotation,
                    )

                    for bar, count, percentage in zip(
                        bars,
                        distribution["count"],
                        distribution["percentage"],
                    ):
                        if show_percentage:
                            label = (
                                f"{count}\n"
                                f"({percentage:.1f}%)"
                            )
                        else:
                            label = str(count)

                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height(),
                            label,
                            ha="center",
                            va="bottom",
                        )

                ax.set_title(
                    wrap_title(column, english)
                )
                ax.set_xlabel(column)
                ax.set_ylabel("Count")

                ax.margins(y=0.2)

                fig.tight_layout()
                if pdf is not None:
                    pdf.savefig(fig)
                else:
                    plt.show()

    if pdf is not None:
        pdf.close()

    return results




def print_crosstabs(
    df: pd.DataFrame,
    columns: Sequence[str],
    treatment_col: str = "treatment",
    margins: bool = True,
) -> None:
    """
    Print crosstabs between selected columns and treatment.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    columns : sequence of str
        Columns to check.

    treatment_col : str, default "treatment"
        Treatment indicator column.

    margins : bool, default True
        Whether to include row/column totals.
    """

    for col in columns:

        if col not in df.columns:
            print(f"\n[Skipped] Column not found: {col}")
            continue

        print("\n" + "=" * 60)
        print(f"{col} × {treatment_col}")
        print("=" * 60)

        table = pd.crosstab(
            df[col],
            df[treatment_col],
            margins=margins,
        )

        print(table)






def plot_tariff_survey(
    tariff,
    survey,
    tariff_id,
    survey_id,
    date_col="Startdatum"
):
    tariff = tariff.copy()
    survey = survey.copy()

    # -------------------------
    # Clean IDs
    # -------------------------
    def clean_id(x):
        if pd.isna(x):
            return pd.NA

        x = str(x).strip()

        # Remove ".0" if ID was read as float
        if x.endswith(".0"):
            x = x[:-2]

        return x

    tariff[tariff_id] = tariff[tariff_id].apply(clean_id)
    survey[survey_id] = survey[survey_id].apply(clean_id)

    # -------------------------
    # Convert date
    # -------------------------
    tariff[date_col] = pd.to_datetime(
        tariff[date_col],
        errors="coerce"
    )

    tariff = tariff.dropna(
        subset=[date_col, tariff_id]
    )

    # -------------------------
    # Keep one observation per tariff adopter
    # Use earliest start date if duplicated
    # -------------------------
    tariff = (
        tariff
        .sort_values(date_col)
        .drop_duplicates(subset=tariff_id, keep="first")
    )

    # -------------------------
    # Match survey respondents
    # -------------------------
    survey_ids = set(
        survey[survey_id].dropna()
    )

    tariff["Survey"] = tariff[tariff_id].isin(survey_ids)

    # -------------------------
    # Create month
    # -------------------------
    tariff["Month"] = tariff[date_col].dt.to_period("M")

    # -------------------------
    # Aggregate by month
    # -------------------------
    monthly = (
        tariff.groupby("Month", observed=True)
        .agg(
            Tariff_adopters=(tariff_id, "nunique"),
            Survey_respondents=("Survey", "sum")
        )
        .reset_index()
    )

    # Survey participation rate
    monthly["Survey_rate"] = (
        monthly["Survey_respondents"]
        / monthly["Tariff_adopters"]
        * 100
    )

    monthly["Month_date"] = (
        monthly["Month"].dt.to_timestamp()
    )

    # -------------------------
    # Plot
    # -------------------------
    fig, ax = plt.subplots(figsize=(9, 5))

    bar_width = 20

    # All tariff adopters
    ax.bar(
        monthly["Month_date"],
        monthly["Tariff_adopters"],
        width=bar_width,
        color="#A9C6DF",
        label="Tariff adopters"
    )

    # Survey respondents
    ax.bar(
        monthly["Month_date"],
        monthly["Survey_respondents"],
        width=bar_width,
        color="#3F6F9F",
        label="Survey respondents"
    )

    # -------------------------
    # Add participation rate
    # -------------------------
    for x, n, rate in zip(
        monthly["Month_date"],
        monthly["Survey_respondents"],
        monthly["Survey_rate"]
    ):
        ax.annotate(
            f"{rate:.1f}%",
            xy=(x, n),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    # -------------------------
    # Labels
    # -------------------------
    ax.set_xlabel("Month of tariff adoption")
    ax.set_ylabel("Number of households")

    ax.set_xticks(monthly["Month_date"])
    ax.set_xticklabels(
        monthly["Month_date"].dt.strftime("%b %Y"),
        rotation=45,
        ha="right"
    )

    ax.legend()
    plt.tight_layout()
    fig.savefig("eda/tariff_survey_plot.png", dpi=300, bbox_inches="tight")
    plt.show()
    


import matplotlib.pyplot as plt

def plot_onehot_counts(df, columns, labels=None, title="Heating System Distribution"):
    data = df[columns]

    # Count each option
    counts = data.eq(1).sum()

    if labels is not None:
        counts.index = labels

    # Missing = households that selected none of the options
    missing = data.eq(0).all(axis=1).sum()

    counts.loc["Missing"] = missing

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(counts.index, counts.values)

    ax.set_title(title)
    ax.set_ylabel("Number of households")
    ax.tick_params(axis="x", rotation=30)

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.show()

    return counts