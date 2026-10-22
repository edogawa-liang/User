import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. Logistic Regression
# ============================================================

def logistic_importance(
    df,
    target="treatment",
    features=None,
    top_n=20
):
    """
    Logistic regression with:
    - Odds Ratio
    - 95% Confidence Interval
    - p-value
    - Standardized coefficients for comparison

    Returns:
        model, results_df
    """

    data = df.copy()

    if features is None:
        features = data.select_dtypes(
            include="number"
        ).columns.drop(
            [target, "GS1-nummer/anläggningsnummer"],
            errors="ignore"
        ).tolist()

    # Remove missing observations
    data = data[[target] + features].dropna()

    X = data[features].astype(float)
    y = data[target].astype(int)

    # Remove constant columns
    X = X.loc[:, X.nunique() > 1]

    # Standardize predictors for comparable coefficients
    # means = X.mean()
    # stds = X.std(ddof=0)

    # X_scaled = (X - means) / stds
    # X_scaled = sm.add_constant(X_scaled)

    # model = sm.Logit(y, X_scaled).fit(
    #     maxiter=1000,
    #     disp=False
    # )
    
    # No standardization
    X = sm.add_constant(X)

    model = sm.Logit(y, X).fit(maxiter=1000, disp=False)

    ci = model.conf_int()

    results_df = pd.DataFrame({
        "Variable": model.params.index,
        "Coefficient": model.params.values,
        "Odds Ratio": np.exp(model.params.values),
        "CI Lower": np.exp(ci.iloc[:, 0].values),
        "CI Upper": np.exp(ci.iloc[:, 1].values),
        "p-value": model.pvalues.values
    })

    results_df = results_df[
        results_df["Variable"] != "const"
    ].copy()

    # Sort by p-value
    results_df = results_df.sort_values(
        "p-value",
        ascending=True
    ).reset_index(drop=True)

    print("\n===== Logistic Regression =====")
    print(f"Sample size: {len(data)}")

    display(
        results_df[
            [
                "Variable",
                "Coefficient",
                "Odds Ratio",
                "CI Lower",
                "CI Upper",
                "p-value"
            ]
        ].style.format({
            "Coefficient": "{:.4f}",
            "Odds Ratio": "{:.3f}",
            "CI Lower": "{:.3f}",
            "CI Upper": "{:.3f}",
            "p-value": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
        })
    )

    return model, results_df


from scipy.stats import chi2

def compare_logit_models(full_model, reduced_model):
    lr_stat = 2 * (full_model.llf - reduced_model.llf)

    df_diff = (
        full_model.df_model - reduced_model.df_model
    )

    p_value = chi2.sf(lr_stat, df_diff)

    return {
        "AIC": reduced_model.aic,
        "BIC": reduced_model.bic,
        "LRT Statistic": lr_stat,
        "LRT p-value": p_value
    }


# ============================================================
# 2. Random Forest Feature Importance
# ============================================================

def random_forest_importance(
    df,
    target="treatment",
    features=None,
    top_n=20,
    n_estimators=500,
    test_size=0.25,
    random_state=42
):
    """
    Random Forest classification with:
    - Test ROC-AUC
    - Permutation Feature Importance

    Returns:
        model, importance_df
    """

    data = df.copy()

    if features is None:
        features = data.select_dtypes(
            include="number"
        ).columns.drop(
            [target, "GS1-nummer/anläggningsnummer"],
            errors="ignore"
        ).tolist()

    data = data[[target] + features].dropna()

    X = data[features].astype(float)
    y = data[target].astype(int)

    # Remove constant columns
    X = X.loc[:, X.nunique() > 1]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Test performance
    probabilities = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probabilities)

    print("\n===== Random Forest =====")
    print(f"Training sample: {len(X_train)}")
    print(f"Testing sample: {len(X_test)}")
    print(f"Test ROC-AUC: {auc:.3f}")

    # Permutation importance on test data
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=random_state,
        scoring="roc_auc",
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Variable": X.columns,
        "Importance": perm.importances_mean,
        "Std": perm.importances_std
    }).sort_values(
        "Importance",
        ascending=False
    )

    display(importance_df.round(4))

    # Plot
    plot_df = importance_df.head(top_n)

    plt.figure(figsize=(9, 7))

    sns.barplot(
        data=plot_df,
        x="Importance",
        y="Variable",
        color="steelblue"
    )

    plt.title("Random Forest: Permutation Feature Importance")
    plt.xlabel("Decrease in ROC-AUC when variable is shuffled")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()

    return model, importance_df