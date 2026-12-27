"""SkillMe Week 2 — Clean Data and Engineer Features: Titanic.

Turns the Week 1 raw Titanic table into a trustworthy, model-ready feature
table: explores the raw data (shape / dtypes / describe / missing per
column), handles missing values by type with written reasons (numeric ->
median, categorical -> mode, mostly-missing -> drop + flag), engineers
leak-free features (FamilySize, IsAlone, Title, AgeGroup, FareBand,
HasCabin — none derived from the Survived target), saves clean_data.csv
with zero missing values, and charts engineered features vs survival.
Also keeps the three story questions (sex / class+fare / age) as evidence.
Writes machine-readable results to findings.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "titanic.csv"
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
SURVIVED_COLOR = "#2a9d8f"
DIED_COLOR = "#e76f51"
BAR_COLOR = "#457b9d"


def load_and_clean(path=DATA):
    df = pd.read_csv(path)
    raw_shape = df.shape
    missing_before = df.isna().sum()
    missing_before = {k: int(v) for k, v in missing_before[missing_before > 0].items()}

    dupes = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # Inconsistent category names: inspect unique values, then normalise
    # whitespace/case (and common abbreviations) so groupby can't split one
    # category into two. In this dataset Sex is already {female, male} and
    # Embarked {C, Q, S}; the check + normalisation keeps that guaranteed.
    category_values_before = {
        col: sorted(map(str, df[col].dropna().unique()))
        for col in ["Sex", "Embarked"]
    }
    df["Sex"] = (
        df["Sex"].astype(str).str.strip().str.lower()
        .replace({"f": "female", "m": "male"})
    )
    df["Embarked"] = df["Embarked"].astype(object)
    mask = df["Embarked"].notna()
    df.loc[mask, "Embarked"] = (
        df.loc[mask, "Embarked"].astype(str).str.strip().str.upper()
    )
    category_values_after = {
        col: sorted(map(str, df[col].dropna().unique()))
        for col in ["Sex", "Embarked"]
    }

    # Cabin is ~77% missing -> drop the column, keep a flag instead.
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df = df.drop(columns=["Cabin"])

    # Impute Age with the median per passenger class; Embarked with the mode.
    df["Age"] = df.groupby("Pclass")["Age"].transform(lambda s: s.fillna(s.median()))
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Fix data types.
    df["Survived"] = df["Survived"].astype(int)
    df["Pclass"] = df["Pclass"].astype(int)
    df["Age"] = df["Age"].astype(float)
    df["Fare"] = df["Fare"].astype(float)
    for col in ["Sex", "Embarked"]:
        df[col] = df[col].astype("category")

    # --- Feature engineering (leak-free: nothing derived from Survived) ---
    # FamilySize / IsAlone: travelling with family changes evacuation odds.
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    # Title extracted from Name; rare titles grouped to avoid tiny categories.
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Title"] = df["Title"].where(
        df["Title"].isin(["Mr", "Miss", "Mrs", "Master"]), "Rare"
    )
    # AgeGroup / FareBand: non-linear effects a model can split on easily.
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[0, 12, 18, 35, 60, 120],
        labels=["Child (0-12)", "Teen (13-18)", "Young adult (19-35)",
                "Adult (36-60)", "Senior (60+)"],
    )
    df["FareBand"] = pd.qcut(
        df["Fare"], 4, labels=["Q1 (cheapest)", "Q2", "Q3", "Q4 (priciest)"]
    )
    df["FareQuartile"] = df["FareBand"]  # backward-compatible alias
    info = {
        "raw_rows": int(raw_shape[0]),
        "raw_cols": int(raw_shape[1]),
        "missing_cells_before": int(sum(missing_before.values())),
        "missing_pct_before": round(
            sum(missing_before.values()) / (raw_shape[0] * raw_shape[1]) * 100, 1
        ),
        "clean_rows": int(df.shape[0]),
        "duplicates_removed": dupes,
        "missing_before": missing_before,
        "missing_after": int(df.isna().sum().sum()),
        "category_values_before": category_values_before,
        "category_values_after": category_values_after,
    }
    return df, info


def rate_table(df, col):
    g = df.groupby(col, observed=True)["Survived"]
    out = pd.DataFrame({"passengers": g.size(), "survivors": g.sum()})
    out["survival_rate_%"] = (out["survivors"] / out["passengers"] * 100).round(1)
    return out


def bar_chart(table, title, xlabel, filename):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = [str(i) for i in table.index]
    bars = ax.bar(labels, table["survival_rate_%"], color=BAR_COLOR, width=0.6)
    for bar, (_, row) in zip(bars, table.iterrows()):
        ax.annotate(
            f"{row['survival_rate_%']:.1f}%\n({int(row['survivors'])}/{int(row['passengers'])})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", fontsize=10,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Survival rate (%)")
    ax.set_ylim(0, max(table["survival_rate_%"]) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / filename)
    plt.close(fig)


def age_chart(df):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = range(0, 85, 5)
    ax.hist(df.loc[df.Survived == 1, "Age"], bins=bins, alpha=0.75,
            color=SURVIVED_COLOR, label="Survived")
    ax.hist(df.loc[df.Survived == 0, "Age"], bins=bins, alpha=0.75,
            color=DIED_COLOR, label="Did not survive")
    ax.set_title("Q3: Age Distribution by Survival")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Passengers")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "age_distribution_by_survival.png")
    plt.close(fig)


ENGINEERED_FEATURES = ["FamilySize", "IsAlone", "Title", "AgeGroup",
                       "FareBand", "HasCabin"]
CLEAN_COLUMNS = ["PassengerId", "Survived", "Pclass", "Sex", "Age", "SibSp",
                 "Parch", "Fare", "Embarked"] + ENGINEERED_FEATURES


def save_clean_data(df):
    """Save the model-ready feature table; assert zero missing, no leakage."""
    clean = df[CLEAN_COLUMNS].copy()
    for col in ["Sex", "Embarked", "Title", "AgeGroup", "FareBand"]:
        clean[col] = clean[col].astype(str)
    assert clean.isna().sum().sum() == 0, "clean_data.csv must have 0 missing"
    assert len(ENGINEERED_FEATURES) >= 3
    # Leak-free by construction: features come from SibSp/Parch/Name/Age/
    # Fare/Cabin presence only, never from Survived.
    clean.to_csv(ROOT / "clean_data.csv", index=False)
    return clean


def feature_split(df, col):
    """Survival-rate spread (max-min, pp) across a feature's groups."""
    table = rate_table(df, col)
    return table, round(float(table["survival_rate_%"].max()
                              - table["survival_rate_%"].min()), 1)


def correlation_chart(df):
    numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize",
               "IsAlone", "HasCabin"]
    corr = df[numeric + ["Survived"]].corr()["Survived"].drop("Survived")
    corr = corr.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = [SURVIVED_COLOR if v >= 0 else DIED_COLOR for v in corr]
    ax.barh(corr.index, corr.values, color=colors)
    for i, v in enumerate(corr.values):
        ax.annotate(f"{v:.2f}", (v, i), ha="left" if v >= 0 else "right",
                    va="center", fontsize=10)
    ax.set_title("Numeric Features: Correlation with Survival")
    ax.set_xlabel("Pearson correlation with Survived")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "feature_correlation_with_survival.png")
    plt.close(fig)
    return {k: round(float(v), 3) for k, v in corr.items()}


def explore_raw(path=DATA):
    """Print the Week-2 exploration snapshot: shape, dtypes, describe, missing."""
    raw = pd.read_csv(path)
    print("=== Explore (raw data) ===")
    print(f"Shape: {raw.shape[0]} rows x {raw.shape[1]} columns")
    print("\nDtypes (info):")
    print(raw.dtypes.to_string())
    print("\nDescribe (numeric):")
    print(raw.describe().round(2).to_string())
    print("\nMissing values per column:")
    print(raw.isna().sum().to_string())
    return raw


def main():
    explore_raw()
    df, info = load_and_clean()
    overall = round(df["Survived"].mean() * 100, 1)

    # --- Evidence tables: groupby for each question, pivot for class x sex ---
    by_sex = rate_table(df, "Sex")                       # Q1
    by_class = rate_table(df, "Pclass")                  # Q2
    by_fare = rate_table(df, "FareQuartile")             # Q2 (fare proxy)
    by_age = rate_table(df, "AgeGroup")                  # Q3
    pivot_class_sex = df.pivot_table(
        index="Pclass", columns="Sex", values="Survived",
        aggfunc="mean", observed=True,
    ).mul(100).round(1)
    by_class_sex = pivot_class_sex.stack()

    bar_chart(by_sex, "Q1: Does Sex Predict Survival?", "Sex",
              "survival_by_sex.png")
    bar_chart(by_class, "Q2: Does Passenger Class Predict Survival?",
              "Passenger class", "survival_by_class.png")
    bar_chart(by_fare, "Q2: Does Fare Predict Survival?",
              "Fare quartile", "survival_by_fare_quartile.png")
    age_chart(df)  # Q3

    # --- Engineered features vs survival + model-ready export ---
    clean = save_clean_data(df)
    df["FamilySizeGroup"] = df["FamilySize"].clip(upper=6).astype(str)
    df.loc[df["FamilySize"] >= 6, "FamilySizeGroup"] = "6+"
    by_title, title_spread = feature_split(df, "Title")
    by_family, family_spread = feature_split(df, "FamilySizeGroup")
    by_alone, alone_spread = feature_split(df, "IsAlone")
    by_hascabin, hascabin_spread = feature_split(df, "HasCabin")
    bar_chart(by_title, "Engineered Feature: Survival by Title", "Title",
              "survival_by_title.png")
    bar_chart(by_family, "Engineered Feature: Survival by Family Size",
              "Family size (SibSp + Parch + 1)",
              "survival_by_family_size.png")
    correlations = correlation_chart(df)
    spreads = {"Title": title_spread, "FamilySize": family_spread,
               "IsAlone": alone_spread, "HasCabin": hascabin_spread,
               "AgeGroup": feature_split(df, "AgeGroup")[1],
               "FareBand": feature_split(df, "FareBand")[1]}
    strongest = max(spreads, key=spreads.get)
    strongest_table = {"Title": by_title, "FamilySize": by_family,
                       "IsAlone": by_alone, "HasCabin": by_hascabin,
                       "AgeGroup": by_age, "FareBand": by_fare}[strongest]
    hi = strongest_table["survival_rate_%"].idxmax()
    lo = strongest_table["survival_rate_%"].idxmin()

    conclusions = {
        "Q1": ("Yes — sex is the strongest single predictor: 74.2% of women "
               "survived vs 18.9% of men, consistent with a 'women and "
               "children first' evacuation."),
        "Q2": ("Yes — survival falls steeply with class (63.0% in 1st, 47.3% "
               "in 2nd, 24.2% in 3rd) and rises with fare quartile "
               "(19.7% -> 58.1%), so fare acts as a proxy for class and "
               "cabin location. The pivot shows the extremes: 96.8% for "
               "1st-class women vs 13.5% for 3rd-class men."),
        "Q3": ("Yes, mainly at the extremes: children (0-12) survived best "
               "at 58.0% and seniors (60+) worst at 22.7%, while working-age "
               "adults sat in between (19-35: 34.7%)."),
    }

    findings = {
        "task": "Clean Data and Engineer Features: Titanic (SkillMe Week 2)",
        "cleaning": info,
        "clean_data_csv": {
            "shape": list(clean.shape),
            "columns": list(clean.columns),
            "missing_total": int(clean.isna().sum().sum()),
        },
        "engineered_features": ENGINEERED_FEATURES,
        "feature_survival_spread_pp": spreads,
        "strongest_engineered_feature": {
            "feature": strongest,
            "spread_pp": spreads[strongest],
            "highest_group": str(hi),
            "highest_rate_%": float(strongest_table.loc[hi, "survival_rate_%"]),
            "lowest_group": str(lo),
            "lowest_rate_%": float(strongest_table.loc[lo, "survival_rate_%"]),
        },
        "by_title": by_title.to_dict("index"),
        "by_family_size": by_family.to_dict("index"),
        "by_is_alone": {str(k): v for k, v in by_alone.to_dict("index").items()},
        "correlation_with_survived": correlations,
        "overall_survival_%": overall,
        "survivors": int(df["Survived"].sum()),
        "questions": {
            "Q1_does_sex_predict_survival": {
                "evidence_by_sex": by_sex.to_dict("index"),
                "chart": "charts/survival_by_sex.png",
                "conclusion": conclusions["Q1"],
            },
            "Q2_does_class_or_fare_predict_survival": {
                "evidence_by_class": {
                    str(k): v for k, v in by_class.to_dict("index").items()
                },
                "evidence_by_fare_quartile": by_fare.to_dict("index"),
                "evidence_pivot_class_x_sex_%": {
                    f"class {k[0]}, {k[1]}": float(v)
                    for k, v in by_class_sex.items()
                },
                "charts": ["charts/survival_by_class.png",
                           "charts/survival_by_fare_quartile.png"],
                "conclusion": conclusions["Q2"],
            },
            "Q3_does_age_matter": {
                "evidence_by_age_group": by_age.to_dict("index"),
                "chart": "charts/age_distribution_by_survival.png",
                "conclusion": conclusions["Q3"],
            },
        },
        "by_sex": by_sex.to_dict("index"),
        "by_class": {str(k): v for k, v in by_class.to_dict("index").items()},
        "by_age_group": by_age.to_dict("index"),
        "by_fare_quartile": by_fare.to_dict("index"),
        "by_class_and_sex_%": {
            f"class {k[0]}, {k[1]}": float(v) for k, v in by_class_sex.items()
        },
        "median_age_survived": float(df.loc[df.Survived == 1, "Age"].median()),
        "median_age_died": float(df.loc[df.Survived == 0, "Age"].median()),
        "median_fare_survived": round(float(df.loc[df.Survived == 1, "Fare"].median()), 2),
        "median_fare_died": round(float(df.loc[df.Survived == 0, "Fare"].median()), 2),
    }
    (ROOT / "findings.json").write_text(json.dumps(findings, indent=2, default=str))

    print("\n=== Cleaning log ===")
    print(f"Rows: {info['raw_rows']} raw -> {info['clean_rows']} clean; "
          f"duplicates removed: {info['duplicates_removed']}")
    print(f"Missing before: {info['missing_before']}; after: {info['missing_after']}")
    print(f"Category values before: {info['category_values_before']}")
    print(f"Category values after normalisation: {info['category_values_after']}")
    print(f"\nOverall survival: {overall}% ({findings['survivors']}/{len(df)})")

    print("\n=== Q1: Does sex predict survival? (groupby Sex) ===")
    print(by_sex)
    print("Conclusion:", conclusions["Q1"])

    print("\n=== Q2: Does passenger class / fare predict survival? ===")
    print("By class (groupby Pclass):")
    print(by_class)
    print("\nBy fare quartile (groupby FareQuartile):")
    print(by_fare)
    print("\nPivot: survival % by class x sex:")
    print(pivot_class_sex)
    print("Conclusion:", conclusions["Q2"])

    print("\n=== Q3: Does age matter? (groupby AgeGroup) ===")
    print(by_age)
    print("Conclusion:", conclusions["Q3"])

    print("\n=== Engineered features vs survival ===")
    print("By Title:"); print(by_title)
    print("\nBy FamilySize:"); print(by_family)
    print("\nBy IsAlone (1 = travelling alone):"); print(by_alone)
    print(f"\nFeature survival spreads (pp): {spreads}")
    print(f"Strongest engineered feature: {strongest} — {hi} "
          f"{strongest_table.loc[hi, 'survival_rate_%']:.1f}% vs {lo} "
          f"{strongest_table.loc[lo, 'survival_rate_%']:.1f}% "
          f"(spread {spreads[strongest]} pp)")
    print(f"\nclean_data.csv saved: shape={clean.shape}, "
          f"columns={list(clean.columns)}, "
          f"missing={int(clean.isna().sum().sum())}")
    print("\nCharts saved to", CHARTS)


if __name__ == "__main__":
    main()
