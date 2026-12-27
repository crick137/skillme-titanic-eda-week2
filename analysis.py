"""SkillMe Week 2 — Exploratory Data Analysis on the Titanic Dataset.

Cleans the data, analyses survival by sex / class / age / fare,
saves 4 labelled charts to charts/, and prints the key numbers
(also written to findings.json for the README / notebook).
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

    # Derived groups for analysis.
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[0, 12, 18, 35, 60, 120],
        labels=["Child (0-12)", "Teen (13-18)", "Young adult (19-35)",
                "Adult (36-60)", "Senior (60+)"],
    )
    df["FareQuartile"] = pd.qcut(
        df["Fare"], 4, labels=["Q1 (cheapest)", "Q2", "Q3", "Q4 (priciest)"]
    )
    info = {
        "raw_rows": int(raw_shape[0]),
        "raw_cols": int(raw_shape[1]),
        "clean_rows": int(df.shape[0]),
        "duplicates_removed": dupes,
        "missing_before": missing_before,
        "missing_after": int(df.isna().sum().sum()),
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
    ax.set_title("Age Distribution by Survival")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Passengers")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "age_distribution_by_survival.png")
    plt.close(fig)


def main():
    df, info = load_and_clean()
    overall = round(df["Survived"].mean() * 100, 1)

    by_sex = rate_table(df, "Sex")
    by_class = rate_table(df, "Pclass")
    by_age = rate_table(df, "AgeGroup")
    by_fare = rate_table(df, "FareQuartile")
    by_class_sex = (
        df.groupby(["Pclass", "Sex"], observed=True)["Survived"].mean().mul(100).round(1)
    )

    bar_chart(by_class, "Survival Rate by Passenger Class", "Passenger class",
              "survival_by_class.png")
    bar_chart(by_sex, "Survival Rate by Sex", "Sex", "survival_by_sex.png")
    age_chart(df)
    bar_chart(by_fare, "Survival Rate by Fare Quartile", "Fare quartile",
              "survival_by_fare_quartile.png")

    findings = {
        "cleaning": info,
        "overall_survival_%": overall,
        "survivors": int(df["Survived"].sum()),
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

    print(f"Rows: {info['raw_rows']} raw -> {info['clean_rows']} clean; "
          f"duplicates removed: {info['duplicates_removed']}")
    print(f"Missing before: {info['missing_before']}; after: {info['missing_after']}")
    print(f"Overall survival: {overall}% ({findings['survivors']}/{len(df)})")
    for name, table in [("By sex", by_sex), ("By class", by_class),
                        ("By age group", by_age), ("By fare quartile", by_fare)]:
        print(f"\n{name}:\n{table}")
    print("\nBy class and sex (%):")
    print(by_class_sex)
    print("\nCharts saved to", CHARTS)


if __name__ == "__main__":
    main()
