# Exploratory Data Analysis on the Titanic Dataset

**SkillMe Data Science Internship — Week 2**

An end-to-end EDA of the Titanic passenger dataset with Python, Pandas and
Matplotlib: data cleaning, survival analysis by sex / passenger class / age /
fare, and four labelled charts.

## Dataset

- **Source:** [Data Science Dojo Titanic dataset](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)
  (the classic Kaggle Titanic training set), saved as [`data/titanic.csv`](data/titanic.csv)
- **Size:** 891 passengers × 12 columns

## Data cleaning

| Issue | Found | Fix |
|---|---|---|
| Duplicate rows | 0 | Checked with `duplicated()`, dropped if any |
| `Cabin` missing | 687 / 891 (~77%) | Column dropped, replaced by a `HasCabin` flag |
| `Age` missing | 177 | Imputed with the median age of the passenger's class |
| `Embarked` missing | 2 | Filled with the mode (`S`) |
| Data types | mixed | `Survived`/`Pclass` → int, `Age`/`Fare` → float, `Sex`/`Embarked` → category |

After cleaning: 891 rows, 0 missing values. Derived columns `AgeGroup` and
`FareQuartile` were added for grouped analysis.

## Key findings

1. **Overall, 38.4% of passengers survived** (342 of 891).
2. **Sex was the strongest single factor:** 74.2% of women survived vs only
   18.9% of men — the "women and children first" policy is clearly visible.
3. **Class mattered a lot:** 63.0% of 1st-class passengers survived, vs 47.3%
   in 2nd and just 24.2% in 3rd. Combined with sex, 1st-class women survived
   at 96.8% while 3rd-class men survived at only 13.5%.
4. **Children were protected:** ages 0–12 survived at 58.0%, the highest of
   any age group; seniors (60+) were lowest at 22.7%. Young adults (19–35)
   survived at 34.7%.
5. **Fare tracks survival almost linearly:** the cheapest fare quartile
   survived at 19.7%, rising through 30.4% and 45.5% to 58.1% in the
   priciest quartile. Median fare was £26.00 for survivors vs £10.50 for
   those who did not survive — fare is a proxy for class and cabin location.

## Charts

### Survival by passenger class
![Survival rate by passenger class](charts/survival_by_class.png)

### Survival by sex
![Survival rate by sex](charts/survival_by_sex.png)

### Age distribution by survival
![Age distribution by survival](charts/age_distribution_by_survival.png)

### Survival by fare quartile
![Survival rate by fare quartile](charts/survival_by_fare_quartile.png)

## How to run

```bash
pip install -r requirements.txt
python analysis.py        # cleans data, prints findings, regenerates charts/
```

Or open [`titanic_eda.ipynb`](titanic_eda.ipynb) in Jupyter for the narrated
walkthrough. Machine-readable results are in `findings.json`.

## Project structure

```
├── analysis.py          # cleaning + analysis + chart generation
├── titanic_eda.ipynb    # narrated notebook (executed, outputs embedded)
├── findings.json        # computed numbers
├── data/titanic.csv     # dataset
└── charts/              # 4 PNG charts
```
