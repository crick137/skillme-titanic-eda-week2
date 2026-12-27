# Clean Data & Find the Story: Titanic EDA

**SkillMe Data Science Internship — Week 2**

Same Titanic dataset as Week 1, taken further: explore the raw data, clean it
with documented decisions, then pose **three explicit questions** and answer
each one with `groupby` / `pivot_table` evidence, a titled chart, and a
1–2 sentence conclusion.

**The three questions**

1. **Q1 — Does sex predict survival?**
2. **Q2 — Does passenger class (and fare) predict survival?**
3. **Q3 — Does age matter?**

Overall, **38.4% of passengers survived** (342 of 891).

## Dataset

- **Source:** [Data Science Dojo Titanic dataset](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)
  (the classic Kaggle Titanic training set), saved as [`data/titanic.csv`](data/titanic.csv)
- **Size:** 891 passengers × 12 columns

## Explore (raw data)

- `shape` → 891 rows × 12 columns
- `dtypes` / `info` → numeric `PassengerId, Survived, Pclass, Age, SibSp,
  Parch, Fare`; text `Name, Sex, Ticket, Cabin, Embarked`
- `describe()` → mean age 29.7 (median 28), median fare £14.45 (max £512.33),
  mean survival 0.38
- Missing per column → `Cabin` 687, `Age` 177, `Embarked` 2, all others 0

## Cleaning decisions

| Issue | Found | Decision & reason |
|---|---|---|
| Duplicate rows | 0 | Checked with `duplicated()`, dropped if any — none found, so all 891 rows kept |
| `Cabin` missing | 687 / 891 (~77%) | Too sparse to impute honestly → column dropped, replaced by a `HasCabin` flag so "cabin recorded" is still analysable |
| `Age` missing | 177 | Imputed with the **median age of the passenger's class** — age distribution differs by class, and the median resists outliers better than the mean |
| `Embarked` missing | 2 | Filled with the mode (`S`) — only 2 rows, mode is the least-assumption fill |
| Inconsistent category names | `Sex` ∈ {female, male}, `Embarked` ∈ {C, Q, S} | Unique values inspected, then normalised (strip whitespace, `Sex` lower-case + f/m → female/male, `Embarked` upper-case) so `groupby` can never split one category into two; values were already consistent, and the check is logged in `findings.json` |
| Data types | mixed | `Survived`/`Pclass` → int, `Age`/`Fare` → float, `Sex`/`Embarked` → category |

After cleaning: 891 rows, 0 missing values. Derived columns `AgeGroup` and
`FareQuartile` were added for grouped analysis.

## Q1 — Does sex predict survival?

Evidence (`groupby("Sex")`):

| Sex | Passengers | Survivors | Survival rate |
|---|---|---|---|
| female | 314 | 233 | **74.2%** |
| male | 577 | 109 | **18.9%** |

![Q1: Does Sex Predict Survival?](charts/survival_by_sex.png)

**Conclusion:** Yes — sex is the strongest single predictor: 74.2% of women
survived vs 18.9% of men, consistent with a "women and children first"
evacuation.

## Q2 — Does passenger class (and fare) predict survival?

Evidence (`groupby("Pclass")` and `groupby("FareQuartile")`):

| Class | Passengers | Survivors | Survival rate |
|---|---|---|---|
| 1st | 216 | 136 | **63.0%** |
| 2nd | 184 | 87 | **47.3%** |
| 3rd | 491 | 119 | **24.2%** |

| Fare quartile | Passengers | Survivors | Survival rate |
|---|---|---|---|
| Q1 (cheapest) | 223 | 44 | **19.7%** |
| Q2 | 224 | 68 | **30.4%** |
| Q3 | 222 | 101 | **45.5%** |
| Q4 (priciest) | 222 | 129 | **58.1%** |

Pivot — survival % by class × sex (`pivot_table`):

| Class | Female | Male |
|---|---|---|
| 1st | **96.8%** | 36.9% |
| 2nd | 92.1% | 15.7% |
| 3rd | 50.0% | **13.5%** |

![Q2: Does Passenger Class Predict Survival?](charts/survival_by_class.png)

![Q2: Does Fare Predict Survival?](charts/survival_by_fare_quartile.png)

**Conclusion:** Yes — survival falls steeply with class (63.0% → 47.3% →
24.2%) and rises with fare quartile (19.7% → 58.1%), so fare acts as a proxy
for class and cabin location (median fare £26.00 for survivors vs £10.50 for
those who did not survive). The pivot shows the extremes: 96.8% for
1st-class women vs 13.5% for 3rd-class men.

## Q3 — Does age matter?

Evidence (`groupby("AgeGroup")`):

| Age group | Passengers | Survivors | Survival rate |
|---|---|---|---|
| Child (0–12) | 69 | 40 | **58.0%** |
| Teen (13–18) | 70 | 30 | **42.9%** |
| Young adult (19–35) | 505 | 175 | **34.7%** |
| Adult (36–60) | 225 | 92 | **40.9%** |
| Senior (60+) | 22 | 5 | **22.7%** |

![Q3: Age Distribution by Survival](charts/age_distribution_by_survival.png)

**Conclusion:** Yes, mainly at the extremes: children (0–12) survived best at
58.0% and seniors (60+) worst at 22.7%, while working-age adults sat in
between (19–35: 34.7%).

## How to run

```bash
pip install -r requirements.txt
python analysis.py        # explore -> clean -> Q1/Q2/Q3 evidence, conclusions, charts/
```

Or open [`titanic_eda.ipynb`](titanic_eda.ipynb) in Jupyter for the narrated
walkthrough (executed, outputs embedded). Machine-readable results, including
the cleaning log and per-question evidence, are in `findings.json`.

## Project structure

```
├── analysis.py          # explore + cleaning + Q1/Q2/Q3 analysis + chart generation
├── titanic_eda.ipynb    # narrated notebook (executed, outputs embedded)
├── findings.json        # cleaning log + per-question evidence & conclusions
├── data/titanic.csv     # dataset
└── charts/              # 4 PNG charts (Q1 sex, Q2 class, Q2 fare, Q3 age)
```
