# Instacart Market Basket Analysis

Predicting the Top-K products a user is most likely to purchase in their next Instacart order, based on estimated purchase probabilities.

Given a user's historical order sequence, we frame this as a **per-user, per-product binary classification** problem: for every (user, product) candidate pair, estimate the probability that the product appears in the user's next order, then return the Top-K products by score.

---

## 📦 Data

> ### ⚠️ Dataset is NOT included in this repository
>
> This project uses the public **Instacart Online Grocery Basket Analysis Dataset**. You must download it yourself before running the notebook.
>
> **Download from Kaggle** → https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis
>
> After downloading, place **all** of the following CSV files in the project root:
>
> ```
> orders.csv
> order_products__prior.csv
> order_products__train.csv
> products.csv
> aisles.csv
> departments.csv
> ```

---

## Repository Contents

| File | Description |
|---|---|
| `instacart_analysis.ipynb` | Main notebook — full pipeline (EDA → features → modeling → case study) |
| `instacart_report.pdf` | Final written report |

---

## Pipeline

### Part 1 — Exploratory Data Analysis (full dataset)
1. Environment setup & data loading
2. User- & order-level analysis
3. Product- & order-level analysis
4. User × product matrix analysis
5. Dynamic purchasing behavior over time

### Part 2 — Feature Engineering & Modeling (5% user-level sample)
- **Feature engineering** across six levels:
  - Product, Aisle, Department
  - User
  - User × Aisle, User × Department
  - User × Product
  - Order-level features for the target order
- **Candidate generation**: all (user, product) pairs the user has previously purchased
- **Labeling**: join with `order_products__train` to mark reorders
- **Train/test split**: 80/20 at the **user level** (no leakage across users)
- **Models**:
  - Rule-based baseline (recent-purchase heuristic)
  - Logistic Regression
  - LightGBM
  - XGBoost
- **Round 2**: feature pruning + retraining on the reduced feature set
- **Evaluation**: F1 @ K, precision, recall, ROC-AUC, cross-validation
- **Case study**: detailed walkthrough for User 124 — purchase profile, predicted basket, error analysis

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/xcai2/Instacart-Market-Basket-Analysis.git
cd Instacart-Market-Basket-Analysis

# 2. Download the Instacart dataset from Kaggle (see Data section above)
#    and place the CSV files in the project root

# 3. Install dependencies
pip install numpy pandas scikit-learn lightgbm xgboost matplotlib seaborn jupyter

# 4. Launch the notebook
jupyter notebook instacart_analysis.ipynb
```

Run the notebook top-to-bottom. Part 1 uses the full dataset; Part 2 uses a 5% user-level sample for tractable training.

---

## Team

Jason Geng · Jianing Zhan · Xin Cai · Xinyi Liu · Yaqing He · Yi Zhang
