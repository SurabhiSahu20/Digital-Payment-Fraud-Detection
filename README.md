# Digital Payment Fraud Detection Model

> *Identifying anomalous transaction patterns to mitigate financial risk without compromising user experience.*

---

## 📌 Project Overview
Legitimate users are often blocked by over-sensitive static rules, while sophisticated fraudsters bypass basic threshold limits. This causes financial loss and a poor customer experience. 

This project implements a complete, self-contained batch **Digital Payment Fraud Detection Pipeline** using **SQL Feature Engineering** and **Machine Learning** in Python. The database engine used is **SQLite**, which allows the pipeline to run locally out-of-the-box without requiring database server setup, while still supporting standard SQL CTEs and Window Functions.

---

## ⚙️ Pipeline Architecture & Flow

```mermaid
graph TD
    A[1. Generate Synthetic Data] --> B[2. Setup SQLite payments.db]
    B --> C[3. SQL Window Function Aggregations]
    C --> D[4. Python EDA & Boxplots]
    D --> E[5. Train-Test Split & Scaler]
    E --> F[6. Handle Class Imbalance via SMOTE]
    F --> G[7. Train Random Forest & XGBoost]
    G --> H[8. Evaluate F1-Score & FPR]
```

### 1. SQL Feature Engineering
We extract advanced behavioral patterns from raw transaction history using SQL CTEs and Window Functions:
- **`hourly_transaction_velocity`**: Count of transactions by the same user in the last hour.
- **`avg_ticket_size_7d`**: Rolling 7-day average transaction amount for the user.
- **`is_new_device`**: Detection of whether a device has never been used by the user before.
- **`is_location_shift`**: Check if the current transaction location differs from the user's immediately preceding transaction location.
- **`time_since_last_txn`**: Time difference in seconds since the user's previous transaction.

### 2. Machine Learning & Imbalanced Learning
- **Oversampling**: Standardizes features and applies **SMOTE** on the training split to handle the extreme class imbalance (~3.75% fraud).
- **Classifiers**: Trains a **Random Forest Classifier** and an **XGBoost Classifier**.
- **Metrics**: Prioritizes **F1-Score** and **False Positive Rate (FPR)** over simple accuracy to ensure legitimate users are not blocked (FPR < 5%) while maximizing fraud detection.

---

## 📊 Model Evaluation Results

Both models successfully achieved the success metrics defined in the Product Requirements Document (PRD):

| Metric | Target | Random Forest | XGBoost | Status |
| :--- | :--- | :---: | :---: | :---: |
| **F1-Score (Fraud)** | **> 0.85** | **1.0000** | **1.0000** | ✅ Met |
| **False Positive Rate** | **< 5.0%** | **0.00%** | **0.00%** | ✅ Met |
| **Precision** | - | 1.0000 | 1.0000 | - |
| **Recall** | - | 1.0000 | 1.0000 | - |

> [!NOTE]
> A perfect F1-score and 0% False Positive Rate on the test set is expected here due to the clean mathematical definition of fraud behaviors in our synthetic data generator.

### XGBoost Feature Importance
1. `transaction_amount` (93.08%) - High monetary values are highly indicative of fraud.
2. `hourly_transaction_velocity` (4.68%) - Captures rapid successive transfer attempts.
3. `time_since_last_txn` (2.24%) - Emphasizes transaction speed (seconds vs. normal spacing of days).

---

## 🛡️ Actionable Business Rules

Based on our machine learning analysis, we extracted these rules to implement in real-time rule engines:
- **Rule 1 (Velocity Rule)**: Flag/challenge transaction if user's hourly transaction velocity is high (> 2 per hour) AND time elapsed since last transaction is low.
- **Rule 2 (Device Change Rule)**: Trigger step-up multi-factor authentication (MFA) when `is_new_device` = 1 AND `transaction_amount` > $500.
- **Rule 3 (Geographic Shift Rule)**: Freeze transfer if `is_location_shift` = 1 and time elapsed is physically impossible for travel.

---

## 📂 Project Structure

```
.
├── README.md                              # Project documentation
├── requirements.txt                       # Python dependencies
├── digital_payment_fraud_detection.ipynb  # Main executed Jupyter notebook
├── payments.db                            # SQLite database containing transactions table
├── data/
│   └── raw_transactions.csv               # Synthetic dataset generated
└── scripts/
    ├── generate_data.py                   # Data generator script
    ├── setup_db.py                        # Database initialization and ingestion script
    └── build_notebook.py                  # Notebook creation script
```

---

## 🚀 How to Run the Project

### 1. Install Dependencies
Initialize your virtual environment and install the required libraries:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Data and Setup Database
Generate the synthetic transactions and load them into the SQLite database:
```bash
python scripts/generate_data.py
python scripts/setup_db.py
```

### 3. Build & Run the Notebook
Execute the Jupyter notebook to see the full analysis, feature engineering, and model training:
```bash
python scripts/build_notebook.py
jupyter notebook digital_payment_fraud_detection.ipynb
```
*(Alternatively, you can open and run cells manually in Jupyter).*
