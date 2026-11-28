# Cost-Sensitive Fraud Detection Agent

An intelligent agent that looks at a card transaction, estimates the probability that it is fraud, and chooses the **cheapest action** (approve, review or block) using **Bayesian decision theory**. Every decision comes with a plain-language explanation.

Course project for **Introduction to AI**, MSc in Data and Business Analytics, Jaypee Institute of Information Technology (JIIT), Noida.

## Why this project

Most fraud projects only classify a transaction as fraud or genuine. But a missed fraud and a wrongly blocked customer have very different costs. This agent combines several AI techniques into one fraud probability and then picks the action with the lowest **expected cost**, so the decision threshold is not a fixed 0.5. It moves with the transaction amount and the cost assumptions.

## How it works

| Module | Idea | 
|---|---|---|
| Rule-based reasoning | 7 IF-THEN rules with forward chaining | 
| Naive Bayes | Bayes' theorem gives P(fraud given the transaction) | 
| Machine learning | Logistic Regression, Decision Tree, Random Forest (100 trees) | 
| Anomaly detection | Isolation Forest (200 trees) | 
| Artificial Immune System | Negative selection with 200,000 candidate detectors | 
| Combiner | Logistic Regression merges the 7 outputs into one calibrated probability | 
| Decision layer | Picks the action with the lowest expected risk | 

**Decision rule** for a transaction with fraud probability `p` and amount `A`:

```
Risk(approve) = p x A
Risk(review)  = 10
Risk(block)   = (1 - p) x 50
```

The agent chooses the smallest. The costs (review = 10, wrongly blocking a customer = 50) are assumptions and can be changed in the app.

## Results (test set: 56,962 transactions, 99 frauds)

| Strategy | Total cost | Frauds missed | False blocks | Reviews |
|---|---|---|---|---|
| Approve everything | 9,874.4 | 99 | 0 | 0 |
| Random Forest at 0.5 threshold | 4,996.4 | 14 | 46 | 0 |
| Combined model at 0.5 threshold | 4,312.8 | 21 | 7 | 0 |
| **Combined + cost-optimal (this project)** | **2,967.6** | 42 | 2 | 29 |

- The cost-optimal agent is **31.2% cheaper** than the combined model at 0.5, 40.6% cheaper than Random Forest at 0.5, and 70.0% cheaper than approving everything.
- It stops 57 of 99 frauds (45 blocked, 12 sent to review) and disturbs only 19 of 56,863 genuine customers (0.03%).
- Its recall (0.576) is lower than the combined model's (0.788) on purpose: it lets small-amount suspicious payments through when that is cheaper than reviewing them.
- Best single model: Random Forest (F1 0.739, ROC-AUC 0.984). Best combined model: F1 0.848.

See the `figures/` folder for the charts (total cost, sensitivity to the cost assumptions, calibration, and the agent's actions vs reality).

## Dataset

[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group): 284,807 transactions, 492 frauds (0.173%), with Time, Amount and 28 anonymised features (V1 to V28).

The file is about 150 MB, which is over GitHub's 100 MB limit, so **it is not included in this repository**. Download `creditcard.csv` from Kaggle and place it in the project folder.

## Project structure

```
.
├── ai_project.ipynb              # full workflow: data prep, rules, Naive Bayes, ML models, anomaly detection, decision layer, figures
├── fraud_agent.py                # builds the agent and makes explainable decisions
├── app.py                        # Streamlit demo app
├── agent_bundle.joblib           # trained agent (loaded by app.py)
├── sample_transactions.csv       # 10 demo transactions for the app
├── Fraud_Detection_Report.pdf    # project report
├── requirements.txt
├── .gitignore
├── README.md
└── figures/
    ├── fig_total_cost.png
    ├── fig_sensitivity.png
    ├── fig_calibration.png
    └── fig_confusion.png
```

## How to run

1. **Install the libraries**
   ```bash
   pip install -r requirements.txt
   ```
2. **Add the data:** download `creditcard.csv` from Kaggle into the project folder.
3. **Run the notebook** `ai_project.ipynb` from top to bottom. It splits the data (60% train, 20% validation, 20% test), applies SMOTE to the training set only, and saves the intermediate CSV files.
4. **Build the agent**
   ```bash
   python fraud_agent.py
   ```
   This takes a few minutes and creates `agent_bundle.joblib` and `sample_transactions.csv`.
5. **Start the app**
   ```bash
   python -m streamlit run app.py
   ```
   Then open http://localhost:8501.

## Using the app

- **Try a sample:** pick one of 10 sample transactions and see the probability, decision and explanation.
- **Upload a CSV:** upload transactions in the `creditcard.csv` format and download the decisions.
- **Manual entry:** type in an amount and key features to test your own case.
- **Sidebar sliders:** change the cost of a false block and of a review, and watch the decisions change.

## Method notes

- The data is split **before** any balancing, and SMOTE is applied to the training set only, so validation and test keep the real 0.17% fraud rate.
- Models trained on balanced data overestimate fraud. The combiner is trained on the validation set (real fraud rate), which calibrates the final probability.
- Metrics used: precision, recall, F1, ROC-AUC, and total expected cost (accuracy is not meaningful here).

## Limitations

- The costs are assumptions, and different costs give different decisions and savings.
- The test set has only 99 frauds and one split was used, so a few transactions can move the metrics. The combiner was trained on 98 frauds.
- Features V1 to V28 are anonymised, so the rules have no business meaning, and information such as location or merchant is not available.
- The immune system is a simplified version using 6 features, and manual review is assumed to be always correct.
- The system works offline on a public dataset, not on live payments.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, SciPy, Matplotlib, Streamlit, Jupyter.

## Authors

- Rahul Bisht (992509260002)


Guide: Mrs. Arti Ranjan, Jaypee Institute of Information Technology, Noida.

## References

1. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, Pearson.
2. R. Duda, P. Hart and D. Stork, *Pattern Classification*, Wiley.
3. N. Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique", JAIR, 2002.
4. F. T. Liu, K. M. Ting and Z. Zhou, "Isolation Forest", IEEE ICDM, 2008.
5. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR, 2011.
6. D. Dasgupta and S. Forrest, "Artificial Immune Systems in Industrial Applications".
