# Intelligent-Fraud-Detection-Agent
A cost-sensitive intelligent fraud detection agent combining rule-based reasoning, machine learning, anomaly detection, and Bayesian Decision Theory to make risk-aware transaction decisions.
Intelligent Fraud Detection Agent
A cost-sensitive credit card fraud detection system that combines rule-based reasoning, machine learning, anomaly detection, and Bayesian Decision Theory to recommend one of three actions: APPROVE, REVIEW, or BLOCK.

The project was developed as part of the Introduction to AI course in the M.Sc. Data and Business Analytics programme at Jaypee Institute of Information Technology, Noida.
Project overview
Most fraud-detection models focus on predicting whether a transaction is fraudulent. This project also considers the cost of each possible action. For every transaction, the agent estimates fraud probability and chooses the action with the lowest expected cost.

The system combines:
- Rule-based reasoning: seven IF–THEN rules evaluated using forward chaining.
- Machine learning: Gaussian Naive Bayes, Logistic Regression, Decision Tree, and Random Forest.
- Anomaly detection: Isolation Forest and a simplified Artificial Immune System using negative selection.
- Stacking: combines signals from the detection components into a fraud-probability estimate.
- Cost-sensitive decision-making: applies Bayesian Decision Theory to select the action with minimum expected cost.
- Explainability: provides the estimated probability, expected costs, fired rules, and unusual features behind a decision.
Decision logic
For a transaction with estimated fraud probability p, transaction amount A, false-block cost C_FB, and review cost C_REV, the agent compares:
Action	Expected cost
APPROVE	p × A
REVIEW	C_REV
BLOCK	(1 − p) × C_FB


The action with the lowest expected cost is selected. The default assumptions in the implementation are C_FB = 50 and C_REV = 10; the Streamlit app allows these assumptions to be changed.
Repository contents
intelligent-fraud-detection-agent/
├── ai_project.ipynb
├── fraud_agent.py
├── app.py
├── agent_bundle.joblib
├── sample_transactions.csv
├── Fraud_Detection_Report.pdf
├── requirements.txt
└── README.md
- ai_project.ipynb — data preparation, model development, evaluation, decision analysis, and report figures.
- fraud_agent.py — builds and loads the trained agent, generates the model bundle, and creates sample transactions.
- app.py — Streamlit interface for sample transactions, CSV uploads, and manual transaction entry.
- agent_bundle.joblib — serialized trained models and supporting objects used by the application.
- sample_transactions.csv — sample transactions generated for the application.
- Fraud_Detection_Report.pdf — project report with methodology, evaluation, findings, and limitations.
- requirements.txt — Python dependencies.
Dataset
The project uses the Credit Card Fraud Detection dataset provided by the Machine Learning Group of ULB.

Dataset page: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download creditcard.csv from Kaggle and place it in the project directory before running the notebook or rebuilding the agent. The dataset contains anonymized transaction features and a Class target column.

The notebook creates the train, validation, and test splits. SMOTE is applied to the training split only; validation and test data retain the original class distribution.
Setup
Use Python 3.10 or a compatible Python version with the listed dependencies.
1. Clone or download this repository.
2. Install the dependencies:
   pip install -r requirements.txt
3. Download creditcard.csv from the dataset link above and place it in the project directory.
Reproduce the model
1. Open ai_project.ipynb in Jupyter Notebook or JupyterLab.
2. Run the notebook cells in order. The notebook prepares the data and creates intermediate files such as train_raw.csv, train_balanced.csv, val.csv, and test.csv, along with evaluation outputs.
3. Run the agent-building script from the project directory:
   python fraud_agent.py
   This trains/rebuilds the agent bundle and generates agent_bundle.joblib and sample_transactions.csv.
Run the Streamlit application
Make sure agent_bundle.joblib and sample_transactions.csv are present in the same working directory as the application, then run:
streamlit run app.py
The application provides three ways to test the agent:
- Try a sample: inspect a sample transaction and its decision.
- Upload a CSV: upload transactions with the required feature columns.
- Manual entry: enter selected transaction values and inspect the resulting decision.
Reported results
On the held-out test set described in the project report:
- The test set contained 56,962 transactions, including 99 fraud cases.
- The combined model achieved an F1 score of 0.848 at a 0.5 threshold.
- The cost-optimal agent recorded a total cost of 2,967.6, compared with 4,312.8 for the combined model at a fixed 0.5 threshold.
- This represents a reported 31.2% reduction in total cost under the project's assumed cost settings.
These are results from the project's evaluation and cost assumptions, not a guarantee of performance on live payment data.
Limitations
- The false-block and manual-review costs are assumptions and may differ across financial institutions.
- The test set contains a limited number of fraud cases, so results may vary across data splits.
- Features V1 to V28 are anonymized and do not have direct business interpretations.
- The Artificial Immune System is a simplified implementation using six selected features.
- The project uses an offline public dataset and is not connected to live payment systems.
Team
- Rahul Bisht
Academic context
M.Sc. Data and Business Analytics
Department of Computer Applications
Jaypee Institute of Information Technology, Noida
Course: Introduction to AI | Semester 3 | 2026–2027
