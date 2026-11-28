import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BUNDLE = "agent_bundle.joblib"
COST_FALSE_BLOCK = 50.0     # cost assumptions (same as Step 6)
COST_REVIEW = 10.0
ACTIONS = ["APPROVE", "REVIEW", "BLOCK"]
AIS_FEATURES = ["V14", "V12", "V17", "V10", "V4", "V11"]

# ---------------- Rules (same as Step 2) ----------------------------------
RULES = [
    ("R1", {"LowV14", "LowV12"}, "PatternA"),
    ("R2", {"LowV17", "LowV10"}, "PatternB"),
    ("R3", {"HighV4", "HighV11"}, "PatternC"),
    ("R4", {"PatternA", "PatternB"}, "HighRisk"),
    ("R5", {"PatternA", "HighAmount"}, "Suspicious"),
    ("R6", {"HighRisk"}, "Suspicious"),
    ("R7", {"PatternC", "PatternA"}, "Suspicious"),
]
RULE_TEXT = {
    "R1": "V14 and V12 are both unusually low",
    "R2": "V17 and V10 are both unusually low",
    "R3": "V4 and V11 are both unusually high",
    "R4": "two abnormal patterns (A and B) appear together",
    "R5": "abnormal pattern A with a very high amount",
    "R6": "a high-risk combination of patterns was found",
    "R7": "abnormal patterns C and A appear together",
}


def get_facts(row, TH):
    facts = set()
    if row["Amount"] > TH["Amount_high"]: facts.add("HighAmount")
    if row["V14"] < TH["V14_low"]: facts.add("LowV14")
    if row["V12"] < TH["V12_low"]: facts.add("LowV12")
    if row["V17"] < TH["V17_low"]: facts.add("LowV17")
    if row["V10"] < TH["V10_low"]: facts.add("LowV10")
    if row["V4"] > TH["V4_high"]: facts.add("HighV4")
    if row["V11"] > TH["V11_high"]: facts.add("HighV11")
    return facts


def forward_chain(facts):
    facts, fired, changed = set(facts), [], True
    while changed:
        changed = False
        for name, premises, conclusion in RULES:
            if premises <= facts and conclusion not in facts:
                facts.add(conclusion)
                fired.append(name)
                changed = True
    return facts, fired


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------- The agent -----------------------------------------------
class FraudAgent:
    def __init__(self, bundle):
        self.b = bundle

    @classmethod
    def load(cls, path=BUNDLE):
        return cls(joblib.load(path))

    # PERCEIVE: raw transaction -> scaled features
    def _scale(self, raw):
        df = raw[self.b["features"]].astype(float).copy()
        df[["Time", "Amount"]] = self.b["scaler"].transform(df[["Time", "Amount"]])
        return df

    # REASON: every module looks at the transaction
    def _stack_features(self, X):
        b = self.b
        flags, fired = [], []
        for _, row in X.iterrows():
            facts, f = forward_chain(get_facts(row, b["TH"]))
            flags.append(int("Suspicious" in facts))
            fired.append(f)
        ais_in = ((X[AIS_FEATURES] - b["ais_mu"]) / b["ais_sd"]).values
        feats = pd.DataFrame({
            "rule_flag": flags,
            "nb": logit(b["nb"].predict_proba(X)[:, 1]),
            "lr": logit(b["lr"].predict_proba(X)[:, 1]),
            "dt": logit(b["dt"].predict_proba(X)[:, 1]),
            "rf": logit(b["rf"].predict_proba(X)[:, 1]),
            "if_score": -b["iso"].score_samples(X),
            "ais_score": -b["ais_tree"].query(ais_in, k=1)[0],
        })
        return feats, fired

    # ACT: pick the action with the lowest expected risk
    def decide(self, raw, c_fb=COST_FALSE_BLOCK, c_rev=COST_REVIEW):
        raw = raw.reset_index(drop=True)
        X = self._scale(raw)
        feats, fired = self._stack_features(X)
        p = self.b["meta"].predict_proba(feats)[:, 1]
        amount = raw["Amount"].values.astype(float)
        risks = np.column_stack([p * amount, np.full(len(p), float(c_rev)),
                                 (1 - p) * c_fb])
        idx = risks.argmin(axis=1)
        out = pd.DataFrame({
            "fraud_prob": p, "action": np.array(ACTIONS)[idx], "amount": amount,
            "risk_approve": risks[:, 0], "risk_review": risks[:, 1],
            "risk_block": risks[:, 2],
        })
        out["explanation"] = [self.explain(X.iloc[i], p[i], risks[i], fired[i],
                                           ACTIONS[idx[i]], amount[i])
                              for i in range(len(out))]
        return out

    # EXPLAIN: plain-language reasons
    def explain(self, row, p, risks, fired, action, amount):
        b = self.b
        lines = [f"Estimated fraud probability: {p:.1%}.",
                 f"Expected cost if approved: {risks[0]:.2f}, reviewed: {risks[1]:.2f}, "
                 f"blocked: {risks[2]:.2f}. The cheapest action is {action}."]
        if fired:
            reasons = "; ".join(f"{r} ({RULE_TEXT[r]})" for r in fired)
            lines.append(f"Rules fired: {reasons}.")
        else:
            lines.append("No fraud rule fired.")
        z = ((row - b["g_mean"]) / b["g_std"]).drop("Time")
        top = z[z.abs() >= 3].abs().sort_values(ascending=False).head(3).index
        if len(top):
            parts = []
            for f in top:
                name = "Amount" if f == "Amount" else f
                parts.append(f"{name} is {abs(z[f]):.1f} std "
                             f"{'above' if z[f] > 0 else 'below'} normal")
            lines.append("Most unusual features: " + ", ".join(parts) + ".")
        else:
            lines.append("No single feature is strongly unusual.")
        return lines


# ---------------- Build and save the agent --------------------------------
def build():
    train = pd.read_csv("train_raw.csv")
    bal = pd.read_csv("train_balanced.csv")
    val = pd.read_csv("val.csv")
    features = [c for c in train.columns if c != "Class"]
    genuine = train[train["Class"] == 0]

    # Re-create Step 1's scaler (same split, same seed)
    raw = pd.read_csv("creditcard.csv")
    Xr, yr = raw.drop(columns=["Class"]), raw["Class"]
    Xtr, Xtmp, ytr, ytmp = train_test_split(Xr, yr, test_size=0.40, stratify=yr,
                                            random_state=42)
    _, Xte, _, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp,
                                      random_state=42)
    scaler = RobustScaler().fit(Xtr[["Time", "Amount"]])

    # Sample transactions for the demo app (raw values)
    te = Xte.assign(ActualLabel=yte)
    sample = pd.concat([te[yte == 1].sample(5, random_state=1),
                        te[yte == 0].sample(5, random_state=1)]).sample(frac=1, random_state=2)
    sample.to_csv("sample_transactions.csv", index=False)

    # Rule thresholds
    TH = {"Amount_high": genuine["Amount"].quantile(0.99),
          "V14_low": genuine["V14"].quantile(0.01),
          "V12_low": genuine["V12"].quantile(0.01),
          "V17_low": genuine["V17"].quantile(0.01),
          "V10_low": genuine["V10"].quantile(0.01),
          "V4_high": genuine["V4"].quantile(0.99),
          "V11_high": genuine["V11"].quantile(0.99)}

    print("Training models ...")
    nb = GaussianNB().fit(train[features], train["Class"])
    lr = LogisticRegression(max_iter=1000).fit(bal[features], bal["Class"])
    dt = DecisionTreeClassifier(max_depth=8, random_state=42).fit(bal[features], bal["Class"])
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1,
                                random_state=42).fit(bal[features], bal["Class"])
    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(genuine[features])

    # Artificial immune system (negative selection), same as Step 5
    rng = np.random.default_rng(42)
    mu, sd = genuine[AIS_FEATURES].mean(), genuine[AIS_FEATURES].std()
    self_set = ((genuine[AIS_FEATURES] - mu) / sd).values
    self_sample = self_set[rng.choice(len(self_set), size=min(20000, len(self_set)),
                                      replace=False)]
    candidates = rng.normal(0, 3.0, size=(200000, len(AIS_FEATURES)))
    dist_to_self, _ = cKDTree(self_sample).query(candidates, k=1)
    Xv_ais = ((val[AIS_FEATURES] - mu) / sd).values
    best = None
    for r in [1.5, 2.0, 2.5, 3.0, 4.0]:
        det = candidates[dist_to_self > r]
        if len(det) < 10:
            continue
        tree = cKDTree(det)
        flag = (tree.query(Xv_ais, k=1)[0] < r).astype(int)
        f1 = f1_score(val["Class"], flag, zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, r, tree)
    _, ais_r, ais_tree = best

    bundle = {"features": features, "scaler": scaler, "TH": TH, "nb": nb, "lr": lr,
              "dt": dt, "rf": rf, "iso": iso, "ais_mu": mu, "ais_sd": sd,
              "ais_tree": ais_tree, "ais_radius": ais_r,
              "g_mean": genuine[features].mean(), "g_std": genuine[features].std()}

    # Combiner (stacking + calibration), trained on the validation set
    print("Fitting the combiner on the validation set ...")
    agent = FraudAgent(bundle)
    feats_val, _ = agent._stack_features(val[features])
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    meta.fit(feats_val, val["Class"])
    bundle["meta"] = meta
    print("Combiner ROC-AUC on validation: %.3f" %
          roc_auc_score(val["Class"], meta.predict_proba(feats_val)[:, 1]))

    joblib.dump(bundle, BUNDLE)
    print(f"Saved: {BUNDLE}, sample_transactions.csv")


if __name__ == "__main__":
    build()
