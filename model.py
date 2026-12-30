import numpy as np
import pandas as pd

CLASSES = ["Normal", "DoS Flood", "Port Scan", "Brute Force"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def generate_network_data(n_samples: int = 2000, attack_ratio: float = 0.3, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic network flow records modeled on NSL-KDD / CIC-IDS2017 features.
    Classes: Normal, DoS Flood, Port Scan, Brute Force.
    """
    rng = np.random.default_rng(seed)
    n_attacks = int(n_samples * attack_ratio)
    n_normal = n_samples - n_attacks

    n_dos = n_attacks // 3
    n_scan = n_attacks // 3
    n_brute = n_attacks - (n_dos + n_scan)

    records = []

    # 1. Normal Traffic
    for _ in range(n_normal):
        records.append({
            "duration": round(float(rng.uniform(0.1, 15.0)), 2),
            "protocol_type": rng.choice(["TCP", "UDP", "ICMP"], p=[0.75, 0.20, 0.05]),
            "src_bytes": int(rng.integers(200, 12000)),
            "dst_bytes": int(rng.integers(400, 25000)),
            "packet_rate": round(float(rng.uniform(5.0, 80.0)), 1),
            "syn_error_rate": round(float(rng.uniform(0.0, 0.08)), 3),
            "failed_logins": 0,
            "dst_port": int(rng.choice([80, 443, 53, 8080])),
            "label": "Normal",
        })

    # 2. DoS Flood
    for _ in range(n_dos):
        records.append({
            "duration": round(float(rng.uniform(0.01, 2.5)), 2),
            "protocol_type": rng.choice(["TCP", "UDP", "ICMP"], p=[0.60, 0.25, 0.15]),
            "src_bytes": int(rng.integers(45000, 250000)),
            "dst_bytes": int(rng.integers(0, 150)),
            "packet_rate": round(float(rng.uniform(450.0, 2500.0)), 1),
            "syn_error_rate": round(float(rng.uniform(0.65, 1.0)), 3),
            "failed_logins": 0,
            "dst_port": int(rng.choice([80, 443])),
            "label": "DoS Flood",
        })

    # 3. Port Scan
    for _ in range(n_scan):
        records.append({
            "duration": round(float(rng.uniform(0.001, 0.2)), 3),
            "protocol_type": "TCP",
            "src_bytes": int(rng.integers(40, 180)),
            "dst_bytes": int(rng.integers(0, 60)),
            "packet_rate": round(float(rng.uniform(120.0, 600.0)), 1),
            "syn_error_rate": round(float(rng.uniform(0.50, 0.95)), 3),
            "failed_logins": 0,
            "dst_port": int(rng.integers(20, 65000)),
            "label": "Port Scan",
        })

    # 4. Brute Force
    for _ in range(n_brute):
        records.append({
            "duration": round(float(rng.uniform(1.0, 10.0)), 2),
            "protocol_type": "TCP",
            "src_bytes": int(rng.integers(800, 4500)),
            "dst_bytes": int(rng.integers(800, 4500)),
            "packet_rate": round(float(rng.uniform(20.0, 110.0)), 1),
            "syn_error_rate": round(float(rng.uniform(0.05, 0.25)), 3),
            "failed_logins": int(rng.integers(3, 18)),
            "dst_port": int(rng.choice([22, 21, 3389])),
            "label": "Brute Force",
        })

    return pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _encode_features(df: pd.DataFrame, encoder=None):
    """One-hot encodes protocol_type using pure pandas/numpy (zero Cython DLLs)."""
    numeric_cols = [
        "duration",
        "src_bytes",
        "dst_bytes",
        "packet_rate",
        "syn_error_rate",
        "failed_logins",
        "dst_port",
    ]
    X = df[numeric_cols].copy()
    for proto in ["TCP", "UDP", "ICMP"]:
        X[f"protocol_{proto}"] = (df["protocol_type"] == proto).astype(float)
    return X, ["TCP", "UDP", "ICMP"]


class _DecisionTreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class PureNumpyRandomForest:
    """Pure NumPy Random Forest Classifier (CART + Gini Impurity + Bootstrap Aggregating)."""

    def __init__(self, n_estimators: int = 60, max_depth: int = 6, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.rng = np.random.default_rng(seed)
        self.trees = []
        self.feature_importances_ = None

    def _gini(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=len(CLASSES))
        probs = counts / len(y)
        return 1.0 - float(np.sum(probs ** 2))

    def _best_split(self, X: np.ndarray, y: np.ndarray, feat_idxs: np.ndarray):
        best_gain = -1.0
        best_feat, best_thresh = None, None
        parent_gini = self._gini(y)
        n = len(y)

        for feat in feat_idxs:
            col = X[:, feat]
            thresholds = np.percentile(col, [15, 30, 50, 70, 85])
            for thresh in np.unique(thresholds):
                left_mask = col <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n - n_left
                if n_left < 2 or n_right < 2:
                    continue
                gain = parent_gini - (
                    (n_left / n) * self._gini(y[left_mask])
                    + (n_right / n) * self._gini(y[~left_mask])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gain

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int, gains: np.ndarray):
        counts = np.bincount(y, minlength=len(CLASSES))
        majority_class = int(np.argmax(counts))

        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < 5:
            return _DecisionTreeNode(value=majority_class)

        n_feats = X.shape[1]
        sub_feats = self.rng.choice(n_feats, size=max(2, int(np.sqrt(n_feats))), replace=False)
        feat, thresh, gain = self._best_split(X, y, sub_feats)

        if feat is None or gain <= 1e-6:
            return _DecisionTreeNode(value=majority_class)

        gains[feat] += gain * len(y)
        left_mask = X[:, feat] <= thresh
        left = self._build_tree(X[left_mask], y[left_mask], depth + 1, gains)
        right = self._build_tree(X[~left_mask], y[~left_mask], depth + 1, gains)
        return _DecisionTreeNode(feature=feat, threshold=thresh, left=left, right=right)

    def fit(self, X_df: pd.DataFrame, y_series: pd.Series):
        X = X_df.to_numpy(dtype=float)
        y = np.array([CLASS_TO_IDX[lbl] for lbl in y_series], dtype=int)
        n_samples, n_features = X.shape
        total_gains = np.zeros(n_features, dtype=float)
        self.trees = []

        for _ in range(self.n_estimators):
            boot_idx = self.rng.integers(0, n_samples, size=n_samples)
            tree = self._build_tree(X[boot_idx], y[boot_idx], depth=0, gains=total_gains)
            self.trees.append(tree)

        norm = np.sum(total_gains)
        self.feature_importances_ = total_gains / norm if norm > 0 else np.ones(n_features) / n_features
        return self

    def _predict_one(self, row: np.ndarray, node: _DecisionTreeNode) -> int:
        while node.value is None:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X_df: pd.DataFrame) -> list[str]:
        X = X_df.to_numpy(dtype=float)
        preds = []
        for row in X:
            votes = [self._predict_one(row, t) for t in self.trees]
            winner = int(np.argmax(np.bincount(votes, minlength=len(CLASSES))))
            preds.append(CLASSES[winner])
        return preds


def train_nids_model(df: pd.DataFrame):
    """Trains our Pure NumPy Random Forest Classifier and evaluates accuracy."""
    X, encoder = _encode_features(df)
    y = df["label"].reset_index(drop=True)

    # Stratified-style deterministic 80/20 split using NumPy
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(df))
    split = int(0.80 * len(df))
    train_idx, test_idx = indices[:split], indices[split:]

    clf = PureNumpyRandomForest(n_estimators=60, max_depth=6, seed=42)
    clf.fit(X.iloc[train_idx], y.iloc[train_idx])

    y_pred = clf.predict(X.iloc[test_idx])
    y_true = y.iloc[test_idx].tolist()
    acc = sum(p == t for p, t in zip(y_pred, y_true)) / len(y_true)

    feat_imp = (
        pd.DataFrame({"Feature": X.columns, "Importance": clf.feature_importances_})
        .sort_values(by="Importance", ascending=True)
        .reset_index(drop=True)
    )

    return clf, encoder, acc, {}, feat_imp


def predict_flows(df: pd.DataFrame, clf: PureNumpyRandomForest, encoder=None) -> pd.DataFrame:
    """Predicts intrusion classes and attaches SOC severity & mitigation actions."""
    result_df = df.copy()
    X, _ = _encode_features(result_df, encoder=encoder)
    result_df["predicted_label"] = clf.predict(X)

    severities, mitigations = [], []
    for _, row in result_df.iterrows():
        sev, act = tag_threat_severity(row)
        severities.append(sev)
        mitigations.append(act)

    result_df["severity"] = severities
    result_df["mitigation_action"] = mitigations
    return result_df

def tag_threat_severity(row: pd.Series) -> tuple[str, str]:
    """Assigns SOC risk severity and immediate defensive action."""
    attack = row["predicted_label"]

    if attack == "Normal":
        return "LOW", "No action required — benign traffic"

    if attack == "DoS Flood":
        if row["packet_rate"] > 1200 or row["syn_error_rate"] > 0.85:
            return "CRITICAL", "Drop source IP via firewall (ufw deny) & enable SYN cookies"
        return "HIGH", "Apply rate-limiting rules on edge router / load balancer"

    if attack == "Brute Force":
        if row["failed_logins"] >= 8:
            return "CRITICAL", f"Lock target account & ban IP on port {row['dst_port']} (Fail2Ban)"
        return "HIGH", f"Enforce MFA & throttle auth attempts on port {row['dst_port']}"

    if attack == "Port Scan":
        return "MEDIUM", "Log reconnaissance source IP & alert SOC analyst for follow-up probing"

    return "MEDIUM", "Inspect packet payload in Wireshark"
