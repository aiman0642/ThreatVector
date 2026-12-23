import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"
DROP = ["id", "label", "attack_cat"]  # these would give away the answer

def load(train_source=TRAIN_FILE, test_source=TEST_FILE):
    train = pd.read_csv(train_source, encoding="utf-8-sig")
    test = pd.read_csv(test_source, encoding="utf-8-sig")
    if len(train) < len(test):  # the file names are swapped
        train, test = test, train
    return train, test

def preprocess(train, test):
    cat = ["proto", "service", "state"]
    num = [c for c in train.columns if c not in DROP + cat]
    medians = train[num].median()
    top = {c: train[c].value_counts().head(10).index for c in cat}
    log_cols = [c for c in num if train[c].min() >= 0 and train[c].max() > 100]

    def transform(df):
        n = df[num].replace([np.inf, -np.inf], np.nan).fillna(medians)
        n[log_cols] = np.log1p(n[log_cols].clip(lower=0))  # shrink huge values
        t = df[cat].astype(str)
        for c in cat:
            t[c] = t[c].where(t[c].isin(top[c]), "other")
        return pd.concat([n, pd.get_dummies(t)], axis=1).astype(float)  # text to 0/1

    X_train = transform(train)
    return X_train, transform(test).reindex(columns=X_train.columns, fill_value=0)
def eigen_analysis(Z):
    C = (Z.T @ Z) / (len(Z) - 1)              # covariance matrix
    values, vectors = np.linalg.eigh(C)       # eigenvalues and eigenvectors
    order = np.argsort(values)[::-1]          # largest first
    return C, values[order], vectors[:, order]

def run(train, test):
    X_train, X_test = preprocess(train, test)
    scaler = StandardScaler()                 # z = (x - mean) / std
    Z_train = scaler.fit_transform(X_train)
    Z_test = scaler.transform(X_test)

    C, eigenvalues, _ = eigen_analysis(Z_train)
    cumulative = np.cumsum(eigenvalues / eigenvalues.sum())
    k = int(np.searchsorted(cumulative, 0.95) + 1)   # keep 95% of variance

    pca = PCA(n_components=k, svd_solver="full").fit(Z_train)
    P_train, P_test = pca.transform(Z_train), pca.transform(Z_test)

    normal = P_train[train["label"].values == 0]
    fit_part, valid_part = train_test_split(normal, test_size=0.2, random_state=42)
    kmeans = KMeans(n_clusters=64, n_init=3, random_state=42).fit(fit_part)

    return {
        "columns": list(X_train.columns), "covariance": C,
        "eigenvalues": eigenvalues, "cumulative": cumulative, "components": k,
        "points": P_test[:, :2],
        # transform() gives Euclidean distances; min() picks the nearest centre
        "valid_scores": kmeans.transform(valid_part).min(axis=1),
        "scores": kmeans.transform(P_test).min(axis=1),
        "labels": test["label"].values, "category": test["attack_cat"].values,
    }
def evaluate(result, percentile=95):
    threshold = np.percentile(result["valid_scores"], percentile)
    pred = (result["scores"] > threshold).astype(int)
    y = result["labels"]
    return pred, {
        "Threshold": threshold,
        "Recall": recall_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred),
        "False alarm rate": pred[y == 0].mean(),
        "ROC AUC": roc_auc_score(y, result["scores"]),
    }

if __name__ == "__main__":
    result = run(*load())
    pred, metrics = evaluate(result)
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")
