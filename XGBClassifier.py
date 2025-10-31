import pandas as pd
import numpy as np
import random
from collections import Counter
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score
)
import matplotlib.pyplot as plt
import itertools
import time
class treeNode:
    def __init__(self, threshold=None, feature_index=None, value=None):
        self.threshold = threshold
        self.feature_index = feature_index
        self.value = value
        self.left = None
        self.right = None

    def is_leaf_Node(self):
        return self.value is not None
class XGBoostClassifier:
    def __init__(self, n_estimators=500, learning_rate=0.5, max_depth=6,
                 lamda=3.0, subsample_features=0.1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.lamda = lamda
        self.subsample_features = subsample_features
        self.trees = []

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _g(self, y_true, y_pred):
        return self._sigmoid(y_pred) - y_true

    def _h(self, y_true, y_pred):
        sig = self._sigmoid(y_pred)
        return sig * (1 - sig)

    def _exact_greedysplit_vectorized(self, X_col, y_true, y_pred):
        """Sparse-aware, vectorized split finder."""
        g = self._g(y_true, y_pred)
        h = self._h(y_true, y_pred)

        # skip all-zero columns
        nonzero_mask = X_col != 0
        X_nz = X_col[nonzero_mask]
        g_nz = g[nonzero_mask]
        h_nz = h[nonzero_mask]

        if X_nz.size < 2:
            return -np.inf, None

        # Total sums
        G_total, H_total = np.sum(g), np.sum(h)

        # Zero-entry contribution
        G_zero = np.sum(g[~nonzero_mask])
        H_zero = np.sum(h[~nonzero_mask])

        # Sort once
        sorted_idx = np.argsort(X_nz)
        X_sorted = X_nz[sorted_idx]
        g_sorted = g_nz[sorted_idx]
        h_sorted = h_nz[sorted_idx]

        # Vectorized prefix sums (no explicit loop)
        G_L = G_zero + np.cumsum(g_sorted)
        H_L = H_zero + np.cumsum(h_sorted)
        G_R = G_total - G_L
        H_R = H_total - H_L

        # Gain for all splits at once
        gain = (G_L**2) / (H_L + self.lamda + 1e-6) + \
               (G_R**2) / (H_R + self.lamda + 1e-6) - \
               (G_total**2) / (H_total + self.lamda + 1e-6)

        best_idx = np.argmax(gain)
        best_gain = gain[best_idx]
        best_threshold = X_sorted[best_idx]

        return best_gain, best_threshold

    def _build_tree(self, X, y_true, y_pred, depth):
        n_samples, n_features = X.shape
        if (n_samples < 3) or (depth >= self.max_depth):
            G = np.sum(self._g(y_true, y_pred))
            H = np.sum(self._h(y_true, y_pred))
            leaf_value = -G / (H + self.lamda + 1e-6)
            return treeNode(value=leaf_value)

        # Random feature subsampling
        feature_indices = np.random.choice(
            n_features,
            int(max(1, self.subsample_features * n_features)),
            replace=False
        )

        best_gain, best_threshold, best_feature = -np.inf, None, None

        for feature_index in feature_indices:
            gain, threshold = self._exact_greedysplit_vectorized(X[:, feature_index], y_true, y_pred)
            if gain > best_gain:
                best_gain, best_threshold, best_feature = gain, threshold, feature_index

        if best_gain < 1e-6:
            G = np.sum(self._g(y_true, y_pred))
            H = np.sum(self._h(y_true, y_pred))
            leaf_value = -G / (H + self.lamda + 1e-6)
            return treeNode(value=leaf_value)

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold

        left_subtree = self._build_tree(X[left_mask], y_true[left_mask], y_pred[left_mask], depth + 1)
        right_subtree = self._build_tree(X[right_mask], y_true[right_mask], y_pred[right_mask], depth + 1)

        node = treeNode(threshold=best_threshold, feature_index=best_feature)
        node.left = left_subtree
        node.right = right_subtree
        return node

    def _predict_tree(self, X, tree):
        y_pred = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            node = tree
            while not node.is_leaf_Node():
                if X[i, node.feature_index] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            y_pred[i] = node.value
        return y_pred

    def fit(self, X, y):
        X = self._extract_row_col_diag_means(X)
        X = np.asarray(X)
        y = np.asarray(y)
        y_mean = np.mean(y)
        y_pred = np.full(y.shape, np.log(y_mean / (1 - y_mean + 1e-6)))

        for _ in range(self.n_estimators):
            tree = self._build_tree(X, y, y_pred, 0)
            self.trees.append(tree)
            update = self._predict_tree(X, tree)
            y_pred += self.learning_rate * update

    def predict(self, X):
        X = self._extract_row_col_diag_means(X)
        X = np.asarray(X)
        y_pred = np.zeros(X.shape[0])
        for tree in self.trees:
            y_pred += self.learning_rate * self._predict_tree(X, tree)
        y_pred = self._sigmoid(y_pred)
        return (y_pred >= 0.5).astype(int)
    def _extract_row_col_diag_means(self,df):
        if isintance(df,np.ndarray):
            df = pd.Dataframe(df)
        n_samples = len(df)
        features = np.zeros((n_samples, 28 + 28 + 55 + 55))
        
        for i, row in enumerate(df.values):
            img = row.reshape(28, 28)
            
            # Row and column means
            row_means = img.mean(axis=1)
            col_means = img.mean(axis=0)
            
            # Diagonal means (slope +1)
            diag_means_pos = [np.mean(np.diag(img, k)) for k in range(-27, 28)]
            # Diagonal means (slope -1)
            diag_means_neg = [np.mean(np.diag(np.fliplr(img), k)) for k in range(-27, 28)]
            
            # Combine all features
            features[i, :] = np.concatenate([row_means, col_means, diag_means_pos, diag_means_neg])
        
        # Create column names
        cols = (
            [f"row_mean_{i}" for i in range(28)]
            + [f"col_mean_{i}" for i in range(28)]
            + [f"diag_pos_mean_{i}" for i in range(55)]
            + [f"diag_neg_mean_{i}" for i in range(55)]
        )
        
        return pd.DataFrame(features, columns=cols)
if __name__ == '__main__':
    def read_data(trainfile='MNIST_train.csv', validationfile='MNIST_validation.csv'):
        dftrain = pd.read_csv(trainfile)
        dfval = pd.read_csv(validationfile)

        featurecols = list(dftrain.columns)
        featurecols.remove('label')
        featurecols.remove('even')
        targetcol = 'even'

        Xtrain = dftrain[featurecols]
        ytrain = dftrain[targetcol]
        Xval = dfval[featurecols]
        yval = dfval[targetcol]

        return (Xtrain, ytrain, Xval, yval)

    Xtrain, ytrain, Xval, yval = read_data()

    model = XGBoostClassifier(
        n_estimators=500,
        learning_rate=0.5,
        max_depth=6,
        lamda=1,
        subsample_features=0.1
    )

    print("Training started...")
    start_time = time.time()
    model.fit(Xtrain, ytrain)
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.2f} seconds\n")

    print("Predicting on validation data...")
    start_time = time.time()
    ypred = model.predict(Xval)
    predict_time = time.time() - start_time
    print(f"Prediction completed in {predict_time:.2f} seconds\n")

    acc = accuracy_score(yval, ypred)
    prec = precision_score(yval, ypred)
    rec = recall_score(yval, ypred)

    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(yval, ypred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues', values_format='d')
    plt.title("Confusion Matrix")
    plt.show()

