import pandas as pd
import numpy as np
import random
import time
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score
)

from XGBClassifier import XGBoostClassifier
\
class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iters=100):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.theta = None

    def _add_bias(self, x):
        x = np.array(x)
        m, n = x.shape
        x_b = np.c_[np.ones((m, 1)), x]
        return x_b

    def _sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y, mini_batch_size=100):
        X = np.array(X)
        y = np.array(y).reshape(-1, 1)
        x_b = self._add_bias(X)
        m, n = x_b.shape
        theta = np.random.randn(n, 1)

        n_batches = max(1, m // mini_batch_size)
        for epoch in range(self.n_iters):
            indices = np.random.permutation(m)
            x_shuffled = x_b[indices]
            y_shuffled = y[indices]

            for i in range(n_batches):
                start_idx = i * mini_batch_size
                end_idx = start_idx + mini_batch_size
                x_batch = x_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                linear = np.dot(x_batch, theta)
                preds = self._sigmoid(linear)
                gradients = (1 / mini_batch_size) * np.dot(x_batch.T, (preds - y_batch))
                theta -= self.learning_rate * gradients

        self.theta = theta

    def predict(self, X):
        X = np.array(X)
        x_b = self._add_bias(X)
        linear = np.dot(x_b, self.theta)
        probs = self._sigmoid(linear)
        return (probs >= 0.5).astype(int).ravel()

class DecisionTreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None


class DecisionTreeClassifier:
    def __init__(self, max_depth=10, min_samples_split=2, feature_indices=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.feature_indices = feature_indices
        self.root = None

    def fit(self, X, y):
        self.root = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        num_samples, num_features = X.shape
        unique_labels = np.unique(y)

        # Stop if pure or max depth reached
        if (len(unique_labels) == 1 or
                num_samples < self.min_samples_split or
                depth >= self.max_depth):
            leaf_value = Counter(y).most_common(1)[0][0]
            return DecisionTreeNode(value=leaf_value)

        best_feat, best_thresh = self._best_split(X, y)
        if best_feat is None:
            leaf_value = Counter(y).most_common(1)[0][0]
            return DecisionTreeNode(value=leaf_value)

        left_idxs = X[:, best_feat] <= best_thresh
        right_idxs = X[:, best_feat] > best_thresh
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            leaf_value = Counter(y).most_common(1)[0][0]
            return DecisionTreeNode(value=leaf_value)
        left = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)
        return DecisionTreeNode(best_feat, best_thresh, left, right)

    def _best_split(self, X, y):
        best_gain = -1
        split_idx, split_thresh = None, None

        for feat_idx in self.feature_indices:
            thresholds = np.unique(X[:, feat_idx])
            for thr in thresholds:
                gain = self._information_gain(y, X[:, feat_idx], thr)
                if gain > best_gain:
                    best_gain = gain
                    split_idx, split_thresh = feat_idx, thr

        return split_idx, split_thresh

    def _information_gain(self, y, feature_col, threshold):
        parent_entropy = self._entropy(y)
        left_idxs = feature_col <= threshold
        right_idxs = feature_col > threshold

        if len(y[left_idxs]) == 0 or len(y[right_idxs]) == 0:
            return 0

        n = len(y)
        n_l, n_r = len(y[left_idxs]), len(y[right_idxs])
        e_l, e_r = self._entropy(y[left_idxs]), self._entropy(y[right_idxs])
        child_entropy = (n_l / n) * e_l + (n_r / n) * e_r
        return parent_entropy - child_entropy

    def _entropy(self, y):
        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, max_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.trees = []
        n_features = X.shape[1]
        self.max_features = self.max_features or int(np.sqrt(n_features))

        for _ in range(self.n_trees):
            X_sample, y_sample = self._bootstrap_sample(X, y)
            feature_indices = random.sample(range(n_features), self.max_features)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                feature_indices=feature_indices
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _bootstrap_sample(self, X, y):
        n_samples = len(X)
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)
        y_pred = [Counter(preds).most_common(1)[0][0] for preds in tree_preds]
        return np.array(y_pred)

def read_data(trainfile='MNIST_train.csv', validationfile='MNIST_validation.csv'):
    dftrain = pd.read_csv(trainfile)
    dfval = pd.read_csv(validationfile)
    featurecols = list(dftrain.columns)
    featurecols.remove('label')
    featurecols.remove('even')
    targetcol = 'even'

    Xtrain = dftrain[featurecols].values
    ytrain = dftrain[targetcol].values
    Xval = dfval[featurecols].values
    yval = dfval[targetcol].values
    return Xtrain, ytrain, Xval, yval

def evaluate_model(model, Xtrain, ytrain, Xval, yval, name):
    print(f"\n==============================\nTraining {name}...")
    start = time.time()
    model.fit(Xtrain, ytrain)
    end = time.time()

    preds = model.predict(Xval)
    acc = accuracy_score(yval, preds)
    prec = precision_score(yval, preds, average='weighted')
    rec = recall_score(yval, preds, average='weighted')

    print(f"{name} Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"Training Time: {end - start:.2f} seconds")

    cm = confusion_matrix(yval, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title(f"{name} Confusion Matrix")
    plt.show()

if __name__ == "__main__":
    Xtrain, ytrain, Xval, yval = read_data()

    models = [
        (LogisticRegression(learning_rate=0.1, n_iters=100), "Logistic Regression"),
        (RandomForest(n_trees=5, max_depth=10, max_features=20), "Random Forest"),
        (XGBoostClassifier(n_estimators=500, learning_rate=0.1, max_depth=6,lamda=3,subsample_features=0.1), "XGBoost")
    ]

    for model, name in models:
        evaluate_model(model, Xtrain, ytrain, Xval, yval, name)


