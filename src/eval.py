import math

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.model import ReadmittanceModel


import torch


def evaluate_model(*, model, loader, threshold, capacity):
    model.eval()

    predictions = []
    scores = []
    actual = []

    with torch.no_grad():

        for X, y in loader:
            z = model(X)
            probs = torch.sigmoid(z)
            preds = (probs >= threshold).float()

            predictions.extend(preds.numpy().reshape(-1))
            scores.extend(probs.numpy().reshape(-1))
            actual.extend(y.numpy().reshape(-1))

    accuracy = accuracy_score(actual, predictions)
    precision = precision_score(actual, predictions, zero_division=0)
    recall = recall_score(actual, predictions, zero_division=0)
    f1 = f1_score(actual, predictions, zero_division=0)
    confusion = confusion_matrix(actual, predictions, labels=[0, 1])
    pr_auc = average_precision_score(actual, scores)

    review = review_capacity(actual, scores, capacity)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": float(pr_auc),
        "confusion": confusion.tolist(),
        "review": review,
    }


def evaluate_baseline(model, X, y, threshold, capacity):
    scores = model.predict_proba(X)[:, 1]
    predictions = (scores >= threshold).astype(int)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)
    confusion = confusion_matrix(y, predictions, labels=[0, 1])
    pr_auc = average_precision_score(y, scores)

    review = review_capacity(y, scores, capacity)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
        "confusion": confusion.tolist(),
        "review": review
    }


def review_capacity(y, scores, capacity):
    y = np.asarray(y)
    scores = np.asarray(scores)

    k = math.floor(capacity * len(y))

    sort = np.argsort(-scores)

    flagged = y[sort[:k]]

    precision_at_k = float(np.sum(flagged == 1) / len(flagged))
    recall_at_k = float(np.sum(flagged == 1) / np.sum(y == 1))

    return {
        "k": k,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
    }
