from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import Config


def get_trivial_baseline(X, y):
    classifier = DummyClassifier(strategy="prior")

    return classifier.fit(X, y)


def get_gradient_boosted_baseline(X, y, cfg: Config):
    classifier = HistGradientBoostingClassifier(
        learning_rate=cfg.learning_rate,
        random_state=cfg.seed
    )

    return classifier.fit(X, y)
