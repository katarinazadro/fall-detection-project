
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif, mutual_info_classif


# DEFINIRANJE TRANSFORMERA ZA ODABIR SENZORSKIH ZNACAJKI

class SensorSelector(BaseEstimator, TransformerMixin):

    def __init__(self, include_hrt=True):
        self.include_hrt = include_hrt

    def fit(self, X, y=None):

        self.columns_ = [
            column for column in X.columns
            if self.include_hrt or not column.startswith("hrt_")
        ]

        return self

    def transform(self, X):
        return X[self.columns_]

# DEFINIRANJE TRANSFORMERA ZA UKLANJANJE KORELIRANIH ZNACAJKI

class CorrelationSelector(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):

        correlation = pd.DataFrame(X).corr().abs().to_numpy()

        selected = []

        for column in range(X.shape[1]):

            redundant = any(
                correlation[column, previous] >= self.threshold
                for previous in selected
            )

            if not redundant:
                selected.append(column)

        self.selected_indices_ = np.array(
            selected, dtype=int
        )

        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_indices_]

# DEFINIRANJE KOMBINIRANOG ODABIRA ZNACAJKI ANOVA I MUTUAL INFORMATION

class CombinedFeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, k=50, random_state=42):

        self.k = k
        self.random_state = random_state

    def fit(self, X, y):

        anova_scores, _ = f_classif(X, y)

        mi_scores = mutual_info_classif(
            X,
            y,
            discrete_features=False,
            random_state=self.random_state
        )

        anova_ranks = pd.Series(anova_scores).rank(
            ascending=False,
            method="average",
            na_option="bottom"
        )

        mi_ranks = pd.Series(mi_scores).rank(
            ascending=False,
            method="average",
            na_option="bottom"
        )

        combined_ranks = (anova_ranks + mi_ranks) / 2

        self.actual_k_ = min(self.k, X.shape[1])

        self.selected_indices_ = np.argsort(
            combined_ranks.to_numpy(),
            kind="stable"
        )[:self.actual_k_]

        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_indices_]