from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted
from tqdm.auto import tqdm


class TargetEncoder:
    """Encode categories with train statistics or preceding train rows."""

    def __init__(self, columns):
        self.columns = columns

    def fit_transform(self, X, y, ordered):
        X = np.asarray(X, dtype=object)
        target = pd.Series(np.asarray(y, dtype=float))
        self.prior_ = target.mean()
        self.means_ = {}
        transformed = X.copy()
        for column in self.columns:
            values = pd.Series(X[:, column]).where(pd.notna(X[:, column]), np.nan)
            groups = target.groupby(values, sort=False, dropna=False)
            self.means_[column] = groups.mean()
            if ordered:
                count = groups.cumcount().to_numpy()
                positive = (groups.cumsum() - target).to_numpy()
                # A fixed prior avoids using future labels for first occurrences.
                encoded = np.divide(
                    positive, count, out=np.full(len(y), 0.5), where=count > 0
                )
            else:
                encoded = values.map(self.means_[column]).to_numpy()
            transformed[:, column] = encoded
        return transformed.astype(np.float32)

    def transform(self, X):
        X = np.asarray(X, dtype=object)
        transformed = X.copy()
        for column, means in self.means_.items():
            values = pd.Series(X[:, column]).where(pd.notna(X[:, column]), np.nan)
            transformed[:, column] = values.map(means).fillna(self.prior_).to_numpy()
        return transformed.astype(np.float32)


class Quantizer:
    def __init__(self, strategy, nbins, columns, random_state):
        self.strategy = strategy
        self.nbins = nbins
        self.columns = columns
        self.random_state = random_state

    def fit(self, X, y):
        self.borders_ = {}
        quantiles = np.linspace(0, 1, self.nbins + 1)[1:-1]
        for column in self.columns:
            present = ~np.isnan(X[:, column])
            values = X[present, column]
            if values.size == 0 or self.nbins == 1 or values.min() == values.max():
                borders = []
            elif self.strategy == "uniform":
                borders = np.linspace(values.min(), values.max(), self.nbins + 1)[1:-1]
            elif self.strategy == "quantile":
                # Exclude the maximum so repeated maxima do not create an empty bin.
                borders = np.quantile(values, quantiles)
                borders = borders[borders < values.max()]
            else:
                tree = DecisionTreeClassifier(
                    criterion="entropy", max_leaf_nodes=self.nbins,
                    min_samples_leaf=2, random_state=self.random_state,
                ).fit(values.reshape(-1, 1), y[present])
                borders = tree.tree_.threshold[tree.tree_.feature >= 0]
            self.borders_[column] = np.unique(borders)
        return self

    def transform(self, X):
        transformed = X.copy()
        for column, borders in self.borders_.items():
            values = X[:, column]
            bins = np.searchsorted(borders, values, side="left")
            # All missing values share a bin reserved for missingness.
            bins[np.isnan(values)] = -1
            transformed[:, column] = bins
        return transformed


class Boosting(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = None,
        cat_features=None,
        ordered_cat: bool = True,
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str | None = "Bernoulli",
        rsm: float = 1.0,
        goss: bool = False,
        goss_k: float = 0.2,
        quantization_type: str | None = None,
        nbins: int = 255,
    ):
        self.base_model_class = base_model_class
        self.base_model_params = base_model_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.cat_features = cat_features
        self.ordered_cat = ordered_cat
        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type
        self.rsm = rsm
        self.goss = goss
        self.goss_k = goss_k
        self.quantization_type = quantization_type
        self.nbins = nbins

    sigmoid = staticmethod(expit)

    @staticmethod
    def loss_fn(y, z):
        return np.logaddexp(0.0, -y * z).mean()

    @staticmethod
    def grad_fn(y, z):
        return -y * expit(-y * z)

    def _initialize(self, X, y):
        if not (0 < self.learning_rate <= 1):
            raise ValueError("learning_rate must be in (0, 1]")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be positive")
        if not (0 < self.subsample <= 1 and 0 < self.rsm <= 1 and 0 < self.goss_k <= 1):
            raise ValueError("subsample, rsm, and goss_k must be in (0, 1]")
        if self.bootstrap_type not in (None, "Bernoulli", "Bayesian"):
            raise ValueError("Unknown bootstrap_type")
        if self.bagging_temperature < 0:
            raise ValueError("bagging_temperature must be nonnegative")
        if self.quantization_type not in (None, "uniform", "quantile", "piecewise"):
            raise ValueError("Unknown quantization_type")
        if self.quantization_type is not None and self.nbins < 1:
            raise ValueError("nbins must be positive")
        if self.early_stopping_rounds is not None and self.early_stopping_rounds < 0:
            raise ValueError("early_stopping_rounds must be nonnegative")

        X = np.asarray(X)
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("Boosting requires two classes")
        self.n_features_in_ = X.shape[1]
        y = self._encode_target(y)
        self.models, self.gammas, self.feature_indices_ = [], [], []
        self.history = defaultdict(list)
        self.best_iteration_ = None
        self.best_score_ = None
        self._rng = np.random.default_rng(self.random_state)

        cat_columns = tuple(self.cat_features) if self.cat_features is not None else ()
        self.encoder_ = TargetEncoder(cat_columns) if cat_columns else None
        if self.encoder_ is None:
            X = X.astype(np.float32, copy=False)
        else:
            X = self.encoder_.fit_transform(
                X, y == 1, ordered=self.ordered_cat
            )
        self.quantizer_ = None
        if self.quantization_type is not None:
            numeric_columns = [j for j in range(self.n_features_in_) if j not in cat_columns]
            self.quantizer_ = Quantizer(
                self.quantization_type, self.nbins, numeric_columns, self.random_state
            ).fit(X, y)
            X = self.quantizer_.transform(X)
        return X, y

    def _encode_target(self, y):
        y = np.asarray(y)
        if y.ndim != 1 or not np.isin(y, self.classes_).all():
            raise ValueError("y must be one-dimensional and contain known class labels")
        return np.where(y == self.classes_[1], 1.0, -1.0)

    def _transform(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected a matrix with {self.n_features_in_} features")
        if self.encoder_ is None:
            X = X.astype(np.float32, copy=False)
        else:
            X = self.encoder_.transform(X)
        return self.quantizer_.transform(X) if self.quantizer_ is not None else X

    def _sample_rows(self, residual):
        n = len(residual)
        if self.goss and self.subsample < 1:
            # Randomize ties, which occur for every row in the initial round.
            order = self._rng.permutation(n)
            n_large = max(1, int(self.goss_k * n))
            partition = np.argpartition(-np.abs(residual[order]), n_large - 1)
            large, small = order[partition[:n_large]], order[partition[n_large:]]
            small = small[self._rng.random(small.size) < self.subsample]
            weights = np.concatenate((np.ones(large.size), np.full(small.size, 1 / self.subsample)))
            return np.concatenate((large, small)), weights
        if self.bootstrap_type == "Bayesian" and not self.goss:
            weights = self._rng.exponential(size=n) ** self.bagging_temperature
            return slice(None), weights
        if self.bootstrap_type == "Bernoulli" and self.subsample < 1:
            rows = np.flatnonzero(self._rng.random(n) < self.subsample)
            if rows.size == 0:
                rows = self._rng.integers(n, size=1)
            return rows, None
        return slice(None), None

    def _find_optimal_gamma(self, y, old_predictions, new_predictions):
        # The logistic loss along the update is convex, so its slope is monotone.
        update = self.learning_rate * y * new_predictions
        margin = y * old_predictions

        def slope(gamma):
            return np.sum(-update * expit(-margin - gamma * update))

        if slope(0.0) >= 0:
            return 0.0
        if slope(1.0) <= 0:
            return 1.0
        lower, upper = 0.0, 1.0
        for _ in range(16):
            mid = (lower + upper) / 2
            if slope(mid) < 0:
                lower = mid
            else:
                upper = mid
        return lower

    def _boost_step(self, X, y, raw):
        residual = -self.grad_fn(y, raw)
        rows, weights = self._sample_rows(residual)
        features = slice(None)
        if self.rsm < 1:
            features = np.flatnonzero(self._rng.random(X.shape[1]) < self.rsm)
            if features.size == 0:
                features = self._rng.integers(X.shape[1], size=1)
        X_tree = X[:, features]
        model = self.base_model_class(**(self.base_model_params or {}))
        if hasattr(model, "get_params") and model.get_params(deep=False).get("random_state", 0) is None:
            model.set_params(random_state=int(self._rng.integers(np.iinfo(np.int32).max)))
        fit_params = {"sample_weight": weights} if weights is not None else {}
        model.fit(X_tree[rows], residual[rows], **fit_params)
        prediction = model.predict(X_tree)
        gamma = self._find_optimal_gamma(y, raw, prediction)
        self.models.append(model)
        self.gammas.append(gamma)
        self.feature_indices_.append(features)
        raw += self.learning_rate * gamma * prediction

    def _record_metrics(self, prefix, y, raw):
        self.history[f"{prefix}_loss"].append(self.loss_fn(y, raw))
        auc = roc_auc_score(y, raw) if np.any(y != y[0]) else np.nan
        self.history[f"{prefix}_roc_auc"].append(auc)

    def fit(self, X_train, y_train, eval_set=None, use_best_model=False):
        X, y = self._initialize(X_train, y_train)
        raw = np.zeros(len(y))
        if eval_set is not None:
            X_valid, y_valid = eval_set
            X_valid = self._transform(X_valid)
            y_valid = self._encode_target(y_valid)
            valid_raw = np.zeros(len(y_valid))

        metric = self.eval_metric or ("valid_loss" if eval_set is not None else "train_loss")
        available = {"train_loss", "train_roc_auc"}
        if eval_set is not None:
            available.update({"valid_loss", "valid_roc_auc"})
        if metric not in available:
            raise ValueError(f"Metric {metric!r} is unavailable with this eval_set")

        patience = self.early_stopping_rounds if eval_set is not None else 0
        minimize = metric.endswith("_loss")
        iterations = range(self.n_estimators)
        for i in tqdm(iterations, disable=not self.verbose):
            self._boost_step(X, y, raw)
            self._record_metrics("train", y, raw)
            if eval_set is not None:
                prediction = self.models[-1].predict(X_valid[:, self.feature_indices_[-1]])
                valid_raw += self.learning_rate * self.gammas[-1] * prediction
                self._record_metrics("valid", y_valid, valid_raw)

            score = self.history[metric][-1]
            better = self.best_score_ is None or (
                score < self.best_score_ if minimize else score > self.best_score_
            )
            if better and np.isfinite(score):
                self.best_score_ = score
                self.best_iteration_ = i
            if patience and self.best_iteration_ is not None and i - self.best_iteration_ >= patience:
                break

        if use_best_model and self.best_iteration_ is not None:
            end = self.best_iteration_ + 1
            self.models = self.models[:end]
            self.gammas = self.gammas[:end]
            self.feature_indices_ = self.feature_indices_[:end]
        for key in self.history:
            self.history[key] = np.asarray(self.history[key])
        return self

    def partial_fit(self, X, y):
        if hasattr(self, "encoder_"):
            X, y = self._transform(X), self._encode_target(y)
        else:
            X, y = self._initialize(X, y)
        raw = self._raw_predictions(X)
        for key, values in self.history.items():
            self.history[key] = list(values[:len(self.models)])
        self._boost_step(X, y, raw)
        self._record_metrics("train", y, raw)
        return self

    def _raw_predictions(self, X):
        raw = np.zeros(X.shape[0])
        for model, gamma, features in zip(self.models, self.gammas, self.feature_indices_):
            if gamma:
                raw += self.learning_rate * gamma * model.predict(X[:, features])
        return raw

    def decision_function(self, X):
        check_is_fitted(self, "classes_")
        return self._raw_predictions(self._transform(X))

    def predict_proba(self, X):
        raw = self.decision_function(X)
        return np.column_stack((expit(-raw), expit(raw)))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def score(self, X, y):
        return roc_auc_score(self._encode_target(y), self.decision_function(X))

    def plot_history(self, keys):
        import matplotlib.pyplot as plt

        check_is_fitted(self, "classes_")
        keys = [keys] if isinstance(keys, str) else keys
        _, ax = plt.subplots(figsize=(7, 3.5))
        for key in keys:
            values = self.history[key]
            ax.plot(np.arange(1, len(values) + 1), values, label=key)
        if self.best_iteration_ is not None:
            ax.axvline(self.best_iteration_ + 1, color="grey", linestyle=":", label="Лучшая итерация")
        ax.set(xlabel="Итерация")
        ax.legend()
        return ax

    def get_feature_importance(self, X=None, y=None, type="split"):
        check_is_fitted(self, "classes_")
        if type != "split":
            raise ValueError("Only split importance is supported")
        importance = np.zeros(self.n_features_in_)
        for model, gamma, features in zip(self.models, self.gammas, self.feature_indices_):
            importance[features] += gamma * model.feature_importances_
        total = importance.sum()
        return importance / total if total else importance


BoostingClassifier = Boosting
