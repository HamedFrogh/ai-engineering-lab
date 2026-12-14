"""The student: hashed TF-IDF features and a linear SVM, calibrated, saved without pickle.

Feature hashing (word 1-2 grams and character 3-5 grams) means there is no vocabulary to store or
drift out of date, and the saved model is a single ``.npz`` of numbers: no pickle, so loading a model
can't run code. A linear SVM trains in about a second on a few thousand messages (logistic regression
was within a point of accuracy and 30x slower). Its scores become probabilities through a softmax
with a temperature fitted on held-out teacher labels, so the confidence means what it says, which the
cascade relies on.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.svm import LinearSVC

from .data import labels as all_labels

N_FEATURES = 2**15  # per analyzer


def _vectorizers() -> tuple[HashingVectorizer, HashingVectorizer]:
    common = {"n_features": N_FEATURES, "alternate_sign": False, "norm": None, "lowercase": True}
    words = HashingVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", **common)
    chars = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common)
    return words, chars


def featurize(texts: list[str], idf: np.ndarray) -> sparse.csr_matrix:
    words, chars = _vectorizers()
    counts = sparse.hstack([words.transform(texts), chars.transform(texts)]).tocsr()
    counts.data = 1.0 + np.log(counts.data)  # sublinear term frequency
    x = counts.multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sparse.diags(1.0 / np.maximum(norms, 1e-12)) @ x


def fit_idf(texts: list[str]) -> np.ndarray:
    words, chars = _vectorizers()
    counts = sparse.hstack([words.transform(texts), chars.transform(texts)]).tocsr()
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    return (np.log((1 + len(texts)) / (1 + df)) + 1.0).astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = softmax(logits / t)
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


@dataclass
class Student:
    idf: np.ndarray
    coef: np.ndarray  # (n_labels, n_features)
    intercept: np.ndarray
    temperature: float = 1.0

    def logits(self, texts: list[str]) -> np.ndarray:
        return np.asarray(featurize(texts, self.idf) @ self.coef.T) + self.intercept

    def proba(self, texts: list[str]) -> np.ndarray:
        return softmax(self.logits(texts) / self.temperature)

    def predict(self, texts: list[str]) -> tuple[list[str], np.ndarray]:
        p = self.proba(texts)
        names = all_labels()
        return [names[i] for i in p.argmax(axis=1)], p.max(axis=1)

    def known(self) -> set[str]:
        """Intents the student was trained on (the others have all-zero weights)."""
        names = all_labels()
        return {names[i] for i in np.flatnonzero(np.abs(self.coef).sum(axis=1) > 0)}

    def calibrate(self, texts: list[str], labels: list[str]) -> float:
        names = all_labels()
        y = np.array([names.index(lab) for lab in labels])
        self.temperature = fit_temperature(self.logits(texts), y)
        return self.temperature

    def save(self, path: Path) -> None:
        coef = self.coef.astype(np.float16)
        np.savez_compressed(
            path,
            idf=self.idf.astype(np.float16),
            coef=coef,
            intercept=self.intercept,
            temperature=self.temperature,
            labels=np.array(all_labels()),
        )

    @classmethod
    def load(cls, path: Path) -> Student:
        d = np.load(path, allow_pickle=False)
        if tuple(str(x) for x in d["labels"]) != all_labels():
            raise ValueError("model was trained with different labels")
        return cls(d["idf"].astype(np.float32), d["coef"].astype(np.float32), d["intercept"], float(d["temperature"]))


def train(texts: list[str], labels: list[str], c: float = 0.5) -> Student:
    names = all_labels()
    idf = fit_idf(texts)
    x = featurize(texts, idf)
    y = np.array([names.index(lab) for lab in labels])
    present = np.unique(y)
    coef = np.zeros((len(names), x.shape[1]), dtype=np.float32)
    # Intents the student has never seen get a score it can't win with, so it never predicts them.
    intercept = np.full(len(names), -10.0)
    if len(present) == 1:
        intercept[present[0]] = 0.0
        return Student(idf=idf, coef=coef, intercept=intercept)
    clf = LinearSVC(C=c, random_state=0)
    clf.fit(x, y)
    if len(present) == 2:  # binary case: sklearn stores one row
        coef[present[1]], intercept[present[1]] = clf.coef_[0], clf.intercept_[0]
        coef[present[0]], intercept[present[0]] = -clf.coef_[0], -clf.intercept_[0]
    else:
        coef[clf.classes_] = clf.coef_
        intercept[clf.classes_] = clf.intercept_
    return Student(idf=idf, coef=coef, intercept=intercept)
