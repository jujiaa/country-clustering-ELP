"""Prediction-compatible KMedoids class for this project's saved artifact.

The original estimator was trained with scikit-learn-extra. This module keeps
the same pickle import path and implements the inference method used by app.py.
"""
import numpy as np
from sklearn.metrics import pairwise_distances


class KMedoids:
    def predict(self, X):
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Model K-Medoids belum memiliki cluster_centers_.")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("Input prediksi harus berupa array dua dimensi.")
        if X.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError(
                f"Jumlah fitur input ({X.shape[1]}) tidak sesuai dengan model "
                f"({self.cluster_centers_.shape[1]})."
            )
        distances = pairwise_distances(
            X, Y=self.cluster_centers_, metric=getattr(self, "metric", "euclidean")
        )
        return np.argmin(distances, axis=1)
