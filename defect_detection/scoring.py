"""kNN anomaly scoring: the mean distance to the k nearest normal (good) training embeddings."""
import numpy as np

N_NEIGHBORS = 5
STD_FACTOR = 2.0   # notebook: threshold = mean + 2 * std of the test scores


def fit_knn(train_embeddings: np.ndarray, n_neighbors: int = N_NEIGHBORS):
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=n_neighbors).fit(train_embeddings)


def anomaly_scores(knn, embeddings: np.ndarray) -> np.ndarray:
    """Higher = further from every normal sample = more likely defective."""
    distances, _ = knn.kneighbors(embeddings)
    return distances.mean(axis=1)


def threshold(scores: np.ndarray, std_factor: float = STD_FACTOR) -> float:
    return float(scores.mean() + std_factor * scores.std())


def predict(scores: np.ndarray, limit: float) -> np.ndarray:
    """1 = anomaly (defective), 0 = normal."""
    return (scores > limit).astype(int)
