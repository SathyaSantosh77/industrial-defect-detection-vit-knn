"""kNN anomaly scoring: the mean distance to the k nearest normal (good) training embeddings."""
import numpy as np

N_NEIGHBORS = 5
STD_FACTOR = 2.0   # notebook: threshold = mean + 2 * std of the test scores
TRAIN_STD_FACTOR = 1.0   # for training_threshold: one std above the typical good part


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


def training_threshold(knn, std_factor: float = TRAIN_STD_FACTOR) -> float:
    """A limit taken from the good parts alone, so it does not move with the images being checked.

    Each good part is scored against the other good parts (its own zero distance is left out); the limit is the
    mean + std_factor·std of those scores."""
    distances, _ = knn.kneighbors()      # no argument: the training points, each without itself
    return threshold(distances.mean(axis=1), std_factor)
