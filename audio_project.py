"""Audio spectrogram classification and unsupervised clustering.

Expected layout:
audio/data/barbie/*.wav (or supported audio files)
audio/data/puppy/*.wav

The true labels are used for supervised classification and for evaluating clusters.
They are NOT passed to KMeans, DBSCAN, or AgglomerativeClustering.
"""
from pathlib import Path
import warnings
import numpy as np
import matplotlib.pyplot as plt
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import accuracy_score, f1_score, classification_report, adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix

BASE = Path(__file__).parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

def extract_features(path, sr=22050, n_mels=64):
    y, sr = librosa.load(path, sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("Audio file is empty")
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # Fixed-length summary: mean and standard deviation for each mel band.
    return np.concatenate([log_mel.mean(axis=1), log_mel.std(axis=1)])

def cluster_accuracy(y_true, cluster_labels):
    """Best one-to-one label mapping; DBSCAN noise (-1) is retained as a cluster."""
    true_values = np.unique(y_true)
    pred_values = np.unique(cluster_labels)
    matrix = confusion_matrix(y_true, cluster_labels, labels=true_values)
    # Build rectangular contingency matrix for arbitrary cluster IDs.
    contingency = np.zeros((len(true_values), len(pred_values)), dtype=int)
    for i, true_label in enumerate(true_values):
        for j, pred_label in enumerate(pred_values):
            contingency[i, j] = np.sum((y_true == true_label) & (cluster_labels == pred_label))
    rows, cols = linear_sum_assignment(-contingency)
    return contingency[rows, cols].sum() / len(y_true)

def main():
    paths, labels = [], []
    for label in ("barbie", "puppy"):
        folder = DATA / label
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                paths.append(p)
                labels.append(label)
    if len(paths) < 4 or len(set(labels)) < 2:
        raise SystemExit(
            "Add at least a few audio files for BOTH classes in "
            "audio/data/barbie/ and audio/data/puppy/, then run again."
        )

    features = []
    kept_labels = []
    for p, label in zip(paths, labels):
        try:
            features.append(extract_features(p))
            kept_labels.append(label)
        except Exception as exc:
            warnings.warn(f"Skipping {p.name}: {exc}")
    X = np.asarray(features)
    encoder = LabelEncoder()
    y = encoder.fit_transform(kept_labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    classifier = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3,
        min_samples_split=2, min_samples_leaf=1, subsample=1.0,
        random_state=42
    )
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)
    print("Classes:", list(encoder.classes_))
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Weighted F1:", round(f1_score(y_test, predictions, average="weighted"), 4))
    print(classification_report(y_test, predictions, target_names=encoder.classes_))

    # Unsupervised clustering: only feature vectors are passed to each algorithm.
    X_scaled = StandardScaler().fit_transform(X)
    clusterers = {
        "KMeans": KMeans(n_clusters=2, random_state=42, n_init=10),
        "DBSCAN": DBSCAN(eps=1.5, min_samples=2),
        "Agglomerative": AgglomerativeClustering(n_clusters=2, linkage="ward"),
    }
    with open(OUT / "clustering_metrics.txt", "w", encoding="utf-8") as f:
        for name, clusterer in clusterers.items():
            cluster_ids = clusterer.fit_predict(X_scaled)
            acc = cluster_accuracy(y, cluster_ids)
            ari = adjusted_rand_score(y, cluster_ids)
            nmi = normalized_mutual_info_score(y, cluster_ids)
            line = (f"{name}: mapped accuracy={acc:.4f}, ARI={ari:.4f}, "
                    f"NMI={nmi:.4f}, clusters={np.unique(cluster_ids).tolist()}")
            print(line)
            f.write(line + "\n")

    print(f"Results saved in {OUT.resolve()}")

if __name__ == "__main__":
    main()
