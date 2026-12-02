"""MNIST-style digits classification and 2-D dimensionality reduction.

This uses scikit-learn's built-in 8x8 handwritten digits dataset (64 features).
It is the small `load_digits` dataset used by the linked Python-course example,
not the 28x28, 70,000-image MNIST dataset.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # MLP = feed-forward artificial neural network trained by backpropagation.
    accuracies = []
    for seed in range(30):
        model = MLPClassifier(
            hidden_layer_sizes=(50,), activation="relu", solver="adam",
            alpha=0.0001, batch_size="auto", learning_rate="constant",
            learning_rate_init=0.001, max_iter=500, random_state=seed,
            early_stopping=True
        )
        model.fit(X_train_s, y_train)
        accuracies.append(accuracy_score(y_test, model.predict(X_test_s)))

    print("Accuracy scores (30 runs):", np.round(accuracies, 4))
    print(f"Average accuracy: {np.mean(accuracies):.4f}")
    print(f"Standard deviation: {np.std(accuracies):.4f}")

    # Unsupervised methods: labels are used only to color the finished plots.
    methods = {
        "PCA": PCA(n_components=2, random_state=42),
        "t-SNE": TSNE(n_components=2, random_state=42, perplexity=30,
                      init="pca", learning_rate="auto"),
        "Isomap": Isomap(n_components=2, n_neighbors=10),
        "LLE": LocallyLinearEmbedding(n_components=2, n_neighbors=10,
                                      method="standard", random_state=42),
    }
    for name, reducer in methods.items():
        embedding = reducer.fit_transform(X)
        fig, ax = plt.subplots(figsize=(9, 7))
        scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=y,
                             cmap="tab10", s=13, alpha=0.8)
        ax.set_title(f"Digits projected to 2-D using {name}")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        fig.colorbar(scatter, ax=ax, ticks=range(10), label="Digit label")
        fig.tight_layout()
        fig.savefig(OUT / f"digits_{name.lower().replace('-', '')}.png", dpi=160)
        plt.close(fig)

    print(f"Saved four 2-D plots to: {OUT.resolve()}")

if __name__ == "__main__":
    main()
