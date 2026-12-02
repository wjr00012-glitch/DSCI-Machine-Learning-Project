# Video recording outline

## Before recording
- Run each script and keep the terminal output visible.
- Open the source code and saved plots.
- Replace the bracketed notes below with your actual results. Do not guess.

## MNIST
- Complications: [describe any real installation/version/runtime issue and how you fixed it].
- Method: MLPClassifier, a feed-forward neural network trained using backpropagation.
- Parameters in this script:
  - `hidden_layer_sizes=(50,)`: one hidden layer with 50 neurons.
  - `activation='relu'`: ReLU activation in hidden layers.
  - `solver='adam'`: Adam optimizer.
  - `alpha=0.0001`: L2 regularization strength.
  - `batch_size='auto'`: batch size chosen automatically.
  - `learning_rate='constant'`: fixed learning-rate schedule.
  - `learning_rate_init=0.001`: initial learning rate.
  - `max_iter=500`: maximum training iterations.
  - `random_state`: controls random initialization/splitting behavior for repeatability.
  - `early_stopping=True`: reserves validation data and stops when validation score stops improving.
- Average of 30 accuracy scores: [read from terminal].
- Dimensionality reduction: PCA (linear variance-preserving projection), t-SNE (local-neighborhood visualization),
  Isomap (geodesic-distance manifold learning), and LLE (local linear reconstruction).
- Parameters: explain `n_components=2`, random seeds, `perplexity=30` for t-SNE, and `n_neighbors=10`
  for Isomap/LLE. Mention that the labels only color the points; they are not inputs to these reducers.
- Compare actual plots: [describe overlap/separation, clusters, and distortions you observe].

## Audio
- Data organization: audio files placed in `audio/data/barbie/` and `audio/data/puppy/`.
- Features: librosa loads audio, computes a mel spectrogram, converts power to dB, then summarizes
  each mel band by its mean and standard deviation.
- Classifier: GradientBoostingClassifier; explain `n_estimators`, `learning_rate`, `max_depth`,
  `min_samples_split`, `min_samples_leaf`, `subsample`, and `random_state`.
- `melspectrogram`: explain audio waveform `y`, sample rate `sr`, and number of mel bands `n_mels`.
- `LabelEncoder.fit_transform`: learns a mapping from class names to integer labels and applies it.
- Improvements: more labeled examples, stratified cross-validation, hyperparameter tuning, richer features,
  balanced classes, noise reduction, and a held-out test set.
- Clustering: KMeans (`n_clusters`, `n_init`, `random_state`), DBSCAN (`eps`, `min_samples`),
  Agglomerative (`n_clusters`, `linkage`). Compare mapped accuracy plus ARI/NMI. Explain DBSCAN noise label -1.

## Neurophysiology
- Data: MEG/EEG recordings are time-series electrical/magnetic measurements associated with brain activity.
- Overview workflow: load raw data, inspect channels/sampling rate, find events, epoch around events,
  baseline-correct, average epochs into evoked responses.
- STRF: explain stimulus features over time and their relationship to neural response; identify the regression
  method actually used in the tutorial and describe its implementation after running the official notebook.
- Complications: [describe actual download, memory, dependency, or API issues and solutions].
- Concepts: signal processing, filtering, feature extraction, dimensionality, supervised prediction/regression,
  model evaluation, and reproducibility where applicable.
