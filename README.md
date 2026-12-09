<div align="center">

# 🫧 Clustering Algorithms & Embeddings

**Classic clustering algorithms, time-series anomaly detection and clustering, clustering of text and images with deep-learning embeddings, dimensionality reduction, and audio feature extraction**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Meta ImageBind](https://img.shields.io/badge/Meta_ImageBind-0467DF?style=flat-square&logo=meta&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-4B8BBE?style=flat-square)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

</div>

---

## 📊 At a glance

| Folder | Notebooks | Highlights |
|---|---|---|
| [**classic-algorithms**](classic-algorithms) | K-Means, hierarchical, Gaussian mixtures, DBSCAN | Silhouette 0.74 (DBSCAN) and 0.68 (hierarchical); GMM with AIC/BIC model selection |
| [**time-series**](time-series) | Anomaly detection, clustering with DTW | Six anomaly-detection methods compared; four distance measures for clustering |
| [**embeddings**](embeddings) | Document clustering, image clustering | Sentence-Transformers for news articles, Meta's **ImageBind** for images |
| [**audio-features**](audio-features) | Audio feature extraction | MFCC, chroma, mel spectrogram, CQT and beat tracking with librosa |
| [**dimensionality-reduction**](dimensionality-reduction) | 10 techniques on images and tabular data, plus Databricks | PCA variants, Kernel PCA, Factor Analysis, MDS, Isomap, LLE, t-SNE, UMAP and an autoencoder |

---

## 🔵 Classic clustering algorithms

Folder: [`classic-algorithms`](classic-algorithms)

| Notebook | Data | What it shows | Colab |
|---|---|---|---|
| [K-Means](<classic-algorithms/a)_K_Means_clustering.ipynb>) | Iris | Clustering flower measurements, with scatter plots of the clusters | [Open](https://colab.research.google.com/drive/1Qi33kjJeBUFpLB74HxGauWXmSMM_VwWA?usp=sharing) |
| [Hierarchical](<classic-algorithms/b)_Hierarchical_Clustering.ipynb>) | Synthetic blobs | Agglomerative clustering and a dendrogram; silhouette **0.68** | [Open](https://colab.research.google.com/drive/1XyqWNIs9wKfqSuBnY-aO6T4tmEp1A774?usp=sharing) |
| [Gaussian mixtures](<classic-algorithms/c)_Gaussian_Mixtures.ipynb>) | Synthetic blobs, handwritten digits | GMM vs. K-Means, soft (probabilistic) assignments, AIC/BIC to pick the number of components, generating new samples | [Open](https://colab.research.google.com/drive/1S1AU0i-Wm_aWgtc4B-bqHIALjsO5Adl3?usp=sharing) |
| [DBSCAN](<classic-algorithms/d)_DB_Scan_Clustering.ipynb>) | Synthetic blobs | Density-based clustering that also marks noise points; silhouette **0.74** | [Open](https://colab.research.google.com/drive/1iQtXSurdZsf5VY1VevzEii3_ni39BKsr?usp=sharing) |

<div align="center">
<img src="images/gmm-ellipses.png" alt="Gaussian mixture components with ellipses" width="45%">
<br><sub>Gaussian mixture model: each ellipse is one learned component</sub>
</div>

## ⏱️ Time series

Folder: [`time-series`](time-series)

| Notebook | What it does | Colab |
|---|---|---|
| [Anomaly detection](<time-series/e)_Anomaly_Detection_Time_Series.ipynb>) | Finds unusual points in a Google Trends series with six methods: z-score, rolling statistics, STL decomposition, a decision tree (CART), Isolation Forest and ARIMA forecast errors | [Open](https://colab.research.google.com/drive/15BpRw58MXgYcp7d_-hiOc6sNyHRfr5jv?usp=sharing) |
| [Clustering with DTW](<time-series/f)_Timeseries_Clustering_DTW.ipynb>) | Clusters sensor time series with K-Means and hierarchical clustering, comparing four distance measures: Euclidean, **dynamic time warping (DTW)**, RMSE and longest common subsequence | [Open](https://colab.research.google.com/drive/1LJ6ldKN3z5PP8oyIbsF9m9b0souJNmmp?usp=sharing) |

<div align="center">
<img src="images/timeseries-anomalies-arima.png" alt="Anomalies flagged by ARIMA forecasting" width="70%">
<br><sub>ARIMA forecasting: points far from the forecast are flagged as anomalies</sub>
</div>

## 🧠 Clustering with embeddings

Folder: [`embeddings`](embeddings)

| Notebook | Data | Model | Colab |
|---|---|---|---|
| [Document clustering](<embeddings/g)_Document_Clustering.ipynb>) | 1,000 AG News articles | **Sentence-Transformers** (`all-MiniLM-L6-v2`) embeddings → K-Means (5 clusters) → UMAP | [Open](https://colab.research.google.com/drive/1AIwdRn9xQT83SyB-6WF_vMCjYWUQ-pmq?usp=sharing) |
| [Image clustering](<embeddings/h)_Clustering_With_Images_using_ImageBind_LLM_Embeddings.ipynb>) | 100 CIFAR-10 images | Meta's **ImageBind** embeddings → K-Means → t-SNE, plus similar-image search | [Open](https://colab.research.google.com/drive/1YMJGmWgdGC-ginqFMLPIvILhFn4Zw_vQ?usp=sharing) |

<div align="center">
<img src="images/document-clusters-umap.png" alt="Document clusters in UMAP space" width="55%">
<br><sub>News articles grouped by meaning, shown in 2D with UMAP</sub>
</div>

<br>

<div align="center">
<img src="images/imagebind-similar-images.png" alt="ImageBind similar-image search" width="85%">
<br><sub>Similar-image search with ImageBind (neighbour 1 is the query itself). It finds related images, such as another horse or a car and truck for the fire truck, but tiny 32×32 CIFAR images also produce mismatches.</sub>
</div>

## 🔊 Audio features

Folder: [`audio-features`](audio-features) · [Open in Colab](https://colab.research.google.com/drive/1TfqYgNhH2Qtx_LD6gqoZiNIc6CIfi6nx?usp=sharing)

[Audio feature extraction](<audio-features/i)_Audio_Feature_Extraction_Librosa.ipynb>) with **librosa** on a NASA Kepler star sonification: waveform, STFT and mel spectrograms, MFCCs, chroma features, the constant-Q transform and beat tracking (16 charts). These are the features typically used as input for clustering or classifying audio.

## 📉 Dimensionality reduction

Folder: [`dimensionality-reduction`](dimensionality-reduction)

Reduces high-dimensional data to 2D with **10 techniques** and compares the resulting embeddings, which is also how the clusters above are visualized.

| Notebook | Data | Techniques | Link |
|---|---|---|---|
| [Image dataset](dimensionality-reduction/Dimensionality_Reduction_Image_Dataset.ipynb) | MNIST handwritten digits | Randomized and incremental PCA, Kernel PCA, Factor Analysis, MDS, Isomap, LLE, t-SNE, UMAP, autoencoder | [Colab](https://colab.research.google.com/drive/1sMWc3gm-R1w5v5KvyXJ4LWdrbzhQ0Tjj?usp=sharing) |
| [Tabular dataset](dimensionality-reduction/Dimensionality_Reduction_Tabular_Dataset.ipynb) | Iris | PCA variants, Kernel PCA, MDS, Isomap, t-SNE, UMAP, autoencoder | [Colab](https://colab.research.google.com/drive/1OC4biGAEOu8C-m0v2o-ehIgOxzn7Okq-?usp=sharing) |
| [Databricks](dimensionality-reduction/Dimensionality_Reduction_Using_DataBricks.ipynb) | Iris | PCA on the Databricks platform | [Databricks](https://databricks-prod-cloudfront.cloud.databricks.com/public/4027ec902e239c93eaaa8714f173bcfc/501331277309159/1548989626704335/8250881925549742/latest.html) |

> The image and tabular notebooks use interactive **Plotly** charts, which GitHub doesn't display. Open them in Colab to see the plots.

### Choosing a technique: quick reference

A general guide to how these techniques compare, based on how each method works (not measured in these notebooks):

| Technique | Speed | Keeps global structure | Keeps local structure | Best for |
|---|---|---|---|---|
| Randomized PCA | Fast | ✅ Strong | ➖ Weak | Large tabular data, quick variance-based reduction |
| Incremental PCA | Fast | ✅ Strong | ➖ Weak | Data too large to fit in memory |
| Factor Analysis | Fast | ✅ Strong | ➖ Weak | Finding latent factors in tabular data |
| Kernel PCA | Moderate | 🟡 Good | 🟡 Good | Non-linear patterns in medium-sized data |
| MDS | Slow | ✅ Strong | ➖ Weak | Small data where distances matter |
| Isomap | Moderate | ✅ Strong | 🟡 Moderate | Data lying on a curved surface (manifold) |
| LLE | Slow | ➖ Weak | ✅ Strong | Small data with local non-linear structure |
| t-SNE | Slow | ➖ Weak | ✅ Strong | Visualizing clusters |
| UMAP | Fast | 🟡 Good | ✅ Strong | Visualizing large datasets |
| Autoencoder | Moderate | ✅ Strong | ✅ Strong | Non-linear feature learning and reconstruction |

---

## ▶️ Running the notebooks

Open a notebook in Google Colab and run all cells. A GPU runtime is recommended for the ImageBind notebook. The K-Means, time-series and audio notebooks read data files (Iris, Google Trends, sensor series, an MP3) that need to be uploaded to Colab first.
