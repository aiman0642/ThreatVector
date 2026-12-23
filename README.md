# ThreatVector

Network attack detection on the UNSW-NB15 dataset: finds connections
that look unlike normal traffic.

**Live results page:** https://threatvector.vercel.app

## Method
1. Preprocessing: log scaling and one-hot encoding
2. Standardization
3. Covariance matrix, eigenvalues and eigenvectors
4. PCA, keeping 95% of the variance (31 components)
5. K-Means with 64 clusters, fitted on normal training traffic
6. Euclidean distance to the nearest cluster as the anomaly score

## Results (test set, threshold 95)
| Metric | Value |
|---|---|
| Recall | 76.6% |
| Precision | 92.6% |
| F1 score | 0.838 |
| False alarm rate | 7.5% |
| ROC AUC | 0.914 |

The number of clusters was chosen using a split of the training data,
although test scores were also seen during that comparison.

## Files
- `analysis.py`: preprocessing, mathematics and detection
- `save_results.py`: runs the analysis and saves `results.pkl`
- `app.py`: interactive Streamlit dashboard
- `web/index.html`: static results page hosted on Vercel

## Run the dashboard locally
    pip install -r requirements.txt
    streamlit run app.py

To regenerate the results, add the UNSW-NB15 training and testing CSV
files to this folder and run `python save_results.py`.

## Dataset
UNSW-NB15. The MIT license applies to the code only.
Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set
for network intrusion detection systems. MilCIS, IEEE.
