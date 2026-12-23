# ThreatVector
Detects network connections that look unlike normal traffic.

## Method
Preprocessing, standardization, PCA (95% variance),
K-Means on normal traffic, and Euclidean distance scoring.

## Results (test set, threshold 95)
Recall 76.6%, precision 92.6%, F1 0.838, false alarm rate 7.5%.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Dataset
UNSW-NB15. The MIT license applies to the code only.
Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set
for network intrusion detection systems. MilCIS, IEEE.
