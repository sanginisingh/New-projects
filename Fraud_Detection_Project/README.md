# Credit Card Fraud Detection: Handling Imbalanced Data

## Overview
This project focuses on identifying fraudulent credit card transactions using Machine Learning[cite: 1]. The primary challenge addressed in this notebook is the extreme class imbalance present in the dataset[cite: 1]. Various data resampling techniques and algorithm-level adjustments are explored to improve the model's ability to detect the minority class (fraud) without overwhelmingly sacrificing overall precision[cite: 1].

## Dataset
The dataset used is `creditcard.csv`[cite: 1]. 
* **Features:** It includes numerical principal components (`V1` to `V28`), and the transaction `Amount`[cite: 1]. The `Time` column is dropped during preprocessing[cite: 1].
* **Target:** The `Class` column indicates whether a transaction is normal (`0`) or fraudulent (`1`)[cite: 1]. 
* **Imbalance:** The dataset is highly imbalanced, containing 284,315 legitimate transactions and only 492 fraudulent transactions (0.173% of the dataset)[cite: 1]. 

## Dependencies
To run this notebook, the following Python libraries are required[cite: 1]:
* `numpy`
* `pandas`
* `matplotlib`
* `seaborn`
* `scikit-learn`
* `imbalanced-learn`

## Workflow & Methodology
1. **Data Preprocessing:**
   * The `Time` column is removed[cite: 1].
   * The feature variables (`X`) are separated from the target (`y`) and normalized using `StandardScaler` to ensure all features contribute equally to the model[cite: 1].
   * The data is split into training and testing sets with an 80-20 ratio[cite: 1].

2. **Handling Data Imbalance:**
   Several approaches are implemented to tackle the highly imbalanced nature of the dataset[cite: 1]:
   * **Hybrid Sampling (Undersampling + Oversampling):** To prevent huge data loss from pure undersampling and severe overfitting from pure oversampling, the majority class is first randomly undersampled to 10,000 entries, and the minority class is then oversampled to match 10,000 entries[cite: 1].
   * **SMOTE (Synthetic Minority Over-sampling Technique):** Applied to generate synthetic examples for the minority class, perfectly balancing the training set at 227,451 samples per class[cite: 1].
   * **Balanced Random Forest:** An ensemble method that downsamples the majority class in each bootstrap sample to balance it with the minority class[cite: 1].
   * **Cost-Sensitive Random Forest:** A standard Random Forest classifier utilizing the `class_weight='balanced'` parameter to automatically adjust weights inversely proportional to class frequencies[cite: 1].

3. **Model Evaluation:**
   Models are evaluated on the test set using a variety of metrics specifically suited for imbalanced datasets[cite: 1]:
   * **Minority Recall & Precision**[cite: 1]
   * **Minority F1-Score**[cite: 1]
   * **ROC-AUC (Receiver Operating Characteristic - Area Under Curve)**[cite: 1]
   * **PR-AUC (Precision-Recall Area Under Curve)**[cite: 1]
   * Visualizations include ROC Curves and Confusion Matrices for each approach[cite: 1].

## Results Comparison
Based on the experiments, the models perform as follows[cite: 1]:

| Method | Minority Recall | Minority Precision | Minority F1 | ROC_AUC | PR_AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UnderSampling and OverSampling** | 0.867 | 0.658 | 0.748 | 0.981 | 0.790 |
| **SMOTE** | 0.846 | 0.892 | 0.869 | 0.991 | 0.884 |
| **Balanced RF** | 0.918 | 0.159 | 0.271 | 0.979 | 0.762 |
| **Cost-Sensitive** | 0.765 | 0.986 | 0.862 | 0.952 | 0.879 |
| **Baseline (No Sampling)** | 0.765 | 0.974 | 0.857 | 0.952 | 0.861 |

*Note: While Balanced Random Forest achieves the highest recall for frauds, it suffers from poor precision. SMOTE provides the most balanced trade-off (highest F1-score and PR-AUC).*
