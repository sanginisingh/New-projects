# Building Energy Performance Prediction

This repository contains a Jupyter Notebook designed to analyze and predict the Energy Use Intensity (EUI) of commercial buildings[cite: 1]. 

## Dataset
The project processes a dataset named `Listing of Building Energy Performance Data for Commercial Buildings.csv`[cite: 1]. The dataset contains various building attributes, including building name, address, type, green mark status, size, gross floor area, and historical energy use intensity for the years 2017 and 2018[cite: 1].

## Prerequisites
To run the code in this notebook, you will need the following Python libraries installed[cite: 1]:
* `pandas`[cite: 1]
* `numpy`[cite: 1]
* `scikit-learn`[cite: 1]
* `xgboost`[cite: 1]

## Project Workflow

The notebook progresses through several key stages of a machine learning pipeline:

### 1. Data Cleaning
* The dataset is loaded and initially inspected for missing values[cite: 1].
* Rows with missing data in crucial columns (`buildingsize`, `grossfloorarea`, `2017energyuseintensity`, and `2018energyusintensity`) are dropped from the dataframe[cite: 1].

### 2. Feature Engineering
* New categorical columns, `EUI(Year1)` and `EUI(Year2)`, are generated to classify the energy intensity[cite: 1]. Values greater than or equal to 200 are labeled as "High", while values below 200 are labeled as "Low"[cite: 1].
* The `grossfloorarea` feature is cleaned by removing commas and converted into a numeric data type[cite: 1].

### 3. Data Preprocessing
* The independent variables (`X`) are selected: `buildingsize`, `2017energyuseintensity`, `greenmarkstatus`, and `grossfloorarea`[cite: 1].
* The dependent target variable (`y`) is set to `EUI(Year2)`[cite: 1].
* Categorical features and the target variable are encoded into numerical values using `LabelEncoder`[cite: 1].
* The dataset is split into training (70%) and testing (30%) subsets[cite: 1].

### 4. Model Training and Evaluation
The notebook trains and evaluates multiple classification algorithms to predict if a building will have a High or Low EUI[cite: 1]. The models tested include:
* **Decision Tree Classifier:** Configured with entropy criteria and a max depth of 5[cite: 1].
* **XGBoost Classifier:** Trained initially with default settings, and then further optimized using `GridSearchCV` to find the best hyperparameters (evaluating `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, and `learning_rate`)[cite: 1].
* **Random Forest Classifier:** Evaluated to achieve an F1-score of approximately 0.94[cite: 1].
* **Extra Trees Classifier:** Evaluated to achieve an F1-score of approximately 0.93[cite: 1].

All models are assessed using accuracy scores and comprehensive classification reports (precision, recall, and f1-score), generally demonstrating predictive accuracy above 91%[cite: 1].
