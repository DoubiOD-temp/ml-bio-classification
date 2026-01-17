# ML Project - Biological Data Binary Classification

## Project Overview

This project focuses on training a machine learning model to classify biological samples (binary classification) based on 16 numerical features. The goal was to maximize accuracy and generalization performance using strictly the techniques and models covered in the "Machine Learning" course (Prof. Di Camillo/Prof. Vandin).

## Submission File

**`Ondrej_Dobis_2171426.ipynb`**
This is the main submission file. It contains the fully reproducible pipeline that achieves the best reliable performance (~92% CV Accuracy) using allowed methodologies.

### Methodology

To push accuracy and precision to the maximum within constraints, the following optimizations were applied:

1.  **Feature Engineering**:
    - Extensive generation of new features including Polynomials (degree 3), Logarithmic/Sqrt/Exponential transformations to handle skewness.
    - Row-wise statistics (mean, std, skew) to capture sample-level properties.
    - Pairwise interactions: Differences, Products, and Ratios between features.

2.  **Feature Selection**:
    - A multi-stage filter to remove noise without losing information:
      - **Variance Threshold** (0.02) to drop constant features.
      - **Correlation Filter** (>0.92) to reduce multicollinearity.
      - **Mutual Information** ranking to keep top 75% informative features.
      - **L1 (Lasso) Selection** using a sparse Logistic Regression to pinpoint the final ~105 highly predictive features.

3.  **Model Optimization**:
    - The final chosen model is a **Support Vector Machine (SVM)** with an **RBF kernel**.
    - Hyperparameters (`C=50`, `gamma=0.0005`) were fine-tuned via Grid Search to balance the bias-variance trade-off perfectly.
    - Generalization gap is monitored (typically < 3.5%) to ensure no overfitting.

## Limitations & Constraints

The project rules strictly restricted the use of models to those "seen during the course".

- **Restricted Models**: More advanced techniques like Gradient Boosting (XGBoost, LightGBM, CatBoost), complex Stacking Ensembles, or Deep Learning architectures were either not allowed or deemed outside the scope of "standard" course models.
- **Impact**: While the SVM solution is robust, it cannot leverage the sequential error correction of Boosting or the diversity of huge ensembles, capping the performance around the 92-93% mark for this dataset.

## How to Run

1. Ensure the environment is set up (see `environment.yaml`).
2. Run `Ondrej_Dobis_2171426.ipynb` for the official project solution.
