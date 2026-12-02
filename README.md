Explainable Attack Detection in 5G Networks (UNSW-NB15)

Binary classification of network traffic as normal or attack, using gradient-boosted trees (XGBoost) and a neural network (MLP), with model explanations produced via SHAP and LightSHAP.

ROC curve of the tuned XGBoost model
_________________________________________________________________________________________________________
Overview

Intrusion detection systems in 5G/6G environments must flag malicious traffic reliably and, ideally, explain why a connection was flagged. This project builds and compares two models on the UNSW-NB15 benchmark and uses explainability methods to inspect which traffic features drive their predictions.

-Task: binary classification (0 = normal, 1 = attack)

-Models: XGBoost and a Multilayer Perceptron (scikit-learn MLPClassifier)

-Tuning: Optuna, with 10-fold stratified cross-validation

-Explainability: TreeSHAP (XGBoost), KernelSHAP (MLP), LightSHAP comparison

-Stack: Python, pandas, scikit-learn, XGBoost, Optuna, SHAP, Jupyter

_________________________________________________________________________________________________________
Dataset

UNSW-NB15 (official training and testing partitions, included in dataset/).

   Item	                        Detail
Training set	        | 175,341 records, 45 columns

Target	              | label (0 = normal, 1 = attack)

Dropped columns	     | id (identifier), attack_cat (not needed for binary classification)

Categorical features	  | proto, service, state (one-hot encoded; 194 features after encoding)


_________________________________________________________________________________________________________
Methodology
1. Preprocessing: drop non-informative columns, one-hot encode categorical features, align train/test columns, and scale all features to [0, 1] with Min-Max scaling.
2. XGBoost: XGBClassifier (binary:logistic). Optuna tunes learning_rate, max_depth, gamma and n_estimators, optimising accuracy under 10-fold stratified cross-validation (10 trials).
3. MLP: Optuna tunes the number of hidden layers (1–3), units per layer, activation (relu/tanh), alpha (L2 regularisation) and the initial learning rate, with the same 10-fold protocol (5 trials).
4. Evaluation: accuracy, precision, recall, F1 and ROC AUC on the official held-out test set, plus ROC curves and confusion matrices for both models.
5. Explainability: SHAP summary (beeswarm) and related plots for both models, and a LightSHAP comparison.

_________________________________________________________________________________________________________
Results (held-out test set)

   Model	   --------------           Accuracy	     ----      Precision	   ----      Recall	 ----     F1	 ----        ROC AUC

XGBoost (tuned)	----   87.55%	    ----        0.8242	 ----        0.9837	----      0.8969	----   0.9838

MLP (tuned)	   ---------      86.09%	  ----          0.8083	   ----      0.9797	  ----    0.8858	----   0.9792

_________________________________________________________________________________________________________
Best hyperparameters found:

-XGBoost: learning_rate≈0.194, max_depth=7, gamma≈0.496, n_estimators=111 (CV accuracy 0.9593)

-MLP: 3 hidden layers (86 / 37 / 27 units), tanh, alpha≈2.3e-5, learning_rate_init≈3.1e-4 (CV accuracy 0.9461)

_________________________________________________________________________________________________________
Observations

-XGBoost outperforms the MLP on every metric, consistent with the common finding that tree ensembles are strong on tabular data.

-Both models reach very high recall (~0.98), which matters most for intrusion detection, where a missed attack is costlier than a false alarm. Precision is lower (~0.81–0.82), so false alarms remain the main weakness.

-Cross-validation accuracy (~0.95–0.96) is clearly higher than test accuracy (~0.86–0.88), which points to a distribution gap between the official training and testing partitions rather than overfitting to a single split.

-The MLP search used only 5 trials, so its result is a lower bound on what a longer search could achieve.

_________________________________________________________________________________________________________
Repository structure

.

├── 5G_PROJECT.ipynb # Full pipeline: preprocessing, tuning, evaluation, explainability

├── dataset/

│   ├── UNSW_NB15_training-set(in).csv

│   └── UNSW_NB15_testing-set(in).csv

├── roc_curve_tuned_xgboost.png

└── README.md

_________________________________________________________________________________________________________
Getting started

*Requirements: Python 3.10+*

*bash*
git clone https://github.com/konmag03/5g-6g-project.git
cd 5g-6g-project
pip install pandas numpy matplotlib scikit-learn xgboost optuna shap lightshap jupyter
jupyter notebook 5G_PROJECT.ipynb

*Run all cells in order. The notebook reads the data from the dataset/ folder:*

*python*
train_df = pd.read_csv('dataset/UNSW_NB15_training-set(in).csv')
test_df  = pd.read_csv('dataset/UNSW_NB15_testing-set(in).csv')

*Hyperparameter tuning with 10-fold cross-validation is compute-intensive; the 5-trial MLP search alone took about 9 minutes in the recorded run.*

_________________________________________________________________________________________________________
Metrics in an intrusion-detection context

-Recall: share of real attacks that were detected.

-Precision: share of raised alarms that were real attacks.

-F1-score: balance between precision and recall.

-ROC AUC: how well the model separates normal from malicious traffic across all thresholds.

_________________________________________________________________________________________________________
Possible extensions

-Longer Optuna searches and optimising F1 or recall instead of accuracy

-Decision-threshold tuning to trade recall against false alarms

-Multi-class classification on attack_cat

-Top-k feature selection guided by SHAP importance

_________________________________________________________________________________________________________
References

-Moustafa, N., & Slay, J. UNSW-NB15 dataset. Dataset page

-Optuna · SHAP

-Grinsztajn et al., Why do tree-based models still outperform deep learning on typical tabular data? arXiv:2207.08815
