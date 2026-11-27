# Bank Marketing Classification

## Problem statement
Predict subscription to a term deposit using five classification algorithms.

## Dataset description
Source: https://archive.ics.uci.edu/dataset/222/bank+marketing

Cleaned instances: 45211; features: 16; target: y (yes=1, no=0).
Numerical features: age, balance, day_of_week, duration, campaign, pdays, previous.
Categorical features: job, marital, education, default, housing, loan, contact, month, poutcome.
Positive class proportion: 0.1170.
The dataset supports comparison of classifiers on mixed feature types and imbalanced labels. Duration is retained for retrospective prediction only.

## GitHub repository
https://github.com/Shraddhapixel/ML_Assignment

## Execution and preprocessing
Install requirements and run the notebook in BITS Virtual Lab. Unknown values are treated as missing, duplicates removed, and an 80:20 stratified split uses seed 42. Median and mode imputation, scaling and one-hot encoding are fitted only on training data.

## Models and configurations
- Logistic Regression: `{'C': 1.0, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': 0.0, 'max_iter': 2000, 'n_jobs': None, 'penalty': 'deprecated', 'random_state': 42, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}`
- Decision Tree: `{'ccp_alpha': 0.0, 'class_weight': None, 'criterion': 'gini', 'max_depth': 10, 'max_features': None, 'max_leaf_nodes': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'random_state': 42, 'splitter': 'best'}`
- KNN: `{'algorithm': 'auto', 'leaf_size': 30, 'metric': 'minkowski', 'metric_params': None, 'n_jobs': None, 'n_neighbors': 5, 'p': 2, 'weights': 'uniform'}`
- Naive Bayes: `{'priors': None, 'var_smoothing': 1e-09}`
- Random Forest: `{'bootstrap': True, 'ccp_alpha': 0.0, 'class_weight': None, 'criterion': 'gini', 'max_depth': None, 'max_features': 'sqrt', 'max_leaf_nodes': None, 'max_samples': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'n_estimators': 100, 'n_jobs': -1, 'oob_score': False, 'random_state': 42, 'verbose': 0, 'warm_start': False}`

## Evaluation results
| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.8991 | 0.9006 | 0.6347 | 0.3251 | 0.4300 | 0.4067 |
| Decision Tree | 0.8985 | 0.8331 | 0.6012 | 0.3932 | 0.4754 | 0.4336 |
| KNN | 0.8967 | 0.8183 | 0.6054 | 0.3365 | 0.4326 | 0.4008 |
| Naive Bayes | 0.8519 | 0.8021 | 0.3946 | 0.4972 | 0.4400 | 0.3591 |
| Random Forest | 0.9029 | 0.9194 | 0.6438 | 0.3809 | 0.4786 | 0.4470 |

![Metrics](results/metrics_visualization.png)

![Comparison](results/model_comparison.png)

## Observations
- Logistic Regression: accuracy 0.8991, AUC 0.9006, precision 0.6347, recall 0.3251, F1 0.4300, MCC 0.4067. Precision exceeds recall; positive predictions are more selective than complete.
- Decision Tree: accuracy 0.8985, AUC 0.8331, precision 0.6012, recall 0.3932, F1 0.4754, MCC 0.4336. Precision exceeds recall; positive predictions are more selective than complete.
- KNN: accuracy 0.8967, AUC 0.8183, precision 0.6054, recall 0.3365, F1 0.4326, MCC 0.4008. Precision exceeds recall; positive predictions are more selective than complete.
- Naive Bayes: accuracy 0.8519, AUC 0.8021, precision 0.3946, recall 0.4972, F1 0.4400, MCC 0.3591. Recall meets or exceeds precision; examine false positives alongside positive coverage.
- Random Forest: accuracy 0.9029, AUC 0.9194, precision 0.6438, recall 0.3809, F1 0.4786, MCC 0.4470. Precision exceeds recall; positive predictions are more selective than complete.

Overall winner by MCC: Random Forest (0.4470).
