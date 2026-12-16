# Model card

## Model identity

- **Training-data identity:** CDC Influenza Vaccination Coverage for All Ages and Provisional Death Counts for Influenza, Pneumonia, and COVID-19, retrieved December 13, 2026.
- **Configuration identity:** Experiment configurations, preprocessing procedures, hyperparameters, and random seeds documented in the corresponding case-study notebooks.

## Intended use

The models are intended for students, researchers, and public health analysts interested in understanding influenza vaccination coverage and respiratory disease mortality patterns.

The project supports three primary tasks:

- **Regression:** Predict May influenza vaccination coverage using October coverage and other information available earlier in the influenza season.
- **Classification:** Identify demographic and geographic groups whose May vaccination coverage is predicted to fall below 70%.
- **Unsupervised learning:** Identify patterns in weekly influenza, pneumonia, and COVID-19 mortality counts and investigate their relationships with age groups and seasons.

The supervised models support within-season predictions, while the unsupervised models provide retrospective exploratory analysis rather than future mortality predictions.

The models are not intended for individual risk assessment, clinical diagnosis, treatment recommendations, causal inference, or automated public health resource allocation.

## Training and selection

### Supervised learning

The vaccination coverage dataset is cleaned to remove unavailable observations and prepare relevant numerical and categorical features. Information unavailable at the intended prediction date, including May coverage confidence intervals and sample sizes, is excluded from predictors to prevent target leakage.

Candidate model families include linear regression, logistic regression, nearest neighbors, decision trees, random forests, boosting, and neural networks.

Regression models are evaluated using prediction error metrics, while classification models are evaluated using classification performance metrics. Student-authored implementations are compared against trusted reference implementations and appropriate baselines.

Specific training, validation, and test boundaries, selection metrics, and uncertainty procedures are documented in the corresponding experiments.

### Unsupervised learning

The mortality analysis uses 600 weekly age-group observations. Influenza, pneumonia, and COVID-19 death counts are standardized before applying PCA, K-means, and DBSCAN.

Age group, date, and season are retained for interpretation rather than used directly as clustering features.

Because the objective is exploratory pattern discovery rather than prediction, the analysis uses the complete cleaned mortality dataset instead of a conventional supervised train-test split.

Model evaluation considers explained variance, reconstruction error, silhouette scores, cluster composition, agreement with trusted implementations, and sensitivity to preprocessing choices.

**Final-test opening date:** [Insert supervised final-test opening date. Not applicable to exploratory unsupervised analysis.]

## Evaluation

### Supervised learning

Regression and classification performance is evaluated using the metrics reported in the corresponding case-study notebooks.

| Task | Evaluation metrics |
|---|---|
| Regression | MAE, RMSE, R² |
| Classification | Accuracy, precision, recall, F1 score |
| Implementation verification | Agreement with trusted reference implementations |

Final model performance, sample sizes, and subgroup results should be recorded from the completed supervised learning experiments.

### Unsupervised learning

The mortality analysis produced the following results:

| Metric | Student implementation | Scikit-learn |
|---|---:|---:|
| PCA reconstruction MSE | 0.015009 | 0.015009 |
| K-means silhouette score | 0.6709 | 0.6815 |
| K-means inertia | 618.1758 | 616.3723 |
| DBSCAN adjusted Rand index against reference | 1.000 | — |

The first two principal components explain approximately 98.5% of the total variance.

K-means identifies three distinct mortality profiles: relatively low mortality, elevated influenza mortality, and elevated COVID-19 and pneumonia mortality.

DBSCAN identifies two clusters and six noise observations, providing a complementary approach to identifying unusual mortality patterns.

Reconstruction error is higher among older adults, with the ten observations exhibiting the highest reconstruction errors belonging to the 65+ age group.

Sensitivity analysis demonstrates that preprocessing choices affect cluster composition and separation. Therefore, identified clusters should not be interpreted as definitive population categories.

## Limitations and monitoring

### Limitations

- Vaccination coverage estimates are subject to survey uncertainty and missing observations.
- Provisional mortality counts may be revised as additional death certificates are processed.
- Mortality counts are not adjusted for age-group population sizes.
- Relationships identified by the models do not establish causality.
- Supervised models may not generalize to future influenza seasons.
- Clustering results are sensitive to feature scaling, transformations, and hyperparameter choices.
- The models are not validated for individual-level predictions or populations outside the available datasets.

### Monitoring

If the models are reused with updated CDC data, the following signals should be monitored:

| Monitoring signal | Proposed alert threshold |
|---|---|
| Missing required features | Any missing required feature |
| Invalid input values | Any schema or validation failure |
| Implementation verification | Any failed unit test |
| Supervised model performance | Performance falls below the documented baseline |
| Clustering quality | Silhouette score decreases by more than 0.10 relative to the reference experiment |
| Data distribution | Substantial changes in feature distributions or missingness |

Supervised model performance can only be fully evaluated once actual May vaccination coverage becomes available. Input validation and distribution changes can be monitored before these delayed outcomes are observed.

If updated models fail validation or demonstrate substantial performance degradation, the team should retain the previous validated model or repository revision and investigate the cause before promoting the updated version.

The current project is an educational and analytical demonstration rather than a continuously monitored production system.