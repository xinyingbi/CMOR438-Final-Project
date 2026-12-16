# Product contract

## Users and decisions

The intended users of this project are public health researchers, analysts, and students interested in understanding influenza vaccination coverage and respiratory disease mortality patterns in the United States.

The project supports three main investigations:

- Predict end-of-season influenza vaccination coverage using information available earlier in the season.
- Identify demographic and geographic groups that may fall below a specified vaccination coverage threshold.
- Identify distinct respiratory disease mortality profiles and investigate how these profiles relate to age groups and seasons.

The project is intended for educational and exploratory purposes. It should not automate clinical decisions, vaccine distribution, public health interventions, or individual mortality risk assessments.

## Dataset suite

### Influenza Vaccination Coverage for All Ages (6+ Months)

- **Source:** Centers for Disease Control and Prevention (CDC), [Influenza Vaccination Coverage for All Ages](https://data.cdc.gov/Flu-Vaccinations/Influenza-Vaccination-Coverage-for-All-Ages-6-Mont/vh55-3he6/about_data).
- **Retrieval date:** December 13, 2026.
- **License:** Open Data Commons Open Database License (ODbL), according to the data.gov listing.
- **Observational unit:** One geographic area, demographic group, and influenza season after pairing October and May estimates.
- **Sampling process:** Survey-based estimates from the National Immunization Survey-Flu (NIS-Flu) and Behavioral Risk Factor Surveillance System (BRFSS).
- **Time boundary:** Influenza seasons 2009–10 through 2025–26.
- **Feature availability:** October vaccination coverage and demographic and geographic information are available before the May outcome.
- **Regression target:** May vaccination coverage percentage.
- **Classification target:** Whether May vaccination coverage is below 70%.
- **Limitations:** Survey sampling uncertainty, missing or unreported estimates, overlapping demographic groups, geographic differences, and inconsistent reporting across seasons.

### Provisional Death Counts for Influenza, Pneumonia, and COVID-19

- **Source:** Centers for Disease Control and Prevention (CDC), Provisional Death Counts for Influenza, Pneumonia, and COVID-19.
- **Retrieval date:** December 13, 2026.
- **License:** Publicly accessible CDC data; specific usage terms are documented in the dataset card once verified.
- **Observational unit:** One age group during a given reporting week for the national mortality investigation.
- **Sampling process:** Provisional mortality records compiled from death certificates.
- **Time boundary:** The clustering investigation uses weekly observations from 2020–2023.
- **Feature availability:** Weekly mortality counts are available retrospectively after reporting.
- **Unsupervised question:** Can respiratory disease mortality counts reveal distinct mortality profiles, and how do these profiles correspond to age groups and seasons?
- **Limitations:** Reporting delays, suppressed counts, potential revisions, overlapping causes of death, pandemic-specific patterns, and differences in population size across age groups.

Additional dataset information and preprocessing decisions are documented in [DATASET_CARD.md](DATASET_CARD.md).

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | Predict May vaccination coverage | Yes | Estimates a continuous outcome through a linear relationship between features and vaccination coverage | Regression notebook and unit tests |
| Logistic regression | Classify whether May coverage is below 70% | Yes | Estimates the probability of a binary outcome using a logistic function | Classification notebook and unit tests |
| Nearest neighbors | Vaccination coverage prediction or classification | Yes | Uses similarities between observations to estimate outcomes from neighboring observations | Nearest neighbors investigation and unit tests |
| Support vector machines and kernels | Vaccination coverage classification | Yes, if included | Separates classes using a maximum-margin decision boundary, potentially in a transformed feature space | Confirm implementation and evaluation status |
| Decision trees | Vaccination coverage regression and classification | Yes | Recursively partitions the feature space to capture nonlinear relationships and interactions | Decision tree investigation and unit tests |
| Ensembles | Vaccination coverage regression and classification | Yes | Combines multiple estimators to improve predictive performance and reduce individual model weaknesses | Ensemble investigation and unit tests |
| Neural networks | Vaccination coverage regression or classification | Yes | Learns nonlinear relationships through compositions of parameterized transformations | Neural network investigation and unit tests |
| Clustering | Identify respiratory disease mortality profiles | Yes | K-means minimizes within-cluster squared distances, while DBSCAN identifies density-connected observations and noise | PCA and clustering notebook and unit tests |
| Dimensionality reduction | Identify dominant patterns in respiratory disease mortality | Yes | PCA projects observations onto orthogonal directions that maximize explained variance | PCA and clustering notebook and unit tests |

Algorithms are applied only to compatible tasks. Supervised methods require a defined target, while PCA and clustering investigate underlying structure without requiring outcome labels.

## Evaluation contract

### Experimental boundaries

For supervised learning, observations are separated into development and final evaluation sets using temporal boundaries appropriate for the dataset. Earlier observations are used for model development, while later observations evaluate generalization.

Preprocessing parameters and model parameters must be fitted using development data only. Hyperparameter selection must not use the final test set.

For unsupervised learning, the objective is to characterize the observed dataset rather than predict future outcomes. The mortality investigation therefore uses the available cleaned observations for exploratory analysis. Age group and season are excluded from clustering inputs and retained for interpreting the discovered structure.

### Evaluation metrics and baselines

| Task | Evaluation metrics | Baseline |
| --- | --- | --- |
| Regression | MAE, RMSE, R² | Mean target or October vaccination coverage |
| Classification | Accuracy, precision, recall, F1 score | Majority-class classifier |
| PCA | Explained variance ratio, reconstruction MSE | Original standardized feature representation |
| K-means | Silhouette score, inertia, cluster stability | Alternative cluster counts and scikit-learn implementation |
| DBSCAN | Silhouette score, noise proportion, cluster composition, stability | K-means comparison and scikit-learn implementation |

Student-authored implementations are compared with trusted implementations under comparable preprocessing and parameter settings.

### Model selection and uncertainty

Model selection considers performance, interpretability, computational cost, and stability rather than relying on a single metric.

Uncertainty is investigated through appropriate validation procedures, sensitivity analysis, random initialization, and resampling where applicable.

Performance and failure cases are examined across relevant demographic groups, geographic areas, seasons, and time periods.

### Failure criteria

A model should not be recommended for further use if it:

- Fails to improve meaningfully upon an appropriate baseline.
- Produces unstable results across reasonable parameter or preprocessing choices.
- Exhibits substantial unexplained performance differences across demographic groups.
- Relies on information unavailable at the intended time of prediction.
- Produces technically favorable metrics without meaningful or interpretable results.

For clustering, highly imbalanced clusters, excessive noise assignments, and ambiguous cluster assignments require further investigation.

## System interfaces

- **Data boundary:** Public CDC datasets are loaded, validated, and transformed into task-specific numerical features through reusable package code.
- **Algorithm implementations:** Student-authored algorithms reside in `src/dsm_project/`.
- **Training and execution:** Experiments are executed through the project package and investigation notebooks using the `uv`-managed Python environment.
- **Experiment artifacts:** Model parameters, evaluation metrics, tables, figures, and notebook outputs provide evidence of experiment performance and reproducibility.
- **Prediction API:** Supervised estimators expose fitting and prediction interfaces. Unsupervised estimators expose fitting, transformation, or clustering interfaces as appropriate.
- **User interface:** Jupyter notebooks provide explanations, visualizations, comparisons, and interpretations of results.
- **Deployment environment:** The project is primarily an educational Python package and analytical demonstration.
- **Testing and monitoring:** Unit tests, input validation, evaluation metrics, and GitHub Actions checks are used to identify implementation and integration failures.
- **Alerts:** Failed tests and continuous integration checks indicate changes that require investigation before merging.
- **Rollback:** Git version control allows changes to be reverted to a previously validated commit.

The exploratory mortality analysis is not intended for production public health surveillance without additional validation.

## Responsible-use boundary

The project uses publicly available, aggregated CDC data rather than individual patient records. Suppressed observations must not be reconstructed or treated as confirmed zero counts without justification.

Demographic variables are used to investigate population-level patterns and model performance. Differences across demographic groups must be interpreted in the context of population size, reporting practices, survey coverage, and other potential confounding factors.

Vaccination coverage predictions should not be interpreted as individual vaccination probabilities. Similarly, mortality clusters based on absolute death counts should not be interpreted as differences in individual mortality risk.

All results require human interpretation. Models should communicate uncertainty and limitations rather than present predictions or cluster assignments as definitive conclusions.

Successful technical demonstrations establish that the algorithms can identify or predict patterns within the available data. They do not establish causal relationships, clinical effectiveness, equitable outcomes, or suitability for real-world public health deployment.