# ADR 0001: Project scope

- Status: complete
- Date: 2026-12-15

## Context

Influenza vaccination coverage and respiratory disease mortality vary across demographic groups, geographic areas, and time periods. Understanding these patterns can help public health researchers and analysts identify groups with lower vaccination coverage and better understand differences in respiratory disease mortality.

The team selected two publicly available CDC datasets: Influenza Vaccination Coverage for All Ages and Provisional Death Counts for Influenza, Pneumonia, and COVID-19. These datasets provide opportunities to investigate both supervised and unsupervised learning problems within a common public health context.

The project must demonstrate mathematical understanding, student-authored algorithm implementations, reproducible experiments, and meaningful interpretations. Constraints include missing and suppressed observations, differences in reporting periods, survey uncertainty, and the limited project timeline.

## Decision

The team will focus on three primary tasks:

- **Regression:** Predict May influenza vaccination coverage using October vaccination coverage and other information available earlier in the season.
- **Classification:** Predict whether a demographic and geographic group will have May vaccination coverage below 70%.
- **Unsupervised learning:** Identify underlying patterns and distinct respiratory disease mortality profiles and investigate how they correspond to age groups and seasons.

Supervised learning methods include linear regression, logistic regression, nearest neighbors, decision trees, random forests, additional ensemble methods, and neural networks. Unsupervised learning methods include PCA, K-means clustering, and DBSCAN.

Reusable algorithm implementations will reside in `src/dsm_project/`, with corresponding tests in `tests/`. Jupyter notebooks in `notebooks/` will demonstrate the mathematical foundations, application, evaluation, and limitations of each method.

Student implementations will be compared against trusted reference implementations where appropriate. The team will use a shared Python environment managed by `uv`, with GitHub Actions supporting automated testing and integration.

## Alternatives considered
- **Combine vaccination coverage and mortality into a single dataset:** This could support additional investigations, but differences in demographic categories, geographic coverage, and reporting periods would complicate alignment and interpretation.


## Consequences

**Benefits:**
- Provides a common scientific context for multiple machine learning algorithms.
- Supports both predictive and exploratory investigations.
- Allows team members to develop individual components while maintaining a shared package structure.
- Improves reproducibility through reusable implementations, tests, and documented experiments.

**Costs and risks:**
- Two datasets require separate preprocessing and evaluation procedures.
- Missing and suppressed observations may affect representativeness.
- Mortality counts may reflect differences in population size rather than individual mortality risk.
- Supervised models may not generalize to future influenza seasons.
- Clustering results may be sensitive to preprocessing and hyperparameter choices.

**Follow-up work:**

Future investigations could incorporate population-adjusted mortality rates, additional influenza seasons, and external validation datasets. The team should revisit the project scope if data quality, model instability, or insufficient generalization prevents meaningful conclusions.

The project remains an educational and analytical demonstration and is not intended to automate clinical or public health decisions.
