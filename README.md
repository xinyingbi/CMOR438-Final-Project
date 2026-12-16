# Machine Learning Analysis of Influenza Vaccination and Respiratory Disease Mortality

**Rice University | CMOR 438: Data Science and Machine Learning | Fall 2026**

## Project Overview

This project applies supervised and unsupervised machine learning techniques to publicly available Centers for Disease Control and Prevention (CDC) data to investigate influenza vaccination coverage and respiratory disease mortality patterns.

Our goal is to understand how vaccination coverage varies across demographic groups, geographic areas, and influenza seasons, as well as identify underlying patterns in influenza, pneumonia, and COVID-19 mortality.

The project emphasizes mathematical understanding, student-authored algorithm implementations, reproducible experiments, comparison with trusted implementations, and responsible interpretation of results.

## Scientific Questions

Our project focuses on three primary investigations:

1. **Regression:** How accurately can we predict May influenza vaccination coverage using information available earlier in the influenza season?
2. **Classification:** Can we identify demographic and geographic groups whose May influenza vaccination coverage will fall below 70%?
3. **Unsupervised learning:** Can dimensionality reduction and clustering reveal distinct respiratory disease mortality patterns, and how do these patterns relate to age groups and seasons?

## Datasets

We use two publicly available CDC datasets.

### Influenza Vaccination Coverage for All Ages (6+ Months)

[CDC Dataset](https://data.cdc.gov/Flu-Vaccinations/Influenza-Vaccination-Coverage-for-All-Ages-6-Mont/vh55-3he6/about_data)

This dataset provides estimates of seasonal influenza vaccination coverage across geographic areas, demographic groups, and influenza seasons.

We use October vaccination coverage and other information available earlier in the season to predict May vaccination coverage.

- Regression target: May vaccination coverage percentage.
- Classification target: Whether May vaccination coverage is below 70%.

Information unavailable at the intended prediction date is excluded from predictors to prevent target leakage.

### Provisional Death Counts for Influenza, Pneumonia, and COVID-19

This dataset provides provisional respiratory disease mortality counts across time periods and demographic groups.

Our unsupervised learning analysis uses 600 weekly age-group observations and three primary features:

- Influenza death counts
- Pneumonia death counts
- COVID-19 death counts

Age groups and temporal information are retained for interpreting the identified mortality patterns.

Additional information about data provenance, preprocessing, observation units, and limitations is available in the [Dataset Card](docs/DATASET_CARD.md).

## Machine Learning Algorithms

The project investigates the following machine learning methods:

| Algorithm | Learning type | Application |
| --- | --- | --- |
| Linear regression | Supervised | Predict vaccination coverage |
| Logistic regression | Supervised | Classify low vaccination coverage |
| K-nearest neighbors | Supervised | Classification and regression |
| Decision trees | Supervised | Classification and regression |
| Random forests | Supervised | Ensemble classification and regression |
| Boosting | Supervised | Ensemble learning |
| Neural networks | Supervised | Classification and regression |
| Principal component analysis (PCA) | Unsupervised | Dimensionality reduction |
| K-means clustering | Unsupervised | Identify mortality profiles |
| DBSCAN | Unsupervised | Density-based clustering and noise detection |

Student-authored implementations are maintained in `src/dsm_project/` and evaluated through mathematical tests, applied experiments, and comparisons with trusted implementations such as scikit-learn.

## Case Study Notebooks

The applied case studies are located in the [`notebooks/`](notebooks/) directory.

The notebooks cover:

- Data exploration and preprocessing
- Linear and logistic regression
- Nearest neighbors and neural networks
- Classification and regression trees
- Random forests and additional ensemble methods
- [PCA and clustering](notebooks/05-pca-and-clustering.ipynb)

Each case study presents a scientific question, mathematical foundations, implementation verification, experimental results, interpretation, and limitations.

Reusable algorithm implementations are maintained outside the notebooks to support independent testing and reproducibility.

## Installation and Setup

### Prerequisites

- Python 3.12 or later
- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/)
- [Visual Studio Code](https://code.visualstudio.com/) with Python and Jupyter extensions, or another compatible notebook environment

Docker is optional for containerized deployment.

### Clone the repository

```bash
git clone https://github.com/xinyingbi/CMOR438-Final-Project.git
cd CMOR438-Final-Project
```

### Set up the environment

Run the following commands from the repository root:

```bash
uv sync --locked
uv run python scripts/setup_project.py
```

The first command installs the locked project dependencies. The setup script verifies imports and installs the **DSM Project** Jupyter kernel.

### Verify the environment

```bash
uv run dsm-project verify
```

## Reproducing Experiments

1. Clone the repository and install the project dependencies.
2. Obtain the CDC datasets described in the Dataset Card and place them in the locations expected by the project configuration.
3. Open the repository folder in VS Code.
4. Navigate to the desired notebook in `notebooks/`.
5. Select the **DSM Project** kernel.
6. Restart the kernel and run all cells from top to bottom.

The notebooks document the preprocessing procedures, model configurations, evaluation metrics, and experimental results.

Random seeds are used where applicable to support reproducibility.

## Testing and Continuous Integration

The project uses pytest for automated testing and Ruff for Python code quality checks.

Run the style checks:

```bash
uv run ruff check src tests scripts
```

Run the complete test suite:

```bash
uv run pytest -q
```

Build the Python package:

```bash
uv build
```

Tests cover algorithm correctness, input validation, reproducibility, mathematical properties, integration boundaries, and comparisons with trusted implementations.

GitHub Actions provides automated continuous integration checks for repository changes.

## Repository Structure

| Directory | Description |
| --- | --- |
| `configs/` | Experiment and dataset configurations |
| `data/` | Dataset documentation and data resources |
| `notebooks/` | Applied scientific case studies |
| `src/dsm_project/` | Reusable machine learning implementations and system infrastructure |
| `src/dsm_project/algorithms/student/` | Student-authored algorithm implementations |
| `tests/` | Mathematical, unit, integration, and repository tests |
| `scripts/` | Environment setup and reproducibility scripts |
| `docs/` | Product, dataset, model, ownership, and operations documentation |
| `examples/` | Reference course case studies |
| `.github/` | Continuous integration and collaboration workflows |

## Project Documentation

Additional project documentation is available below:

| Document | Description |
| --- | --- |
| [Product Contract](docs/PRODUCT_CONTRACT.md) | Intended users, scientific questions, evaluation standards, and system boundaries |
| [Dataset Card](docs/DATASET_CARD.md) | Data provenance, schema, preprocessing, and limitations |
| [Team Ownership](docs/TEAM_OWNERSHIP.md) | Individual contributions and shared responsibilities |
| [Project Scope Decision](docs/decisions/0001-project-scope.md) | Project scope, alternatives considered, and consequences |
| [Model Card](docs/MODEL_CARD.md) | Model identity, training, evaluation, and limitations |
| [Operations](docs/OPERATIONS.md) | Monitoring, testing, deployment, rollback, and incident response |
| [Contributing](CONTRIBUTING.md) | Repository contribution and review procedures |
| [Security](SECURITY.md) | Security and responsible data handling |

## Limitations and Responsible Use

The datasets and machine learning models have several important limitations:

- Vaccination coverage estimates are subject to survey uncertainty.
- Provisional mortality counts may be revised as additional records become available.
- Missing and suppressed observations may affect representativeness.
- Mortality counts are not adjusted for differences in age-group population sizes.
- Supervised models may not generalize to future influenza seasons.
- Unsupervised learning results may be sensitive to preprocessing and hyperparameter choices.
- Observed relationships do not establish causality.

This project is intended for educational, research, and exploratory analytical purposes. It is not intended for clinical diagnosis, individual risk assessment, treatment recommendations, or automated public health resource allocation.

## Team Contributions

| Contributor | Primary responsibilities |
| --- | --- |
| [@GraceF32](https://github.com/GraceF32) |
| [@eakgit-hub](https://github.com/eakgit-hub) |
| [@xinyingbi](https://github.com/xinyingbi) |

All team members contribute to shared data preparation, project documentation, integration, testing, and review.

Detailed responsibilities are documented in [Team Ownership](docs/TEAM_OWNERSHIP.md).

## Acknowledgments

This project was developed as part of Rice University's CMOR 438 course using the provided Data Science and Machine Learning project template.

We acknowledge the Centers for Disease Control and Prevention for providing the publicly available datasets used in this investigation.