# Customer Segmentation Intelligence

Exploratory retail customer analytics using Python, SQL and unsupervised learning. This project extends an original K-Means implementation with algorithm comparison, statistical analysis and clustering stability evaluation.

## Live Application

[Launch Customer Segmentation Intelligence](https://customer-segmentation-ml-sreeji.streamlit.app/)

The interactive application demonstrates genuine K-Means inference using an independently trained synthetic dataset. The original research notebook and its experimental results are documented separately.

## Results
- 200 customers, five behavioural segments.
- K-Means silhouette: 0.5547; hierarchical: 0.5538; Gaussian mixture: 0.5537 (five clusters, scaled income and spending score).
- Mean adjusted Rand index: 0.9887 across 30 repeated 80% subsamples. This is internal stability, not prediction accuracy.
- Two negative silhouette assignments.

## Method
Data quality checks, SQLite queries, exploratory analysis, standardisation, algorithm comparison, segment profiling, exploratory statistical tests and hypothetical marketing strategies. Age and gender are excluded from the final clustering features.

## Reproduce
Install dependencies from requirements-notebook.txt. Open the notebook in Google Colab, obtain the original Mall_Customers.csv through an authorised source and upload it to /content/. Run cells in order. The notebook exports aggregate reports and private model/customer files; do not publish the latter without appropriate review.

## Dataset Source and Acknowledgements

- **Dataset:** Mall Customer Segmentation Data
- **Kaggle uploader:** vjchoudhary7
- **Source:** https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
- **Original source acknowledged by uploader:** Udemy Machine Learning A-Z course
- **Dataset file:** Mall_Customers.csv
- **Dataset size:** 200 customers and 5 columns
- **Licence displayed on Kaggle:** Other (The uploader identifies the dataset as intended for educational purposes. Explicit redistribution permissions have not been established.)

This educational portfolio project extends the original customer segmentation exercise through exploratory data analysis, SQL analytics, statistical analysis, K-Means clustering, hierarchical clustering, Gaussian mixture models, clustering stability evaluation and customer profiling.

The raw dataset is not included in this repository. Customer segments represent exploratory analytical findings rather than validated commercial outcomes.

This project is an educational portfolio demonstration of customer segmentation and unsupervised machine learning. The original dataset is not redistributed in this repository.

## Limitations

- The dataset contains only 200 customers, which limits the generalisability of the findings.
- Customer behaviour is represented by a limited number of demographic and spending-related features.
- Clustering results depend on feature selection, scaling, algorithm choice and hyperparameter settings.
- Customer segments are exploratory and have not been validated against real-world purchasing behaviour.
- The dataset does not provide longitudinal transaction history to evaluate changes in customer behaviour over time.
- Business recommendations are illustrative and have not been validated through commercial experiments.
- The original data collection methodology and spending score calculation are undocumented.
- Spending scores do not represent actual expenditure, revenue or profitability.
- Internal clustering validation and stability analysis do not establish generalisability to independent customer populations.

## Files
The notebook contains the analysis; CSV and JSON files at the repository root contain aggregate analytical results. The separate synthetic demonstration application is included below.

## Interactive synthetic demonstration
The Streamlit app  trains a separate K-Means model on 600 independently generated fictional examples. The original research dataset and fitted parameters are not used by the app. The original aggregate reports remain subject to unresolved source permissions; their inclusion in the existing repository is not legal clearance.

Run locally with Python 3.11 or 3.12: `pip install -r requirements.txt` then `streamlit run app.py`. For retraining and tests: `pip install -r requirements-dev.txt`, `python train_demo.py`, `python -m pytest -q`. The runtime uses JSON numerical parameters rather than pickle. All app metrics are synthetic training metrics, not original research results or independent validation.

Deploy on Streamlit Community Cloud using `app.py` as the entry point. Use fictional inputs only.
