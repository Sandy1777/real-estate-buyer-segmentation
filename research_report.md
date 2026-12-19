# Research Report: Machine Learning-Based Buyer Segmentation and Investment Profiling

## 1. Executive summary
This project develops a buyer-intelligence workflow for real-estate customer segmentation. It combines client attributes with available property transaction information, applies K-Means clustering, compares a hierarchical clustering solution, and exposes the results through a Streamlit dashboard.

## 2. Business problem
The project brief identifies inefficient marketing, generic recommendations, and weak investor targeting as consequences of treating buyers uniformly. The analytical goal is to discover interpretable groups based on buyer demographics, geography, acquisition purpose, financing behaviour, satisfaction, and available property purchase attributes.

## 3. Data sources and limitations
### Client dataset
The supplied `clients.csv` contains 2,000 rows and 12 columns: client_id, client_type, first_name, last_name, date_of_birth, gender, country, region, acquisition_purpose, satisfaction_score, loan_applied, and referral_channel. Initial inspection found no missing values and no fully duplicated rows. There are 1,897 Individual records and 103 Company records; 615 records have Investment purpose and 1,385 Home purpose; 736 have loan_applied=Yes.

### Property dataset
The user supplied 11 example records with listing_id, tower_number, transaction_date, unit_category, unit_number, floor_area_sqft, sale_price, listing_status, and client_ref. The transaction_date values were displayed as `########` and therefore are blank in the included sample file. The complete properties.csv was not supplied in machine-readable form at the time this project package was prepared. Replace the sample with the complete file for full transaction-level analysis.

### Known limitations
The source data has no explicit income, net worth, nationality/citizenship, first-time-buyer flag, or unit-count intention. Consequently, the PRD's suggested labels such as High-Net-Worth/Luxury Investors, Global Investors, and First-Time Buyers cannot be asserted from these fields alone. Clusters must be named only after examining actual profiles; otherwise use neutral labels such as Segment 0, Segment 1, etc.

## 4. Methodology
1. Standardize column names and text fields; remove duplicate client records by client_id.
2. Parse dates of birth and derive age. Invalid or implausible ages are treated as missing.
3. Parse sale_price to numeric and aggregate sold properties by client_ref.
4. Merge property aggregates to clients using client_id = client_ref.
5. Exclude IDs and names from the model. Impute missing numeric/categorical values, scale numeric features, and one-hot encode categorical features.
6. Evaluate K-Means solutions for k=2 through k=6 using silhouette score; select the best-scoring candidate.
7. Fit Agglomerative clustering on a sample for a secondary comparison.
8. Interpret clusters using buyer counts, age, acquisition purpose, geography, loan behaviour, satisfaction, and available property metrics.

## 5. Evaluation
The pipeline exports silhouette scores for candidate K values and a hierarchical sample silhouette score. Numerical model results are generated when `python src_pipeline.py` is run on the complete local datasets. They are intentionally not fabricated in this report.

## 6. Dashboard
The Streamlit dashboard provides:
- Buyer segment distribution
- Acquisition-purpose patterns by cluster
- Loan-application patterns by cluster
- Country/region/cluster breakdown
- Segment-level descriptive statistics
- Filters for country, region, acquisition purpose, and client type
- CSV download of filtered buyer records

## 7. Business recommendations
After reviewing the generated cluster profiles:
- Tailor campaigns to the acquisition purpose and geography of each segment.
- Use loan-application patterns to coordinate relevant financing information.
- Use satisfaction scores to identify segments where service improvement may be valuable.
- Use average transaction value and floor area only where the full property records support those metrics.
- Avoid marketing claims about wealth or luxury preferences unless validated by additional data.

## 8. Conclusion
This project provides a reproducible baseline for data-driven buyer segmentation. The final business interpretation depends on the complete property dataset and validation of the generated cluster profiles. The dashboard and pipeline are designed to rerun when the complete `properties.csv` is added.
