# Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

**Organisation:** Unified Mentor  
**Domain:** Data Science and Machine Learning

## Abstract
This project applies unsupervised machine learning to real estate client and property transaction data. It identifies buyer groups using customer demographics, acquisition purpose, loan behaviour, satisfaction and property characteristics.

## Objectives
- Analyse client and property transaction data.
- Clean and transform data for machine learning.
- Apply K-Means and Hierarchical Clustering.
- Compare buyer segments.
- Develop an interactive Streamlit dashboard.
- Provide insights for real estate market intelligence.

## Dataset
The project uses two datasets: clients.csv and properties.csv. Client records contain customer type, age-related information, country, region, acquisition purpose, satisfaction, loan status and referral channel. Property records contain listing, transaction, unit, floor area, sale price and client reference information.

## Methodology
Data preparation includes checking missing values and duplicates, processing dates and prices, encoding categorical features, scaling numerical features and joining client and property information.

K-Means clustering was used for primary segmentation. Hierarchical Clustering was used as a comparison method.

## Results
The K-Means pipeline selected three clusters.

| Cluster | Buyers | Average age | Investment share | Loan share | Satisfaction | Average sale price | Average floor area |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 848 | 56.03 | 29.60% | 36.08% | 3.07 | 410,549.52 | 1,348.26 |
| 1 | 1,102 | 56.60 | 31.49% | 37.57% | 2.97 | 298,907.95 | 995.08 |
| 2 | 50 | 64.84 | 34.00% | 32.00% | 3.52 | 332,747.25 | 1,101.05 |

Cluster 0 has the highest average sale price and floor area. Cluster 1 is the largest group. Cluster 2 is smaller and has the highest average age and satisfaction score.

These profiles are descriptive and do not establish buyer wealth or investment capacity.

## Model Evaluation
The reported Hierarchical Clustering silhouette score is 0.150, indicating weak separation between groups. The segmentation should therefore be treated as exploratory. The Elbow-method evaluation must be confirmed from the generated model outputs before claiming it was completed.

## Dashboard
The Streamlit dashboard provides buyer segmentation overview, geographic buyer analysis, investor behaviour, segment insights and filters for country, region, acquisition purpose and client type.

## Business Recommendations
- Tailor marketing to acquisition purpose and buyer characteristics.
- Use geographic analysis to understand regional demand.
- Investigate the smaller third segment with additional data.
- Collect income, budget and investment-horizon information for stronger profiling.
- Validate clustering with additional methods and data.

## Limitations
The silhouette score is low, cluster sizes are uneven, and the dataset does not contain sufficient information to establish buyer wealth or investment capacity. Results may vary with feature selection and model settings.

## Conclusion
The project demonstrates a machine learning workflow for real estate buyer segmentation using client and property transaction data. Three buyer groups were identified, and an interactive Streamlit dashboard was developed to explore their characteristics. The findings provide an exploratory basis for data-driven real estate analysis and require further validation before operational use.
