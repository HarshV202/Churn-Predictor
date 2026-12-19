# Customer Churn Predictor
 
An end-to-end churn prediction project on the IBM Telco dataset: data cleaning, EDA, model comparison, a cost-based decision threshold, model explanations, and a deployed Streamlit app.
 
**Live app:** `<paste your streamlit.app link here>`
 
![App screenshot](screenshot.png)
<!-- Save a screenshot of the running app as screenshot.png in the repo root -->
 
## Business problem
 
A telecom company wants to send retention offers to customers who are likely to leave. Offers cost money, so the goal is not just to predict churn but to decide **who to contact** so that expected savings are highest.
 
## Dataset
 
[Telco Customer Churn (IBM)](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset): 7,043 customers, about 26.5% churn. Features cover demographics, account details (tenure, contract, payment method), subscribed services, and monthly and total charges.
 
Columns removed before modelling:
 
| Columns | Reason |
|---|---|
| `Churn Reason` | Only filled in for customers who already left (target leakage) |
| `Churn Score`, `CLTV` | Pre-computed by IBM, may encode the outcome |
| `Churn Label` | Duplicate of the target `Churn Value` |
| `CustomerID`, `Count`, `Country`, `State` | Identifier or constant |
| `City`, `Zip Code`, `Latitude`, `Longitude`, `Lat Long` | High-cardinality location fields, left out of the first version |
 
`Total Charges` contained blank strings (new customers with 0 months of tenure). These were converted to numeric and set to 0.
 
## Approach
 
1. **Cleaning and leakage checks** (above).
2. **EDA:** churn rate by contract, tenure, internet service, payment method, support services and demographics, plus distributions and correlations.
3. **Feature engineering:** `Num Services` (add-ons subscribed), `Avg Monthly Spend` (total charges per month of tenure) and `Tenure Group` (0-12, 13-24, 25-48, 49-72 months).
4. **Preprocessing inside a scikit-learn `Pipeline`:** one-hot encoding and scaling are fit on training data only. Stratified 80/20 train/test split.
5. **Model comparison** with stratified 5-fold cross-validation: Logistic Regression, Random Forest, XGBoost. Class imbalance handled with class weights (not SMOTE).
6. **Cost-based threshold** chosen on out-of-fold training predictions, then evaluated once on the held-out test set.
7. **Explainability:** per-feature contributions (SHAP values for a linear model) globally and for individual customers.
8. **Deployment:** Streamlit app that returns a churn probability, an action recommendation and the top reasons.
 
## Key findings from the EDA
 
- **Contract type is the strongest signal.** Month-to-month customers churn at about 43%, one-year at about 11% and two-year at about 3%.
- **Early tenure is the riskiest period.** Churn is 47% in the first 12 months and falls to about 10% after four years.
- **Fiber optic customers churn about 42%**, versus about 19% for DSL and about 7% for customers with no internet.
- **Support services matter.** Customers without tech support or online security churn at about 42%, versus about 15% for those with them.
- **Electronic check payers churn about 45%**, versus 15-19% for other payment methods.
 
## Model results
 
Stratified 5-fold cross-validation on the training set:
 
| Model | Accuracy | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.760 | 0.859 | 0.683 | 0.812 | 0.532 | 0.643 |
| XGBoost | 0.766 | 0.859 | 0.682 | 0.794 | 0.541 | 0.643 |
| Random Forest | 0.774 | 0.859 | 0.674 | 0.776 | 0.553 | 0.645 |
 
All three models are statistically tied, so **Logistic Regression** was chosen for being the simplest and most explainable. Accuracy is only slightly above the 73.5% "predict nobody churns" baseline, which is expected with class weighting, so the models were judged on ROC-AUC, PR-AUC and cost instead.
 
Gain chart: the top 20% highest-risk customers contain `<X>%` of all churners (lift of `<Y>x`). <!-- Fill in from your gain chart output -->
 
## Decision threshold and business impact
 
Assumptions: a retention offer costs **$20** and a retained customer is worth **$200**. Contacting a customer pays off when their churn risk × success rate × $200 exceeds $20, so the best threshold depends on how often an offer actually works.
 
Test-set results (1,409 customers, 374 churners) with a 100% offer success rate:
 
- Best threshold: **0.12**
- Customers contacted: **803** (57%), reaching **92%** of churners (recall 0.92, precision 0.43)
- Expected savings: **$52,940**, versus $46,620 for contacting everyone
 
Sensitivity to offer effectiveness (threshold re-optimized each time):
 
| Offer success rate | Best threshold | Customers contacted | Recall | Model savings | Contact everyone | Model advantage |
|---|---|---|---|---|---|---|
| 100% | 0.12 | 803 | 92% | $52,940 | $46,620 | +$6,320 |
| 70% | 0.13 | 786 | 91% | $32,160 | $24,180 | +$7,980 |
| 50% | 0.21 | 653 | 85% | $18,740 | $9,220 | +$9,520 |
| 40% | 0.23 | 614 | 83% | $12,520 | $1,740 | +$10,780 |
| 30% | 0.31 | 514 | 74% | $6,340 | -$5,740 | +$12,080 |
| 20% | 0.50 | 316 | 54% | $1,840 | -$13,220 | +$15,060 |
 
**Takeaway:** when offers are cheap and always work, contacting everyone is already profitable and the model adds modest value. As offers become less effective, blanket outreach loses money while the model keeps the campaign profitable. The real offer success rate should be measured, for example with an A/B test.
 
## Recommendations
 
<!-- Replace or edit after reviewing your own SHAP charts -->
 
- Offer incentives to move month-to-month customers onto one- or two-year contracts.
- Focus onboarding and check-ins on the first 12 months, when churn is highest.
- Bundle online security and tech support for fiber customers.
- Encourage automatic payment methods over electronic check.
 
## Run it locally
 
```bash
git clone https://github.com/HarshV202/Churn-Predictor.git
cd Churn-Predictor
pip install -r requirements.txt
streamlit run app.py
```
 
## Project structure
 
```
├── app.py                 # Streamlit app
├── churn_model.pkl        # Trained pipeline, threshold and explanation inputs
├── requirements.txt
├── Main.ipynb             # Full analysis notebook
└── README.md
```
 
## Limitations
 
- The $20 offer cost, $200 customer value and offer success rates are assumptions, not measured values.
- `Total Charges` in the app is estimated as monthly charges × tenure, so it ignores past price changes.
- Contributions in the app are in log-odds, so compare their size and direction rather than reading them as percentage points.
- Location features were excluded in this version and could be tested separately.
- Model and app should be run with the same scikit-learn version, since the model is stored as a pickle file.
 
## Tech stack
 
Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, Streamlit
 
