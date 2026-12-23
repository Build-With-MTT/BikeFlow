# BikeFlow AI
Bicycle rental operators need to plan additional bicycles. Capacity of 100 rentals/hour is a scenario assumption, not a measured fleet size. Missing shortages are assumed more costly than unnecessary deliveries; recall is the primary selection metric.

## Launch
Use Python 3.11–3.13. Original CSV files are in data/.
```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
LIVE DEMO: https://bikeflow-ds.streamlit.app/
## Dataset and investigation
[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly rentals in 2011–2012. Rows before/after: 17379/17379; exact duplicates: 0. Retain distinct hourly measurements. Missing counts and df.info are in metrics.json. Exclude identifiers and outcome-derived counts. Weather inputs are normalized using the original dataset conventions.

## Model methodology
Chronological split: [10427, 3476, 3476]. Class counts: [{'1': 5543, '0': 4884}, {'1': 2461, '0': 1015}, {'1': 2365, '0': 1111}]. Hourly training means support hour as a feature. Hour × working day and hour × season interactions allow different commuting and seasonal patterns while retaining Linear Regression. All preprocessing is fitted on training rows only. Primary metric: recall, because missed shortages are assumed more costly; precision breaks ties.

Median baseline validation MAE: 199.60; Linear Regression validation MAE: 100.39; test MAE: 101.35 rentals/hour.

| Classifier | Settings | Validation recall | Precision | Trade-off |
|---|---|---:|---:|---|
| Logistic Regression | LogisticRegression(max_iter=1000) | 0.9122 | 0.9877 | Linear boundary; fewer false alerts |
| Decision Tree | DecisionTreeClassifier(max_depth=8, random_state=42) | 0.9837 | 0.9209 | High recall; more false alerts |
| Random Forest | RandomForestClassifier(max_depth=12, n_estimators=120, n_jobs=2, random_state=42) | 0.9716 | 0.9568 | Ensemble; higher compute cost |
| SVM | SVC(C=2) | 0.9057 | 0.9867 | Nonlinear boundary; slower fitting |

Selected Decision Tree. Test recall 0.8808, accuracy 0.8783, confusion matrix [[970, 141], [282, 2083]] (actual rows, predicted columns, labels 0/1).

## Verification
Run `python verify.py` for two held-out observations and one invalid input. Actual outputs are in verification_report.txt. Browser screenshots and browser tests remain pending. Historical data is not live telemetry; negative estimates and model disagreement are possible. Hourly rentals are a proxy for capacity pressure, not measured simultaneous inventory. Generated models are excluded from Git.

## Final interface revision
Six operational pages; documentation stays in this README. Data quality and verification use visual summaries rather than raw console output. The app trains models on first launch if model files are absent (including on Streamlit Community Cloud); generated models remain ignored by Git. Python verification shares the same validation function as the planner. Browser screenshots and browser acceptance testing must still be completed locally. No Unreal Engine or photorealistic assets are included.
