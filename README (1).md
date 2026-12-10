# Qatar Road Accident Injury Prediction

Predicts whether a road accident in Qatar involves an injury (or death) rather than property damage only, and shows where and when injury risk is highest.

## Data
- **Source:** Qatar Ministry of Interior open data, road accidents 2020-2025 (about 1,000,500 records). Real government data.
- **Used after cleaning:** 841,099 single-accident records with a known severity.
- **Target:** `injury` = 1 for Light injury, Heavy injury or Death injury; 0 for Simple. About 4.8% of accidents are injuries.

## Cleaning decisions
- Weather, road status and accident reason are 98-99% empty, so they are not used.
- Hidden missing values fixed (birth year `0`); driver ages outside 16-90 set to missing.
- Records with missing severity removed.
- Records with `TOTAL > 1` removed: they almost never contain an injury and look like aggregated records. *(Assumption, verify against the data dictionary.)*
- `DEATH_COUNT` and `ACCIDENT_REASON` excluded (they reveal the outcome).
- Nationality and street tested and excluded: about +0.01 PR-AUC each, and nationality mixes up with where and how people drive.
- Road type `INTERNAL` / `EXTERNAL` shown as "Inside city / residential" and "Outside city / highway". *(My interpretation, not stated in the data.)*

## Method
- Time-based split: train 2020-2023, validation 2024, test 2025 (partial year).
- Gradient-boosted trees (scikit-learn HistGradientBoosting), weighted for the 95/5 class imbalance.
- Alert threshold chosen on validation to favour recall (F2).
- Metrics: PR-AUC, ROC-AUC, precision/recall and a decile lift table. Accuracy is not used because it is misleading at 5% positives.

## Results (test year 2025)
| Metric | Value |
|---|---|
| Baseline PR-AUC (injury rate) | 0.051 |
| PR-AUC | 0.466 |
| ROC-AUC | 0.846 |
| Recall / Precision at threshold | 59% / 26% |
| Share of injuries in the top 10% highest-risk accidents | about 56% |

## Key findings
- Night accidents (10 PM-5 AM) are 15% of accidents but have a 6.8% injury rate, against about 3% for 7 AM-noon.
- Pedestrian collisions, run-overs and overturns are injury accidents 68-92% of the time.
- Outside-city/highway roads: 9.9% injury rate vs 2.6% inside the city. Drivers aged 16-24: 8.6% vs about 3% for ages 35-64.

## Limitations
- Weather and cause analysis is not possible (columns almost empty).
- City and zone are codes without names. Zone codes repeat across cities, so use them together.
- Accident details are recorded after the accident, so this ranks risk; it is not a crash forecast.
- Scores are class-weighted risk scores, not exact probabilities. Driver age is a pattern, not a cause.

## Run it
```
pip install -r requirements.txt
# put accident.csv in this folder, run all cells of qatar_accident_injury_prediction.ipynb
streamlit run app.py
```
