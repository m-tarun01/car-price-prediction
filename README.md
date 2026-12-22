# Motorlab | Tarun Mahor

A Streamlit car-price portfolio app. All three fitted models, the cleaned split and the live UI are included. No notebook or separate model download is needed.

## Run locally

From the extracted folder in Windows PowerShell, use Python 3.12 (tested here) or a compatible Python 3.13 environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For Python 3.13 replace -3.12 with -3.13. On Linux use python3 -m venv .venv and .venv/bin/python for the last two commands. Use trusted Joblib files only.

## First run

1. Estimate opens with a Toyota training example. Change the model in the sidebar, then submit the form. The last result stays labeled with the model used. Load example replaces all fields. Use the dataset units, including inches for vehicle dimensions, pounds for curb weight, cubic inches for displacement, and miles per gallon for fuel economy.
2. Model lab starts from the selected preset. Change a value and press Train & apply. It fits a temporary clone on 164 rows with five-fold validation. Return to Estimate to submit a new prediction. Restore best parameters reactivates the saved pipeline. Each algorithm retains its own experiment during this session.
3. Performance displays fixed benchmark results, actual vs estimated prices, residuals and CatBoost importance. Only presets use the 41 test vehicles. The CatBoost selection preceded the added holdout comparisons. Avoid choosing new settings from this test data.
4. Monitor logs submitted estimates, latency and range alerts. Add an actual price by prediction ID. Filter by exact configuration for meaningful errors. Export before refreshing. Session records are not persistent or shared across users.
5. About describes the dataset and limitations.

## Model provenance

The original car_price_pipeline.joblib is unchanged. CatBoost uses 300 iterations, depth 3, learning rate 0.1, L2 5, random strength 1 and Bayesian bagging temperature 1. The notebook split was recreated from Car_Price.csv using test_size=0.2 and random_state=42. The training and test files include 24 cleaned predictors plus price. No vehicle ID or model name is used.

Forest.joblib and Ridge.joblib were refit on the same training observations using clones of the original preprocessing. Forest uses 200 trees, sqrt features, unrestricted depth, minimum split 4, minimum leaf 1, no bootstrap and seed 42. Ridge alpha is 0.3981071705534973. These settings reproduce notebook results, without claiming binary identity to the two original models.

| Model | Mean five-fold RMSE | Test RMSE |
| --- | ---: | ---: |
| CatBoost | 2141.5056 | 2361.76 |
| Random Forest | 2266.8681 | 2421.05 |
| Ridge | 2541.2270 | 2848.62 |

Validation uses shuffled KFold with seed 42. Preset validation statistics are fixed notebook values. Test predictions are calculated at runtime. Cross-validation may warn about rare categories encoded as zeros. The 41 test examples are a limited benchmark. Model estimates are not current market valuations.

## Publish

Push the extracted contents (including artifacts, both CSVs, .streamlit and requirements.txt) to the repository you intend to deploy. The CSVs and trained models will be downloadable from a public repository. Confirm redistribution rights before making the files public. Select app.py as the Streamlit entry point and use Python 3.12 to match the tested runtime. Custom fits consume CPU per session. For a busy public site consider disabling custom training or adding rate limits.
