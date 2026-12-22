# Motorlab | Car price prediction

[Open the live app](https://motorlab-car-price.streamlit.app/) · [Explore the notebooks](./notebook/) · [View the app code](./app.py)

Motorlab lets you compare three regression models on the same vehicle, experiment with hyperparameters and track prediction errors when you know the recorded price.

**Try it in under a minute.** Open **Estimate**, leave the 92 hp Toyota sedan selected and click **Estimate price**. With the saved settings, CatBoost predicts 10,450.79, Random Forest 9,586.76 and Ridge 9,257.67. Open **Monitor** to find the submitted prediction. These numbers use the historical dataset’s price scale.

## What the models learned

I compared 13 regression configurations, including a mean baseline, and tuned three finalists. CatBoost achieved the lowest mean validation RMSE. I prioritized RMSE because large pricing errors mattered in this experiment.

| Model | Five-fold RMSE | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | **2,141.51** | **2,361.76** | 1,617.58 | **0.9293** |
| Random Forest | 2,266.87 | 2,421.05 | **1,462.34** | 0.9258 |
| Ridge | 2,541.23 | 2,848.62 | 1,948.75 | 0.8972 |

Random Forest had the smallest average absolute error on the holdout. CatBoost did better when large errors received more weight. The small difference between the two models deserves caution given the 41-car test sample.

### Where the model struggled

Two BMWs shared engine size, horsepower and fuel economy. Their recorded prices differed by **10,555**, yet CatBoost’s estimates differed by only **11.21**. The larger miss accounted for about 43.5% of the model’s total squared test error.

SHAP analysis in the notebook showed similar contributions from engine size and horsepower for these cars. A useful future experiment would add verified model and trim information and evaluate on fresh examples. The explanations describe the predictions without establishing what caused the actual price difference.

## Explore the app

| View | What to try |
| --- | --- |
| Estimate | Load a sample vehicle, edit any of 24 inputs and compare the three saved models. |
| Model lab | Change one parameter, train a session copy and compare five-fold scores. Restore the saved settings with one click. |
| Performance | Explore actual versus predicted prices, residuals and CatBoost feature importance. |
| Monitor | Enter a recorded price to calculate errors, filter by configuration and export a CSV before leaving. |
| About | Review the scope and limitations of the data. |

## Reproduce the workflow

The [source dataset](./dataset/) contains 205 vehicles. I standardized manufacturer names, converted door and cylinder counts to numbers, and excluded the ID and full vehicle name from the predictors. The split used 164 training cars and 41 holdout cars with seed 42.

```mermaid
flowchart TD
    A[24 vehicle inputs] --> B[16 numeric features]
    A --> C[8 categorical features]
    B --> D[Standard scaling]
    C --> E[One-hot encoding]
    D --> F[64 transformed features]
    E --> F
    F --> G[Selected regressor]
    G --> H[Estimate and session log]
```

Preprocessing was fitted inside each training fold. I used shuffled five-fold validation with seed 42, grid search for Ridge and randomized searches for the tree models. A final grid compared CatBoost depth and iteration count. The finalist used depth 3, 300 iterations, learning rate 0.1 and L2 regularization of 5.

The app loads the original fitted CatBoost pipeline. The bundled Random Forest and Ridge pipelines were refitted on the same split and reproduced the notebook validation RMSE values. Preset validation scores are stored in the app. Holdout metrics are calculated from predictions at runtime.

## Run locally

Use Python 3.12 and run these commands from a terminal with Git installed.

```bash
git clone https://github.com/m-tarun01/car-price-prediction.git
cd car-price-prediction
python -m venv car_price_venv
```

Activate the environment in Windows PowerShell with `.\\car_price_venv\\Scripts\\Activate.ps1` or on macOS and Linux with `source car_price_venv/bin/activate`. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app reads the fitted pipelines from [artifacts](./artifacts/) and the cleaned splits from [train.csv](./train.csv) and [test.csv](./test.csv). Only load trusted Joblib files. The notebook analysis also uses SHAP, Matplotlib and Seaborn.

## Limitations

- The demo estimates prices on the dataset’s original scale. It cannot provide a current market quote.
- Similar specifications can occur across a random split. Performance on entirely new vehicle configurations remains uncertain.
- Monitoring covers one browser session. It measures submitted estimates and latency. Accuracy metrics require actual prices, and history expires when the session ends.

**Tarun Mahor** · [GitHub](https://github.com/m-tarun01)
