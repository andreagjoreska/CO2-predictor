# CO2 Emissions Predictor

I grew up in North Macedonia, where air pollution is a real everyday problem, not just something you read about. That stayed with me. When I went through the Google Machine Learning Crash Course I wanted to apply what I was learning to something I actually cared about, so I collected emissions data for 16 countries and tried to see how well you can predict CO2 output just from GDP, population, and year.

The short answer is: pretty well for stable years, and completely wrong for 2020 - which ended up being the most interesting part.

The code is structured with OOP, each class has one job, and the predictor is swappable through an abstract base class.

---

## Project structure

```
co2-predictor/
├── main.py                  # run this
├── co2_app.py               # CO2App - wires everything together, runs the CLI
├── co2_predictor.py         # CO2Predictor - the actual model logic
├── base_predictor.py        # BasePredictor - abstract base so models are swappable
├── visualiser.py            # Visualiser - all chart generation, separate from the model
├── data_loader.py           # DataLoader - loading, validation, optional EDA
├── co2_data.csv             # 16 countries x 11 years (2015-2025), 176 rows
├── requirements.txt
├── eda.png                  # set run_eda=True in main.py to generate this
├── residuals.png            # generated automatically every training run
├── feature_importance.png   # generated automatically every training run
└── predictions_XXXX.png     # saved each time you run option 2
```

---

## What each class does

| Class | Job |
|---|---|
| `DataLoader` | Load and validate the CSV, optional EDA |
| `BasePredictor` | Abstract interface - just defines `train()` and `predict()` |
| `CO2Predictor` | Linear regression, training, prediction, cross-validation |
| `Visualiser` | All charts - knows nothing about how predictions were made |
| `CO2App` | Runs the CLI and connects everything - no model or chart logic in here |

If I want to try Random Forest later, I just pass a different subclass to `CO2App` in `main.py` and nothing else changes.

---

## Dataset

| Column | Description | Unit |
|---|---|---|
| `Country` | Country name | - |
| `Year` | 2015–2025 | - |
| `GDP` | Gross domestic product | Billions USD |
| `Population` | Total population | Millions |
| `CO2_emissions` | Total CO2 emissions | Million metric tons |

Countries: USA, China, Germany, India, France, UK, Brazil, Canada, Japan, Russia, South Korea, Australia, Mexico, Indonesia, Saudi Arabia, South Africa.

Data from World Bank and IEA. I kept it in a CSV so it's easy to add countries or years without touching the code.

---

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Option 1 predicts for a specific country and year. Option 2 does all countries at once and saves a chart. If you don't enter GDP/population manually, the model extrapolates from the most recent values in the dataset (+2% GDP/year, +0.5% population/year - rough but reasonable).

For the EDA chart, change `run_eda=False` to `run_eda=True` in `main.py`.

---

## How the model works

Linear regression with four types of features: GDP, population, year, and one-hot encoded country dummies. The country dummies give each country its own baseline - without them the model would try to fit China and France on the same intercept which makes no sense.

Training on 2015-2022, held-out evaluation on 2023-2025. Leave-one-year-out cross-validation also runs automatically after training, which is more meaningful than a single split on a small dataset.

I didn't scale the features. GDP and population are on completely different scales but it didn't affect performance here - linear regression just adjusts the coefficients. I checked.

I chose linear regression because the relationship between economic activity and emissions is roughly linear, and with 176 samples it's the right tool - something more complex would just overfit.

---

## Results

### 2018-2019
Fine. These are inside the training window so no surprise, but the errors are low even for countries I expected to be harder.

### 2020 - the interesting failure
Every country dropped sharply because of COVID lockdowns. The model had never seen anything like that so it predicted much higher values. This isn't really a bug - a trend-based model genuinely cannot predict a global pandemic. It's a good reminder that good metrics on historical data don't mean the model is robust to things it hasn't seen.

### 2022-2025
Uneven. China and India recovered faster than the pre-2020 trend would suggest, so the model underestimates them. Germany and France are much more stable and the predictions hold up better.

### General takeaway
GDP is the strongest predictor by a clear margin, which matches what I'd read before starting. The countries that are hardest to predict are the ones changing fastest structurally - which also makes intuitive sense.

---

## Charts generated

| File | When | What |
|---|---|---|
| `eda.png` | Startup with `run_eda=True` | Trends, correlation matrix, GDP vs CO2 scatter |
| `residuals.png` | Every training run | Predicted vs actual, residuals vs predicted |
| `feature_importance.png` | Every training run | GDP, Population, Year coefficients |
| `predictions_{year}.png` | Every option 2 run | Predicted emissions + predicted vs actual |

Files are overwritten each run - rename if you want to keep them.

---

## What I'd add with more time

- `RandomForestPredictor` extending `BasePredictor` - curious whether it handles the COVID year better
- Renewable energy share as a feature - probably explains some of the Germany/UK decoupling from GDP
- A simple web interface instead of the CLI

---

*Andrea Gjoreska, 2026*
