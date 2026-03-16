"""
co2_predictor.py - CO2Predictor class
Andrea Gjoreska, 2026

The actual prediction logic. Extends BasePredictor with a linear
regression model.

I used linear regression here because the relationship between GDP/population
and emissions is roughly linear, and with 176 samples anything more complex
would just overfit.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

from base_predictor import BasePredictor
from visualiser import Visualiser


class CO2Predictor(BasePredictor):
    """
    Linear regression CO2 predictor.

    Features used:
      - GDP (billions USD)
      - Population (millions)
      - Year
      - Country (one-hot encoded - gives each country its own baseline offset)

    Training split: 2015–2022 for fitting, 2023–2025 held out for evaluation.
    This simulates predicting near-future years from historical trends.
    """

    GDP_GROWTH_RATE  = 0.02    # +2% per year
    POP_GROWTH_RATE  = 0.005   # +0.5% per year
    TRAIN_CUTOFF_YEAR = 2022

    def __init__(self):
        super().__init__()
        self.model        = LinearRegression()
        self.feature_cols = None
        self._y_test_actual = []
        self._y_test_pred   = []

    def train(self, data: pd.DataFrame) -> None:
        """
        Train on years up to TRAIN_CUTOFF_YEAR, evaluate on the rest, then
        generate residual and feature importance charts.

        drop_first=False in get_dummies keeps all country columns so every
        country has an explicit dummy - not relative to a reference country.
        """
        self.data = data

        train_data = data[data['Year'] <= self.TRAIN_CUTOFF_YEAR].copy()
        test_data  = data[data['Year'] >  self.TRAIN_CUTOFF_YEAR].copy()

        # one-hot encode country column
        train_enc    = pd.get_dummies(train_data, columns=['Country'], drop_first=False)
        country_cols  = [c for c in train_enc.columns if c.startswith('Country_')]
        self.feature_cols = ['GDP', 'Population', 'Year'] + country_cols

        X_train = train_enc[self.feature_cols].values
        y_train = train_data['CO2_emissions'].values

        self.model.fit(X_train, y_train)
        self.is_trained = True

        print(f"Model trained on 2015–{self.TRAIN_CUTOFF_YEAR} "
              f"({len(train_data)} samples, {len(country_cols)} countries).")

        if not test_data.empty:
            test_enc = pd.get_dummies(test_data, columns=['Country'], drop_first=False)
            for col in self.feature_cols:
                if col not in test_enc.columns:
                    test_enc[col] = 0

            X_test = test_enc[self.feature_cols].values
            y_test = test_data['CO2_emissions'].values
            y_pred = self.model.predict(X_test)

            self._y_test_actual = list(y_test)
            self._y_test_pred   = list(y_pred)

            mae = mean_absolute_error(y_test, y_pred)
            r2  = r2_score(y_test, y_pred)

            print(f"Held-out evaluation (2023–2025) → R²: {r2:.3f} | MAE: {mae:.0f} Mt")

            # save residual chart and feature importance
            Visualiser.plot_residuals(
                y_test, y_pred,
                label=f"2023–2025 held-out ({len(y_test)} samples)"
            )
            self._plot_feature_importance()

        # cross-validation summary
        cv = self.cross_validate()
        print(f"\nLeave-one-year-out CV → R²: {cv['r2_mean']:.3f} ± {cv['r2_std']:.3f}"
              f"  |  MAE: {cv['mae_mean']:.0f} ± {cv['mae_std']:.0f} Mt")

    def predict(self, country: str, year: int, gdp: float, population: float) -> float:
        """
        Core prediction - returns a single float (million metric tons of CO2).
        """
        self._check_trained()
        X = self._build_input(country, year, gdp, population)
        return self.model.predict(X)[0]

    def cross_validate(self) -> dict:
        """
        Leave-one-year-out cross-validation.
        For each year in the dataset, train on all other years and predict that year.
        This gives a more robust picture of generalisation than a single train/test split.

        Returns mean and std of R² and MAE across all folds.
        """
        self._check_trained()
        years = sorted(self.data['Year'].unique())
        r2_scores, mae_scores = [], []

        for held_year in years:
            tr = self.data[self.data['Year'] != held_year].copy()
            te = self.data[self.data['Year'] == held_year].copy()

            tr_enc = pd.get_dummies(tr, columns=['Country'], drop_first=False)
            c_cols = [c for c in tr_enc.columns if c.startswith('Country_')]
            f_cols = ['GDP', 'Population', 'Year'] + c_cols

            te_enc = pd.get_dummies(te, columns=['Country'], drop_first=False)
            for col in f_cols:
                if col not in te_enc.columns:
                    te_enc[col] = 0

            m = LinearRegression()
            m.fit(tr_enc[f_cols].values, tr['CO2_emissions'].values)
            y_pred = m.predict(te_enc[f_cols].values)
            y_true = te['CO2_emissions'].values

            r2_scores.append(r2_score(y_true, y_pred))
            mae_scores.append(mean_absolute_error(y_true, y_pred))

        return {
            'r2_mean':  np.mean(r2_scores),
            'r2_std':   np.std(r2_scores),
            'mae_mean': np.mean(mae_scores),
            'mae_std':  np.std(mae_scores),
            'per_year': list(zip(years, r2_scores, mae_scores))
        }

    def estimate_future_inputs(self, country: str, year: int):
        """
        Extrapolate GDP and population forward from the most recent known values.
        Returns (gdp, population) as floats.
        """
        self._check_trained()
        country_data = self.data[self.data['Country'] == country]
        latest       = country_data.loc[country_data['Year'].idxmax()]
        years_ahead  = year - latest['Year']

        gdp = latest['GDP']        * (1 + self.GDP_GROWTH_RATE) ** years_ahead
        pop = latest['Population'] * (1 + self.POP_GROWTH_RATE) ** years_ahead
        return gdp, pop

    def get_actual(self, country: str, year: int):
        """
        Return the actual CO2 value for a given country/year if it's in the dataset.
        Returns None for years not covered.
        """
        self._check_trained()
        row = self.data[
            (self.data['Country'] == country) &
            (self.data['Year']    == year)
        ]
        return row.iloc[0]['CO2_emissions'] if not row.empty else None

    def get_countries(self) -> list:
        """Return the sorted list of countries present in the training data."""
        self._check_trained()
        return sorted(self.data['Country'].unique())

    def _build_input(self, country: str, year: int, gdp: float, population: float) -> np.ndarray:
        """
        Build a single-row feature array matching the training feature structure.
        Country encoding must be identical to what was used during training -
        that's why I store self.feature_cols at fit time.
        """
        row = {'GDP': gdp, 'Population': population, 'Year': year}
        for col in self.feature_cols:
            if col.startswith('Country_'):
                row[col] = 1 if col.replace('Country_', '') == country else 0
        return pd.DataFrame([row])[self.feature_cols].values

    def _plot_feature_importance(self) -> None:
        """
        Pull out GDP, Population, and Year coefficients and hand them to the Visualiser.
        Country dummy coefficients represent per-country intercept shifts - useful
        internally but less interpretable in a bar chart, so excluded here.
        """
        coef_map = dict(zip(self.feature_cols, self.model.coef_))
        numeric_coefs = {
            'GDP':        coef_map.get('GDP', 0),
            'Population': coef_map.get('Population', 0),
            'Year':       coef_map.get('Year', 0),
        }
        Visualiser.plot_feature_importance(numeric_coefs)
