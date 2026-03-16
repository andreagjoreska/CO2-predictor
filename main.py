"""
main.py - entry point
Andrea Gjoreska, 2026

This is the only file that needs to be run.
To swap the model, replace CO2Predictor() with any other BasePredictor subclass.
Set run_eda=True to generate an exploratory analysis chart (eda.png) on startup.
"""

from co2_app import CO2App
from co2_predictor import CO2Predictor

if __name__ == "__main__":
    app = CO2App(
        data_filepath="co2_data.csv",
        predictor=CO2Predictor(),
        run_eda=False   # set True to generate eda.png on startup
    )
    app.run()
