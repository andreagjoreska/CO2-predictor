"""
base_predictor.py - BasePredictor abstract class
Andrea Gjoreska, 2026

Abstract base that every predictor must implement.
The point is that CO2App only interacts with BasePredictor -
it doesn't care whether the model is linear regression,
random forest, or anything else. I can swap the subclass at the entry point
and the rest of the app stays untouched.
"""

import pandas as pd
from abc import ABC, abstractmethod


class BasePredictor(ABC):
    """
    Abstract base class for all CO2 emission predictors.

    Subclasses must implement:
      - train(data) - train the model
      - predict(country, year, gdp, pop) - return a float prediction
    """

    def __init__(self):
        self.is_trained = False
        self.data = None

    @abstractmethod
    def train(self, data: pd.DataFrame) -> None:
        """Train the model on the provided dataset."""
        pass

    @abstractmethod
    def predict(self, country: str, year: int, gdp: float, population: float) -> float:
        """Return a CO2 prediction in million metric tons."""
        pass

    def _check_trained(self):
        """
        Raises an error if it is called before training.
        Every method that needs a trained model should call this first.
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet. Call train() first.")
