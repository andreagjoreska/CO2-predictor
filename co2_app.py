"""
co2_app.py
Andrea Gjoreska, 2026

Orchestrates DataLoader, BasePredictor, and Visualiser.
This class coordinates everything but contains zero model logic
and zero chart logic.

If I want to swap the predictor later (e.g. with RandomForest),
I only have to pass a different BasePredictor subclass to __init__.
"""

from data_loader import DataLoader
from base_predictor import BasePredictor
from visualiser import Visualiser


class CO2App:
    """
    Main application class - wires together the other components.
    """

    def __init__(self, data_filepath: str, predictor: BasePredictor, run_eda: bool = False):
        self.loader    = DataLoader(data_filepath)
        self.predictor = predictor
        self.visualiser = Visualiser()
        self.run_eda   = run_eda

    def run(self):
        """Load data, optionally run EDA, train the model, then start the menu loop."""
        print("\n" + "=" * 60)
        print("  CO2 EMISSIONS PREDICTOR")
        print("=" * 60 + "\n")

        data = self.loader.load()

        if self.run_eda:
            self.loader.run_eda()

        self.predictor.train(data)
        self._menu_loop()

    def _menu_loop(self):
        """Keep showing the menu until the user exits or hits Ctrl+C."""
        while True:
            print("\nOptions:")
            print("  1. Predict CO2 emissions for a specific country and year")
            print("  2. Predict CO2 emissions for all countries (one year)")
            print("  3. Exit")

            try:
                choice = input("\nChoice: ").strip()

                if choice == '1':
                    self._predict_single()
                elif choice == '2':
                    self._predict_all()
                elif choice == '3':
                    print("Bye!")
                    break
                else:
                    print("Please enter 1, 2, or 3.")

            except KeyboardInterrupt:
                print("\nInterrupted.")
                break
            except (ValueError, RuntimeError) as e:
                print(f"Error: {e}")
            except Exception as e:
                print(f"Unexpected error: {e}")

    def _predict_single(self):
        """Option 1 - predict for one country and one year."""
        available = self.predictor.get_countries()
        print(f"\nAvailable countries: {', '.join(available)}")

        country = input("Country: ").strip()
        if country not in available:
            print(f"'{country}' not found in dataset.")
            return

        year = int(input("Year: ").strip())

        use_custom = input("Enter custom GDP/Population? (y/n): ").strip().lower()
        if use_custom == 'y':
            gdp = float(input("GDP in billions USD: ").strip())
            pop = float(input("Population in millions: ").strip())
        else:
            # extrapolate from most recent known values
            gdp, pop = self.predictor.estimate_future_inputs(country, year)

        prediction = self.predictor.predict(country, year, gdp, pop)
        actual     = self.predictor.get_actual(country, year)

        print(f"\n{country} - {year}")
        print("-" * 40)
        print(f"GDP: ${gdp:,.0f}B  |  Population: {pop:.1f}M")
        print(f"Predicted CO2 : {prediction:,.0f} million tons")

        if actual is not None:
            error     = abs(actual - prediction)
            error_pct = (error / actual) * 100
            print(f"Actual CO2    : {actual:,.0f} million tons")
            print(f"Error         : {error:,.0f} Mt ({error_pct:.1f}%)")
        else:
            print("No actual data available for this year.")

    def _predict_all(self):
        """Option 2 - predict all countries for a year, print table, save chart."""
        year = int(input("\nYear: ").strip())

        print(f"\nPredictions for {year}")
        print("=" * 60)
        print(f"\n{'Country':<14} {'Predicted':>12} {'Actual':>12} {'Error':>18}")
        print("-" * 60)

        results = []

        for country in self.predictor.get_countries():
            gdp, pop   = self.predictor.estimate_future_inputs(country, year)
            prediction = self.predictor.predict(country, year, gdp, pop)
            actual     = self.predictor.get_actual(country, year)

            results.append({
                'Country':       country,
                'Predicted_CO2': prediction,
                'Actual_CO2':    actual
            })

            pred_str = f"{prediction:,.0f}"
            if actual is not None:
                actual_str = f"{actual:,.0f}"
                err        = abs(actual - prediction)
                err_str    = f"{err:,.0f} ({(err / actual) * 100:.1f}%)"
            else:
                actual_str = "N/A"
                err_str    = "N/A"

            print(f"{country:<14} {pred_str:>12} {actual_str:>12} {err_str:>18}")

        self.visualiser.plot_year_predictions(results, year)
