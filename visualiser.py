"""
visualiser.py - Visualiser class
Andrea Gjoreska, 2026

All chart generation is here, completely separate from the model.
The visualiser doesn't know how predictions were made.
Charts are saved as PNGs and closed immediately after saving to avoid
memory buildup if you run many predictions in one session.
Note: files are overwritten on each run - rename them if you want to keep
results from multiple years side by side.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


class Visualiser:
    """
    Generates and saves prediction charts for the CO2 predictor.

    Methods:
      plot_year_predictions   - side-by-side predicted vs actual for a given year
      plot_residuals          - residual scatter for the held-out evaluation set
      plot_feature_importance - bar chart of the three main regression coefficients
    """

    OUTPUT_DIR = "."

    @staticmethod
    def plot_year_predictions(results: list, year: int) -> None:
        """
        Save a prediction chart for a given year.

        results: list of dicts with keys 'Country', 'Predicted_CO2', 'Actual_CO2'
        year:    the year being visualised (used in title and filename)

        Output file: predictions_{year}.png
        Overwrites any existing file with the same name.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'CO2 Emissions Predictions for {year}', fontsize=14, fontweight='bold')

        # sort by predicted value
        sorted_results = sorted(results, key=lambda x: x['Predicted_CO2'], reverse=True)
        countries   = [r['Country']       for r in sorted_results]
        predictions = [r['Predicted_CO2'] for r in sorted_results]

        # left panel - horizontal bar chart of predicted emissions
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.85, len(countries)))
        ax1.barh(countries, predictions, color=colors)
        ax1.set_xlabel('Predicted CO2 (million metric tons)', fontsize=11)
        ax1.set_title('Predicted Emissions by Country', fontsize=12)
        ax1.grid(axis='x', alpha=0.3)

        # right panel - predicted vs actual grouped bar
        has_actual = any(r['Actual_CO2'] is not None for r in results)

        if has_actual:
            with_actual = [r for r in results if r['Actual_CO2'] is not None]
            c_names = [r['Country']       for r in with_actual]
            preds   = [r['Predicted_CO2'] for r in with_actual]
            actuals = [r['Actual_CO2']    for r in with_actual]

            x, w = np.arange(len(c_names)), 0.35
            ax2.bar(x - w / 2, preds,   w, label='Predicted', alpha=0.85, color='steelblue')
            ax2.bar(x + w / 2, actuals, w, label='Actual',    alpha=0.85, color='darkorange')
            ax2.set_ylabel('CO2 Emissions (million metric tons)', fontsize=11)
            ax2.set_title(f'Predicted vs Actual for {year}', fontsize=12)
            ax2.set_xticks(x)
            ax2.set_xticklabels(c_names, rotation=45, ha='right')
            ax2.legend()
            ax2.grid(axis='y', alpha=0.3)
        else:
            # year outside the dataset range - nothing to compare against
            ax2.text(
                0.5, 0.5,
                f'No actual data available for {year}\n(outside dataset range: 2015–2025)',
                ha='center', va='center', transform=ax2.transAxes, fontsize=12
            )
            ax2.axis('off')

        plt.tight_layout()
        out_path = os.path.join(Visualiser.OUTPUT_DIR, f'predictions_{year}.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Chart saved: {out_path}")

    @staticmethod
    def plot_residuals(y_actual: list, y_pred: list, label: str = "Held-out set") -> None:
        """
        Save a residual analysis chart for the linear model evaluation.

        Plots:
          Left  - predicted vs actual scatter with a perfect-fit reference line
          Right - residuals vs predicted values (should look like random noise
                  if the model assumptions hold)

        Output file: residuals.png
        """
        y_actual  = np.array(y_actual)
        y_pred    = np.array(y_pred)
        residuals = y_actual - y_pred

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle(
            f'Residual Analysis — Linear Regression ({label})',
            fontsize=13, fontweight='bold'
        )

        # left - predicted vs actual
        mn = min(y_actual.min(), y_pred.min())
        mx = max(y_actual.max(), y_pred.max())
        ax1.scatter(y_actual, y_pred, alpha=0.7, color='steelblue',
                    edgecolors='white', linewidths=0.5)
        ax1.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect prediction')
        ax1.set_xlabel('Actual CO2 (million metric tons)', fontsize=11)
        ax1.set_ylabel('Predicted CO2 (million metric tons)', fontsize=11)
        ax1.set_title('Predicted vs Actual', fontsize=12)
        ax1.legend()
        ax1.grid(alpha=0.3)

        # right - residuals vs predicted
        ax2.scatter(y_pred, residuals, alpha=0.7, color='darkorange',
                    edgecolors='white', linewidths=0.5)
        ax2.axhline(0, color='red', linestyle='--', linewidth=1.5)
        ax2.set_xlabel('Predicted CO2 (million metric tons)', fontsize=11)
        ax2.set_ylabel('Residual (Actual − Predicted)', fontsize=11)
        ax2.set_title('Residuals vs Predicted', fontsize=12)
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(Visualiser.OUTPUT_DIR, 'residuals.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Residual chart saved: {out_path}")

    @staticmethod
    def plot_feature_importance(coef_dict: dict) -> None:
        """
        Save a bar chart of the three main regression coefficients (GDP, Population, Year).
        Country dummies are intercept shifts so they're excluded here - their effect
        is implicit in the country-level predictions.

        coef_dict: {'GDP': float, 'Population': float, 'Year': float}
        Output file: feature_importance.png
        """
        features = list(coef_dict.keys())
        values   = list(coef_dict.values())
        colors   = ['steelblue' if v >= 0 else 'darkorange' for v in values]

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.barh(features, values, color=colors, alpha=0.85)

        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlabel('Regression Coefficient', fontsize=11)
        ax.set_title(
            'Feature Coefficients — Linear Regression\n'
            '(excludes country dummies; those shift the intercept per country)',
            fontsize=11
        )
        ax.grid(axis='x', alpha=0.3)

        spread = max(abs(v) for v in values)
        for bar, val in zip(bars, values):
            ax.text(
                val + spread * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}',
                va='center', fontsize=10
            )

        plt.tight_layout()
        out_path = os.path.join(Visualiser.OUTPUT_DIR, 'feature_importance.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Feature importance chart saved: {out_path}")
