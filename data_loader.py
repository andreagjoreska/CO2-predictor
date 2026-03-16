"""
data_loader.py - DataLoader class
Andrea Gjoreska, 2026

Handles loading, validating, and summarising the CSV file.
I kept this as its own class so if I ever switch data source
(an API instead of a CSV), nothing else needs to change.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


class DataLoader:
    """
    Loads CO2 data from a CSV file, does basic validation before
    handing it off to the predictor, and optionally runs a quick EDA.
    Raises descriptive errors if anything looks wrong.
    """

    REQUIRED_COLUMNS = {'Country', 'Year', 'GDP', 'Population', 'CO2_emissions'}

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._data    = None

    def load(self) -> pd.DataFrame:
        """
        Read the CSV, validate columns, check for missing values.
        Returns a DataFrame ready for training.
        """
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Data file '{self.filepath}' not found.\n"
                f"Make sure co2_data.csv is in the same folder as this script."
            )

        df = pd.read_csv(self.filepath)

        missing_cols = self.REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            raise ValueError(f"CSV is missing expected columns: {missing_cols}")

        if df.isnull().any().any():
            raise ValueError("CSV contains missing values - please check the data file.")

        self._data = df
        self._print_summary()
        return df

    def run_eda(self) -> None:
        """
        Generate and save a basic exploratory analysis chart (eda.png).

        Panels:
          Top-left  - CO2 emissions over time per country
          Top-right - Correlation matrix (GDP, Population, Year, CO2)
          Bottom    - Distribution of CO2, GDP, Population
        """
        if self._data is None:
            raise RuntimeError("Call load() before run_eda().")

        df = self._data
        countries = sorted(df['Country'].unique())
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle('Exploratory Data Analysis — CO2 Dataset', fontsize=14, fontweight='bold')

        # top-left: CO2 over time per country
        ax1 = fig.add_subplot(2, 2, 1)
        for country in countries:
            sub = df[df['Country'] == country].sort_values('Year')
            ax1.plot(sub['Year'], sub['CO2_emissions'], marker='o', markersize=3, label=country)
        ax1.set_xlabel('Year', fontsize=10)
        ax1.set_ylabel('CO2 Emissions (Mt)', fontsize=10)
        ax1.set_title('CO2 Emissions Over Time by Country', fontsize=11)
        ax1.legend(fontsize=7, ncol=2)
        ax1.grid(alpha=0.3)

        # top-right: correlation matrix
        ax2 = fig.add_subplot(2, 2, 2)
        corr = df[['GDP', 'Population', 'Year', 'CO2_emissions']].corr()
        im   = ax2.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
        labels = ['GDP', 'Population', 'Year', 'CO2']
        ax2.set_xticks(range(len(labels)))
        ax2.set_yticks(range(len(labels)))
        ax2.set_xticklabels(labels)
        ax2.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax2.text(j, i, f'{corr.iloc[i, j]:.2f}',
                         ha='center', va='center', fontsize=9,
                         color='black' if abs(corr.iloc[i, j]) < 0.7 else 'white')
        plt.colorbar(im, ax=ax2, shrink=0.8)
        ax2.set_title('Correlation Matrix', fontsize=11)

        # bottom-left: CO2 distribution
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.hist(df['CO2_emissions'], bins=20, color='steelblue', alpha=0.8, edgecolor='white')
        ax3.set_xlabel('CO2 Emissions (Mt)', fontsize=10)
        ax3.set_ylabel('Count', fontsize=10)
        ax3.set_title('Distribution of CO2 Emissions', fontsize=11)
        ax3.grid(axis='y', alpha=0.3)

        # bottom-right: GDP vs CO2 scatter coloured by country
        ax4 = fig.add_subplot(2, 2, 4)
        cmap = plt.cm.tab20(range(len(countries)))
        for i, country in enumerate(countries):
            sub = df[df['Country'] == country]
            ax4.scatter(sub['GDP'], sub['CO2_emissions'], label=country,
                        color=cmap[i], alpha=0.8, s=30)
        ax4.set_xlabel('GDP (billions USD)', fontsize=10)
        ax4.set_ylabel('CO2 Emissions (Mt)', fontsize=10)
        ax4.set_title('GDP vs CO2 Emissions', fontsize=11)
        ax4.legend(fontsize=7, ncol=2)
        ax4.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('eda.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("EDA chart saved: eda.png")

    def _print_summary(self):
        """Quick summary printed on load so I can see what came in."""
        df = self._data
        print(f"Loaded {len(df)} rows from '{self.filepath}'")
        print(f"Countries : {sorted(df['Country'].unique())}")
        print(f"Years     : {df['Year'].min()} – {df['Year'].max()}\n")
