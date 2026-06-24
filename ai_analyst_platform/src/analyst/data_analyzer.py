"""
Data Analyzer
-------------
Pandas-based analysis layer. Accepts CSV/JSON data and produces:
  - Descriptive statistics
  - Trend detection
  - Anomaly flags (IQR-based)
  - Correlation matrix
  - Formatted summaries for LLM context

Usage:
    analyzer = DataAnalyzer()
    analyzer.load_csv("data/sales.csv")
    stats = analyzer.describe()
    trends = analyzer.detect_trends("revenue")
    anomalies = analyzer.flag_anomalies("revenue")
    print(analyzer.summary())
"""

import json
import logging
from io import StringIO
from typing import Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataAnalyzer:
    """Wraps a pandas DataFrame with analyst-friendly methods."""

    def __init__(self):
        self._df: Optional[pd.DataFrame] = None
        self._name: str = "dataset"

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_csv(self, path: str, **kwargs) -> "DataAnalyzer":
        self._df = pd.read_csv(path, **kwargs)
        self._name = path.split("/")[-1]
        logger.info(f"Loaded CSV: {self._name} → {self._df.shape}")
        return self

    def load_json(self, data: Union[str, list, dict]) -> "DataAnalyzer":
        if isinstance(data, str):
            self._df = pd.read_json(StringIO(data))
        else:
            self._df = pd.DataFrame(data)
        logger.info(f"Loaded JSON data → {self._df.shape}")
        return self

    def load_dataframe(self, df: pd.DataFrame, name: str = "dataframe") -> "DataAnalyzer":
        self._df = df.copy()
        self._name = name
        return self

    def _require_data(self):
        if self._df is None:
            raise RuntimeError("No data loaded. Call load_csv() or load_json() first.")

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------

    def describe(self) -> dict:
        self._require_data()
        numeric = self._df.select_dtypes(include="number")
        desc = numeric.describe(percentiles=[0.25, 0.5, 0.75]).to_dict()
        return desc

    def shape(self) -> dict:
        self._require_data()
        return {"rows": self._df.shape[0], "columns": self._df.shape[1]}

    def dtypes(self) -> dict:
        self._require_data()
        return {col: str(dtype) for col, dtype in self._df.dtypes.items()}

    def missing(self) -> dict:
        self._require_data()
        counts = self._df.isnull().sum()
        return {col: int(n) for col, n in counts.items() if n > 0}

    # ------------------------------------------------------------------
    # Trend detection
    # ------------------------------------------------------------------

    def detect_trends(self, column: str) -> dict:
        """
        Detects linear trend in a numeric column using least-squares.
        Returns slope, direction, and percent change.
        """
        self._require_data()
        if column not in self._df.columns:
            return {"error": f"Column '{column}' not found."}

        series = self._df[column].dropna().reset_index(drop=True)
        if len(series) < 2:
            return {"error": "Not enough data points."}

        x = np.arange(len(series), dtype=float)
        slope = float(np.polyfit(x, series.values.astype(float), 1)[0])
        pct_change = float((series.iloc[-1] - series.iloc[0]) / (abs(series.iloc[0]) + 1e-9) * 100)

        return {
            "column": column,
            "slope": round(slope, 4),
            "direction": "upward" if slope > 0 else "downward" if slope < 0 else "flat",
            "pct_change_first_to_last": round(pct_change, 2),
            "first_value": float(series.iloc[0]),
            "last_value": float(series.iloc[-1]),
        }

    # ------------------------------------------------------------------
    # Anomaly detection (IQR method)
    # ------------------------------------------------------------------

    def flag_anomalies(self, column: str, multiplier: float = 1.5) -> dict:
        """
        Returns rows where *column* is below Q1 - k*IQR or above Q3 + k*IQR.
        """
        self._require_data()
        if column not in self._df.columns:
            return {"error": f"Column '{column}' not found."}

        series = self._df[column].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr

        mask = (self._df[column] < lower) | (self._df[column] > upper)
        anomaly_df = self._df[mask]

        return {
            "column": column,
            "lower_bound": round(float(lower), 4),
            "upper_bound": round(float(upper), 4),
            "anomaly_count": int(mask.sum()),
            "anomaly_rows": anomaly_df.head(10).to_dict(orient="records"),
        }

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------

    def correlations(self) -> dict:
        self._require_data()
        numeric = self._df.select_dtypes(include="number")
        corr = numeric.corr().round(3)
        return corr.to_dict()

    # ------------------------------------------------------------------
    # LLM-ready summary
    # ------------------------------------------------------------------

    def summary(self, max_rows: int = 5) -> str:
        """Return a compact text summary suitable for inserting into an LLM prompt."""
        self._require_data()
        lines = [
            f"Dataset: {self._name}",
            f"Shape: {self._df.shape[0]} rows × {self._df.shape[1]} columns",
            f"Columns: {', '.join(self._df.columns.tolist())}",
        ]

        missing = self.missing()
        if missing:
            lines.append(f"Missing values: {missing}")

        numeric = self._df.select_dtypes(include="number")
        if not numeric.empty:
            lines.append("\nNumeric summary:")
            lines.append(numeric.describe().round(2).to_string())

        lines.append(f"\nFirst {max_rows} rows:")
        lines.append(self._df.head(max_rows).to_string(index=False))

        return "\n".join(lines)

    @property
    def df(self) -> pd.DataFrame:
        self._require_data()
        return self._df
