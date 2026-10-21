"""Data loading and preprocessing utilities."""

import logging
from typing import Tuple

import duckdb
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


def load_data(db_path: str, expected_cols: list = None) -> pd.DataFrame:
    """Load joined Features and EBSDFeatures tables from DuckDB.

    Parameters
    ----------
    db_path : str
        Path to the DuckDB database file.
    expected_cols : list, optional
        Columns that must be present in the result. Defaults to
        config.ORIENTATION_COLS + [config.MIS2MEAN_COL].

    Returns
    -------
    pd.DataFrame
        DataFrame containing all columns from Features plus selected
        orientation columns from EBSDFeatures.

    Raises
    ------
    RuntimeError
        If the database query fails.
    ValueError
        If expected orientation columns are missing.
    """
    if expected_cols is None:
        expected_cols = config.ORIENTATION_COLS + [config.MIS2MEAN_COL]

    query = """
        SELECT
            f.*,
            e.ori_q0,
            e.ori_q1,
            e.ori_q2,
            e.ori_q3,
            e.ebsd_mis2mean,
            e.match_distance_um
        FROM Features AS f
        JOIN EBSDFeatures AS e
            ON f.sample_id = e.sample_id
    """
    try:
        con = duckdb.connect(database=db_path, read_only=True)
        df = con.execute(query).fetchdf()
        con.close()
    except Exception as exc:
        raise RuntimeError(f"Failed to load data from {db_path}: {exc}") from exc

    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        actual = list(df.columns)
        raise ValueError(
            f"Missing expected columns after loading data: {missing}\n"
            f"Actual columns present: {actual}"
        )

    logger.info(f"Loaded {len(df)} rows from {db_path}.")
    return df


def handle_missing_values(
    df: pd.DataFrame, cols: list
) -> Tuple[pd.DataFrame, int]:
    """Drop rows with NaN in specified columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    cols : list
        Columns to check for missing values.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        Cleaned DataFrame and number of dropped rows.
    """
    missing_before = df[cols].isna().any(axis=1).sum()
    df_clean = df.dropna(subset=cols).reset_index(drop=True)
    dropped = missing_before
    if dropped > 0:
        logger.warning(
            f"Dropped {dropped} rows due to missing values in {cols}."
        )
    else:
        logger.info("No missing values detected in specified columns.")
    return df_clean, dropped


def detect_outliers_iqr(
    df: pd.DataFrame, cols: list, factor: float = 1.5
) -> pd.DataFrame:
    """Detect outliers using the IQR method.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    cols : list
        Numeric columns to inspect.
    factor : float, optional
        IQR multiplier (default 1.5).

    Returns
    -------
    pd.DataFrame
        Boolean mask with True indicating an outlier.
    """
    mask = pd.DataFrame(False, index=df.index, columns=cols)
    for col in cols:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask[col] = (df[col] < lower) | (df[col] > upper)
    return mask


def normalize_composition(df, element_cols=None):
    """Normalize element columns so that each row sums to 100.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    element_cols : list, optional
        List of composition column names. Defaults to config.ELEMENT_COLS.

    Returns
    -------
    pd.DataFrame
        DataFrame with normalized composition columns.
    """
    if element_cols is None:
        element_cols = config.ELEMENT_COLS
    df = df.copy()
    comp = df[element_cols].to_numpy(dtype=float)
    row_sums = comp.sum(axis=1, keepdims=True)
    # Avoid division by zero
    row_sums[row_sums == 0] = 1.0
    comp_norm = comp / row_sums * 100.0
    for i, col in enumerate(element_cols):
        df[col] = comp_norm[:, i]
    logger.info(f"Normalized composition columns {element_cols} to sum=100.")
    return df


def clr_transform(
    df: pd.DataFrame,
    element_cols: list = None,
    pseudo_count: float = None,
) -> pd.DataFrame:
    """Apply centered log-ratio (clr) transformation to composition columns.

    clr(C_i) = ln(C_i / geometric_mean(C))

    If any element content is <= 0, ``pseudo_count`` is added to all
    element columns before transformation.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    element_cols : list, optional
        List of composition column names. Defaults to config.ELEMENT_COLS.
    pseudo_count : float, optional
        Small constant added to avoid non-positive values.
        Defaults to config.PSEUDO_COUNT.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional ``clr_*`` columns.
    """
    if element_cols is None:
        element_cols = config.ELEMENT_COLS
    if pseudo_count is None:
        pseudo_count = config.PSEUDO_COUNT

    df = df.copy()
    # Verify columns exist
    missing = [c for c in element_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing composition columns: {missing}")

    comp = df[element_cols].to_numpy(dtype=float)
    if np.any(comp <= 0):
        logger.info(
            f"Non-positive values found in {element_cols}; "
            f"adding pseudo_count={pseudo_count}."
        )
        comp = comp + pseudo_count

    gmean = np.exp(np.mean(np.log(comp), axis=1, keepdims=True))
    clr_vals = np.log(comp / gmean)

    clr_names = [f"clr_{c.lower()}" for c in element_cols]
    for name, vec in zip(clr_names, clr_vals.T):
        df[name] = vec

    logger.info(f"Added clr columns: {clr_names}.")
    return df


def save_intermediate(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to Parquet as an intermediate result.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : str
        Output file path (should end with .parquet).
    """
    try:
        df.to_parquet(path, index=False)
        logger.info(f"Saved intermediate data to {path}.")
    except Exception as exc:
        logger.error(f"Failed to save intermediate data to {path}: {exc}")
        raise
