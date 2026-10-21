"""Configuration for RHEA data analysis pipeline.

All input paths, column names, analysis parameters, and output directories
are centralized here.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DB_PATH = "../../data/database/UFH1.db"
OUTPUT_DIR = "../../output/analysis"

# Subdirectories under OUTPUT_DIR
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------
ELEMENT_COLS = ["HF", "NB", "TA", "TI", "ZR"]
PROPERTY_COLS = ["H", "M"]
ORIENTATION_COLS = ["ori_q0", "ori_q1", "ori_q2", "ori_q3"]
SPATIAL_COLS = ["RelX", "RelY"]

# Derived clr column names (auto-generated from ELEMENT_COLS)
CLR_COLS = [f"clr_{c.lower()}" for c in ELEMENT_COLS]

# ---------------------------------------------------------------------------
# Statistical / analysis parameters
# ---------------------------------------------------------------------------
BOOTSTRAP_N = 1000
PERMUTATION_N = 1000
MAX_PAIRS = 500_000
RANDOM_SEED = 42

# Orientation difference thresholds (degree)
THETA_LIST = [2, 5, 10]

# Composition distance bottom quantile thresholds
COMPOSITION_QUANTILES = [0.10, 0.20, 0.30]

# Minimum pair count for stable statistics
MIN_PAIRS_FOR_STATS = 500

# Pseudo count for clr transform when element content is zero or negative
PSEUDO_COUNT = 1e-6

# IQR multiplier for outlier detection
OUTLIER_IQR_FACTOR = 1.5

# EBSD mis2mean column name
MIS2MEAN_COL = "ebsd_mis2mean"

# ---------------------------------------------------------------------------
# Plotting parameters
# ---------------------------------------------------------------------------
DPI = 300
FIGURE_FORMATS = ["png", "pdf"]

# ---------------------------------------------------------------------------
# Helper to ensure directory tree exists
# ---------------------------------------------------------------------------
def ensure_output_dirs():
    """Create output subdirectories if they do not exist."""
    for d in (TABLES_DIR, FIGURES_DIR, REPORTS_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)
