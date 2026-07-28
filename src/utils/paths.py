from pathlib import Path

#########################################################
# Project Root
#########################################################

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#########################################################
# Configuration
#########################################################

CONFIG_DIR = PROJECT_ROOT / "config"

#########################################################
# Data
#########################################################

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PARTITIONS_DIR = DATA_DIR / "partitions"

#########################################################
# Experiments
#########################################################

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

#########################################################
# Results
#########################################################

RESULTS_DIR = PROJECT_ROOT / "results"
CSV_RESULTS_DIR = RESULTS_DIR / "csv"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

#########################################################
# Documentation
#########################################################

DOCS_DIR = PROJECT_ROOT / "docs"