"""Central local CASME II path configuration; never copies or downloads data."""
import os
from pathlib import Path

def cropped_directory():
    return Path(os.environ.get("CASME2_CROPPED_DIR", Path(__file__).resolve().parents[2] / "datasets/casme2/Cropped")).expanduser().resolve()

def dataset_directory():
    return cropped_directory().parent
