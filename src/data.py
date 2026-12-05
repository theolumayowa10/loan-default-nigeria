"""Load the SuperLender (Data Science Nigeria) loan data.

Source: Zindi, "Data Science Nigeria Challenge #1: Loan Default Prediction"
https://zindi.africa/competitions/data-science-nigeria-challenge-1-loan-default-prediction/data

Zindi's rules do not allow the data to be republished, so it is NOT included in this
repository. Download the archive from Zindi (free account, accept the terms) and unzip it
into data/raw/. The loader accepts either the extracted CSVs or the original zips.

Only the *training* files carry the target, so they are the modelling dataset here.
"""
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILES = {"perf": "trainperf", "demo": "traindemographics", "prev": "trainprevloans"}
DATES = {
    "perf": ["approveddate", "creationdate"],
    "demo": ["birthdate"],
    "prev": ["approveddate", "creationdate", "closeddate", "firstduedate", "firstrepaiddate"],
}


def _find(stem: str, raw: Path) -> pd.DataFrame:
    hits = sorted(raw.rglob(f"{stem}.csv"))
    if hits:
        return pd.read_csv(hits[0])
    for z in sorted(raw.rglob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if Path(name).name == f"{stem}.csv":
                    with zf.open(name) as f:
                        return pd.read_csv(f)
    raise FileNotFoundError(
        f"{stem}.csv not found under {raw}. Download the data from Zindi "
        "(see README) and unzip it into data/raw/."
    )


def load_tables(raw: Path = RAW) -> dict:
    """Return {'perf', 'demo', 'prev'} DataFrames with parsed dates."""
    out = {}
    for key, stem in FILES.items():
        df = _find(stem, raw)
        df.columns = [c.strip().lower() for c in df.columns]
        for col in DATES[key]:
            if col in df:
                df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")
        out[key] = df
    return out


if __name__ == "__main__":
    t = load_tables()
    for k, v in t.items():
        print(k, v.shape)
    print(t["perf"]["good_bad_flag"].value_counts(normalize=True))
