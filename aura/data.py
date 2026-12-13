"""Load and clean the FiveThirtyEight college-majors data.

Source: https://github.com/fivethirtyeight/data/tree/master/college-majors
(American Community Survey 2010-2012, recent graduates under 28).

    python -m aura.data            # writes data/majors.csv
    python -m aura.data --download # re-downloads the raw file first
"""

from __future__ import annotations

import argparse
import urllib.request

import numpy as np
import pandas as pd

from aura import DATA

RAW_URL = (
    "https://raw.githubusercontent.com/fivethirtyeight/data/master/"
    "college-majors/recent-grads.csv"
)
RAW_PATH = DATA / "raw" / "recent-grads.csv"
MAJORS_PATH = DATA / "majors.csv"

# The Census names are upper case with the commas stripped out. Title-casing
# covers most of them; these are the ones that read wrong without punctuation.
NAME_OVERRIDES = {
    "ENGINEERING MECHANICS PHYSICS AND SCIENCE": "Engineering Mechanics, Physics and Science",
    "OPERATIONS LOGISTICS AND E-COMMERCE": "Operations, Logistics and E-Commerce",
    "PHARMACY PHARMACEUTICAL SCIENCES AND ADMINISTRATION": "Pharmacy, Pharmaceutical Sciences and Administration",
    "COMPUTER ADMINISTRATION MANAGEMENT AND SECURITY": "Computer Administration, Management and Security",
    "AREA ETHNIC AND CIVILIZATION STUDIES": "Area, Ethnic and Civilization Studies",
    "FRENCH GERMAN LATIN AND OTHER COMMON FOREIGN LANGUAGE STUDIES": "French, German, Latin and Other Common Foreign Language Studies",
    "PHYSICAL FITNESS PARKS RECREATION AND LEISURE": "Physical Fitness, Parks, Recreation and Leisure",
    "FILM VIDEO AND PHOTOGRAPHIC ARTS": "Film, Video and Photographic Arts",
    "NUCLEAR, INDUSTRIAL RADIOLOGY, AND BIOLOGICAL TECHNOLOGIES": "Nuclear, Industrial Radiology and Biological Technologies",
    "ELECTRICAL, MECHANICAL, AND PRECISION TECHNOLOGIES AND PRODUCTION": "Electrical, Mechanical and Precision Technologies and Production",
}
SMALL_WORDS = {"And", "Or", "Of", "In", "The"}


def display_name(raw: str) -> str:
    """Turn a Census major name into something a person would say."""
    if raw in NAME_OVERRIDES:
        return NAME_OVERRIDES[raw]
    words = raw.title().split(" ")
    out = [w.lower() if (i > 0 and w in SMALL_WORDS) else w for i, w in enumerate(words)]
    return " ".join(out)


def download() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RAW_URL, RAW_PATH)


def build() -> pd.DataFrame:
    raw = pd.read_csv(RAW_PATH)
    employed = raw["Employed"].replace(0, np.nan)
    jobs = (raw["College_jobs"] + raw["Non_college_jobs"]).replace(0, np.nan)

    out = pd.DataFrame(
        {
            "code": raw["Major_code"].astype(int),
            "major": raw["Major"].map(display_name),
            "raw_name": raw["Major"],
            "category": raw["Major_category"],
            "earnings_rank": raw["Rank"].astype(int),
            "total_grads": raw["Total"],
            "share_women": raw["ShareWomen"],
            "sample_size": raw["Sample_size"],
            "median_earnings": raw["Median"],
            "p25_earnings": raw["P25th"],
            "p75_earnings": raw["P75th"],
            "unemployment_rate": raw["Unemployment_rate"],
            "college_job_share": raw["College_jobs"] / jobs,
            "low_wage_share": raw["Low_wage_jobs"] / employed,
            "full_time_share": raw["Full_time"] / employed,
            "part_time_share": raw["Part_time"] / employed,
        }
    )
    out = out.sort_values("code").reset_index(drop=True)
    assert out["code"].is_unique and out["major"].is_unique
    return out


def load_majors() -> pd.DataFrame:
    return pd.read_csv(MAJORS_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true", help="re-download the raw CSV")
    args = parser.parse_args()
    if args.download or not RAW_PATH.exists():
        download()
    majors = build()
    majors.to_csv(MAJORS_PATH, index=False)
    print(f"wrote {len(majors)} majors to {MAJORS_PATH.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
