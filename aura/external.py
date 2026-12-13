"""Two outside datasets and the crosswalks that connect them to the 173 majors.

    python -m aura.external   # raw downloads -> tidy CSVs in data/external/

1. YouGov, "College Majors" survey, 19-30 December 2022, 2,000 US adult
   citizens. Each respondent rated a random 15 of 40 majors on how interesting
   they would find it, whether it leads to above-average earnings, and whether
   it makes a person more well-rounded.
   https://yougov.com/en-us/articles/45458-americans-rankings-40-college-majors-poll
2. Federal Reserve Bank of New York, "The Labor Market for Recent College
   Graduates", outcomes by major, 73 majors, figures for 2024 (American
   Community Survey), released 4 February 2026.
   https://www.newyorkfed.org/research/college-labor-market

The raw files are not redistributed here. Put them in data/raw/yougov/ and
data/raw/nyfed/ (file names below) and run this module; the YouGov step needs
`pdftotext` from poppler.

Both crosswalks were written from the major names alone, before any
comparison with the aura ratings was computed. A census major is left out of
a crosswalk when its place is not clear from the name, rather than guessed.
"""

from __future__ import annotations

import re
import subprocess

import pandas as pd

from aura import DATA
from aura.data import load_majors

EXTERNAL = DATA / "external"
YOUGOV_PDF = DATA / "raw" / "yougov" / "results_College_Majors.pdf"
NYFED_CSV = DATA / "raw" / "nyfed" / "college-labor-outcomes-by-major-data.csv"

# YouGov label -> census major codes. Specific labels take the census majors
# that name the same subject. Broad labels (Art, Biology, Business, Education,
# Engineering, Psychology) take the rest of that family. "Data science" has no
# counterpart in the 2010 census list.
YOUGOV_MAP: dict[str, list[int]] = {
    "Anthropology": [5502],
    "Architecture": [1401],
    "Art": [6000, 6007, 6099, 6004],
    "Biology": [3600, 3601, 3602, 3603, 3604, 3605, 3606, 3607, 3608, 3609, 3611, 3699],
    "Business": [6200, 6202, 6203, 6204, 6205, 6209, 6210, 6211, 6212, 6299],
    "Chemistry": [5003],
    "Civil engineering": [2406],
    "Communications": [1901, 1903],
    "Computer science": [2102],
    "Criminal justice": [5301, 5503],
    "Data science": [],
    "Earth sciences": [5004, 5005, 5002, 5006],
    "Economics": [5501],
    "Education": [2300, 2301, 2303, 2304, 2305, 2306, 2307, 2308, 2309, 2310, 2311, 2312, 2313, 2314, 2399],
    "Engineering": [2400, 2401, 2402, 2403, 2404, 2405, 2407, 2409, 2410, 2411, 2412, 2413, 2415, 2416, 2417, 2418, 2419, 2499, 5008],
    "English": [3301, 3302],
    "Electrical engineering": [2408],
    "Environmental science": [1301],
    "Finance and accounting": [6201, 6207],
    "Foreign languages": [2602, 2603],
    "History": [6402, 6403],
    "International relations": [5505],
    "Kinesiology and physical therapy": [4101, 6109],
    "Liberal arts": [3401, 3402],
    "Marketing": [6206],
    "Mathematics": [3700, 3701],
    "Mechanical engineering": [2414],
    "Nursing": [6107],
    "Nutrition": [4002],
    "Performing arts": [6001, 6002],
    "Philosophy": [4801],
    "Physics": [5007],
    "Political science": [5506],
    "Psychology": [5200, 5201, 5202, 5203, 5205, 5206, 5299],
    "Public health": [6110],
    "Religious studies": [4901],
    "Social work": [5404, 5403],
    "Sociology": [5507],
    "Speech/language pathology": [6102],
    "Statistics": [3702],
}  # fmt: skip

# New York Fed label -> census major codes. The Fed groups the same census
# majors into 73 categories but the page does not publish the grouping, so
# this is a reconstruction from names. "Business Analytics" is left empty
# because it is not clear which census majors it covers.
NYFED_MAP: dict[str, list[int]] = {
    "Agriculture": [1100, 1101, 1102, 1199],
    "Animal and Plant Sciences": [1103, 1105, 1106],
    "Environmental Studies": [1301, 1302, 1303],
    "Architecture": [1401],
    "Ethnic Studies": [1501],
    "Communications": [1901],
    "Journalism": [1902],
    "Mass Media": [1903],
    "Advertising and Public Relations": [1904],
    "Information Systems & Management": [2100, 2105, 2106, 2107],
    "Computer Science": [2102],
    "General Education": [2300],
    "Early Childhood Education": [2307],
    "Elementary Education": [2304],
    "Secondary Education": [2309],
    "Special Education": [2310],
    "Miscellaneous Education": [2399, 2301, 2303, 2312],
    "General Engineering": [2400],
    "Aerospace Engineering": [2401],
    "Chemical Engineering": [2405],
    "Civil Engineering": [2406],
    "Computer Engineering": [2407],
    "Electrical Engineering": [2408],
    "Industrial Engineering": [2412],
    "Mechanical Engineering": [2414],
    "Miscellaneous Engineering": [2499, 2402, 2403, 2404, 2409, 2410, 2411, 2413, 2415, 2416, 2417, 2418, 2419],
    "Foreign Language": [2601, 2602, 2603],
    "Family and Consumer Sciences": [2901],
    "English Language": [3301, 3302],
    "Liberal Arts": [3401, 3402],
    "Biology": [3600],
    "Biochemistry": [3601],
    "Miscellaneous Biological Science": [3602, 3604, 3605, 3606, 3608, 3609, 3611, 3699],
    "Mathematics": [3700, 3701, 3702],
    "Interdisciplinary Studies": [4000],
    "Nutrition Sciences": [4002],
    "Leisure and Hospitality": [4101, 6211],
    "Philosophy": [4801],
    "Theology and Religion": [4901],
    "Chemistry": [5003],
    "Earth Sciences": [5004, 5005, 5002, 5006],
    "Physics": [5007],
    "Miscellaneous Physical Sciences": [5000, 5098],
    "Psychology": [5200, 5201, 5202, 5203, 5205, 5206, 5299],
    "Criminal Justice": [5301],
    "Public Policy and Law": [5402, 5401, 3202, 3201],
    "Social Services": [5404, 5403],
    "Anthropology": [5502],
    "Economics": [5501],
    "Geography": [5504],
    "Political Science": [5506],
    "Sociology": [5507],
    "General Social Sciences": [5500, 5599],
    "Construction Services": [5601],
    "Art History": [6006],
    "Fine Arts": [6000, 6007, 6099],
    "Performing Arts": [6001, 6002],
    "Commercial Art & Graphic Design": [6004],
    "Health Services": [6100, 6103, 6106, 6110, 6199],
    "Medical Technicians": [6105],
    "Nursing": [6107],
    "Pharmacy": [6108],
    "Treatment Therapy": [6109],
    "General Business": [6200],
    "Accounting": [6201],
    "Business Management": [6203, 6209],
    "Business Analytics": [],
    "Marketing": [6206],
    "Finance": [6207],
    "International Affairs": [5505],
    "History": [6402, 6403],
    "Engineering Technologies": [2500, 2502, 2503, 2504, 2599],
    "Miscellaneous Technologies": [2001, 3801, 5701, 5901],
}  # fmt: skip

# Answer options, in the order the columns are printed.
QUESTIONS = {
    "interest": ["very", "somewhat", "not", "unsure"],
    "earn": ["above", "about", "below", "unsure"],
    "rounded": ["more", "about", "less", "unsure"],
}
SECTION = {"Interest": ("interest", "Very interesting"), "Earnings": ("earn", "Above average earnings"), "Well-Rounded": ("rounded", "More well-rounded")}
ROW4 = re.compile(r"^\s+(\S.*?)\s{2,}(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%\s*$")
DOTTED = re.compile(r"^\s+(\S.*?) ?(?:\. ?){3,}\s*(\d+)%\s*$")
HEADER = re.compile(r"^(\d)[A-Z]{1,2}\. College Majors - (Interest|Earnings|Well-Rounded) — (.+?)\s*$")


def parse_yougov(text: str) -> pd.DataFrame:
    """Per-major numbers from the text of YouGov's results document.

    Topline tables give four shares per major for each of three questions, and
    a single share for "would consider". The breakdown pages add the share
    among men, women and 18-29 year olds and the unweighted number asked.
    """
    lines = text.splitlines()
    first_breakdown = next((i for i, line in enumerate(lines) if HEADER.match(line)), len(lines))
    rows: dict[str, dict] = {}
    current = None
    for line in lines[:first_breakdown]:
        stripped = line.strip()
        if m := re.match(r"^(\d)\. ", stripped):
            current = {"1": "interest", "2": "earn", "3": "rounded", "4": "consider"}.get(m.group(1))
            continue
        if current in QUESTIONS and (m := ROW4.match(line)):
            for suffix, value in zip(QUESTIONS[current], m.groups()[1:]):
                rows.setdefault(m.group(1), {})[f"{current}_{suffix}"] = int(value)
        elif current == "consider" and (m := DOTTED.match(line)):
            if m.group(1) != "None of the above":
                rows.setdefault(m.group(1), {})["would_consider"] = int(m.group(2))

    # Breakdown pages: the first table after each header has the columns
    # Total, Male, Female, 18-29, 30-44, 45-64, 65+, then race.
    i = first_breakdown
    while i < len(lines):
        m = HEADER.match(lines[i])
        if not m:
            i += 1
            continue
        key, top_row = SECTION[m.group(2)]
        name = m.group(3)
        share = n = None
        for line in lines[i + 1 : i + 20]:
            if share is None and line.strip().startswith(top_row):
                share = re.findall(r"(\d+)%|∗", line)
            if n is None and line.strip().startswith("Unweighted N"):
                n = [int(x) for x in re.findall(r"\((\d+)\)", line)]
        if share and n and name in rows:
            cols = ["total", "men", "women", "age_18_29"]
            for col, value, count in zip(cols, share[:4], n[:4]):
                if value == "":
                    continue
                if col != "total":
                    rows[name][f"{key}_top_{col}"] = int(value)
                rows[name][f"n_{key}_{col}"] = count
        i += 1
    out = pd.DataFrame.from_dict(rows, orient="index").rename_axis("yougov_major").reset_index()
    return out.sort_values("yougov_major").reset_index(drop=True)


def crosswalk() -> pd.DataFrame:
    majors = load_majors()[["code", "major", "category", "total_grads"]].copy()
    for column, mapping in (("yougov_major", YOUGOV_MAP), ("nyfed_major", NYFED_MAP)):
        lookup = {code: label for label, codes in mapping.items() for code in codes}
        majors[column] = majors["code"].map(lookup)
    return majors


def group_aura(ratings: pd.DataFrame, column: str) -> pd.DataFrame:
    """Aura per outside category: mean rating of the census majors mapped to it,
    weighted by number of graduates (a broad label evokes its common majors),
    with the unweighted mean kept alongside as a sensitivity check."""
    cw = crosswalk().dropna(subset=[column]).merge(ratings[["code", "elo"]], on="code")
    cw["w"] = cw["total_grads"].fillna(cw["total_grads"].median())

    def summarise(d: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "elo": (d["elo"] * d["w"]).sum() / d["w"].sum(),
                "elo_unweighted": d["elo"].mean(),
                "n_census_majors": len(d),
                "census_majors": "; ".join(d.sort_values("w", ascending=False)["major"]),
            }
        )

    return cw.groupby(column)[["elo", "w", "major"]].apply(summarise).reset_index()


def load_yougov() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL / "yougov_majors_2022.csv")


def load_nyfed() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL / "nyfed_majors_2024.csv")


def main() -> None:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    if YOUGOV_PDF.exists():
        text = subprocess.run(["pdftotext", "-layout", str(YOUGOV_PDF), "-"], capture_output=True, text=True, check=True).stdout
        yougov = parse_yougov(text)
        assert len(yougov) == 40 and not set(YOUGOV_MAP) ^ set(yougov["yougov_major"]), "YouGov majors do not match the crosswalk"
        yougov.to_csv(EXTERNAL / "yougov_majors_2022.csv", index=False)
        print(f"wrote {len(yougov)} YouGov majors, {yougov.shape[1] - 1} columns")
    else:
        print(f"skipped YouGov: {YOUGOV_PDF.relative_to(DATA.parent)} not found")
    if NYFED_CSV.exists():
        nyfed = pd.read_csv(NYFED_CSV)
        nyfed.columns = ["nyfed_major", "unemployment_rate", "underemployment_rate", "median_wage_early", "median_wage_mid", "grad_degree_share"]
        overall = nyfed[nyfed["nyfed_major"] == "Overall"]
        nyfed = nyfed[nyfed["nyfed_major"] != "Overall"].reset_index(drop=True)
        assert len(nyfed) == 73 and not set(NYFED_MAP) ^ set(nyfed["nyfed_major"]), "NY Fed majors do not match the crosswalk"
        nyfed.to_csv(EXTERNAL / "nyfed_majors_2024.csv", index=False)
        overall.to_csv(EXTERNAL / "nyfed_overall_2024.csv", index=False)
        print(f"wrote {len(nyfed)} NY Fed majors")
    else:
        print(f"skipped NY Fed: {NYFED_CSV.relative_to(DATA.parent)} not found")
    cw = crosswalk()
    cw.drop(columns="total_grads").to_csv(EXTERNAL / "crosswalk.csv", index=False)
    print(
        f"crosswalk: {cw['yougov_major'].notna().sum()} census majors -> {cw['yougov_major'].nunique()} YouGov majors;",
        f"{cw['nyfed_major'].notna().sum()} -> {cw['nyfed_major'].nunique()} NY Fed majors",
    )


if __name__ == "__main__":
    main()
