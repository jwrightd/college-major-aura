import pandas as pd
import pytest

from aura.data import load_majors
from aura.external import NYFED_MAP, YOUGOV_MAP, crosswalk, group_aura, load_nyfed, load_yougov, parse_yougov

SAMPLE = """YouGov Survey: College Majors

 1. How interesting would you personally find it to major in each of the following?

                                      Very         Somewhat          Not
                                   interesting     interesting   interesting   Not sure
    Anthropology                      24%             34%           29%         12%
    Civil engineering                 17%             35%           38%         10%

 2. Compared to majoring in other college subjects, would you say that majoring in each of the following leads
 to. . . ?
    Anthropology                      15%             30%           29%         26%
    Civil engineering                 49%             28%            5%         18%

 3. Compared to majoring in other college subjects, would you say that majoring in each of the following makes a
 person. . . ?
    Anthropology                      23%             39%           13%         25%
    Civil engineering                 24%             43%           12%         22%

 4. If you were pursuing a college degree today and had the following majors to choose from, which would you
 consider? Select all that apply.
      Anthropology . . . . . . . . . . . . . . . . . . . . . . . . . . . . 8%
      Civil engineering . . . . . . . . . . . . . . . . . . . . . . . . 11%
      None of the above . . . . . . . . . . . . . . . . . . . . . . . 11%

 5. Overall, how satisfied or dissatisfied are you with your choice of college major(s)?
      Very satisfied . . . . . . . . . . . . . . . . . . . . . . . . . . 39%

1A. College Majors - Interest — Anthropology
How interesting would you personally find it to major in each of the following?

                                 Gender                  Age (4 category)                Race (4 category)
                    Total    Male    Female    18-29    30-44    45-64    65+    White    Black    Hispanic    Other

Very interesting     24%     25%      23%       17%      27%      22%     32%     27%       ∗         ∗          ∗
Somewhat interesting 34%     33%      35%       40%      35%      29%     34%     35%       ∗         ∗          ∗
Unweighted N        (714)   (321)    (393)     (152)    (167)    (228)   (167)   (512)    (93)      (62)       (47)
"""


def test_parse_yougov_reads_toplines_and_breakdowns():
    out = parse_yougov(SAMPLE).set_index("yougov_major")
    assert list(out.index) == ["Anthropology", "Civil engineering"]
    a = out.loc["Anthropology"]
    assert (a["interest_very"], a["interest_somewhat"], a["interest_not"], a["interest_unsure"]) == (24, 34, 29, 12)
    assert (a["earn_above"], a["rounded_more"], a["would_consider"]) == (15, 23, 8)
    assert (a["interest_top_men"], a["interest_top_women"], a["interest_top_age_18_29"]) == (25, 23, 17)
    assert (a["n_interest_total"], a["n_interest_age_18_29"]) == (714, 152)
    assert out.loc["Civil engineering", "earn_above"] == 49
    assert "None of the above" not in out.index and "Very satisfied" not in out.index


@pytest.mark.parametrize("mapping", [YOUGOV_MAP, NYFED_MAP])
def test_crosswalk_codes_are_real_and_used_once(mapping):
    codes = [c for group in mapping.values() for c in group]
    assert len(codes) == len(set(codes)), "a census major is mapped to two categories"
    assert set(codes) <= set(load_majors()["code"])


def test_crosswalk_labels_match_the_data_files():
    assert set(YOUGOV_MAP) == set(load_yougov()["yougov_major"])
    assert set(NYFED_MAP) == set(load_nyfed()["nyfed_major"])


def test_group_aura_weights_by_graduates():
    cw = crosswalk()
    ratings = pd.DataFrame({"code": cw["code"], "elo": 1500.0})
    art = cw[cw["yougov_major"] == "Art"]
    big = art.sort_values("total_grads").iloc[-1]
    ratings.loc[ratings["code"] == big["code"], "elo"] = 2500.0
    g = group_aura(ratings, "yougov_major").set_index("yougov_major")
    expected = 1500 + 1000 * big["total_grads"] / art["total_grads"].sum()
    assert g.loc["Art", "elo"] == pytest.approx(expected)
    assert g.loc["Art", "elo_unweighted"] == pytest.approx(1500 + 1000 / len(art))
    assert g.loc["Physics", "elo"] == pytest.approx(1500.0)
    assert "Data science" not in g.index
