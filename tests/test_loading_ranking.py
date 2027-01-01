"""The loading table: k_half, the states, the comparisons and the files.

What is pinned here (``docs/loading-method.md`` is the method):

* the published loading outputs do not move: the example's loading table
  against a copy frozen before the ranking existed (``tests/data/``);
* reading ``k_half``: a held crossing of half the capacity, not a noise spike;
  gaps, a curve that falls back or stops being observed, one that starts above
  C/2, a lower bound before 15 s, an upper bound below half capacity;
* detection and background, an ntc that falls, a negative matrix jump, the
  conditional upper envelope of a high-background sample, no ntc;
* the states, including the occupancy thresholds and a SpyCatcher of zero;
* the comparison table: k_half required, the original method only as a
  second algorithm that must not change without the occupancy > 2 samples,
  in direction as well as in passing the threshold; the transitive closure
  and its consistency check; occupancy-threshold sensitivity, also for a
  sample just above 2; observations for samples below half capacity;
* ``pairs_json`` surviving a CSV round trip, seen from either sample;
* the files ``analyse_loading`` and ``rank_loading`` write.
"""

from __future__ import annotations

import io
import json
import math
import os
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402

from spyblianalyzer import ExperimentConfig, loading, plotting, workflow  # noqa: E402
from spyblianalyzer import loading_ranking as ranking  # noqa: E402
from spyblianalyzer.config import BINDER_MW_PRESETS_KDA, SPYCATCHER003_MW_KDA  # noqa: E402
from spyblianalyzer.loading_ranking import HalfTime, read_half_time  # noqa: E402
from spyblianalyzer.phases import PhaseSeries  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CONFIG = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m", "experiment.yaml")
FROZEN_LOADING_TABLE = os.path.join(HERE, "data", "Nb24_vs_b2m_loading_fit_results.csv")

STEP_S = 0.2
VHH = BINDER_MW_PRESETS_KDA["vhh"]
SPYCATCHER_NM = 0.215
CAPACITY_NM = SPYCATCHER_NM * VHH[0] / SPYCATCHER003_MW_KDA       # about 0.27 nm
TIMES = STEP_S * np.arange(int(round(400.0 / STEP_S)))
NOISE_NM = 0.003


# --------------------------------------------------------------------------
# Synthetic curves and plates


def noise(seed=1, scale=NOISE_NM):
    return np.random.default_rng(seed).normal(0, scale, TIMES.size)


def exponential(k, plateau=CAPACITY_NM):
    return plateau * (1 - np.exp(-k * TIMES))


def series(values):
    out = PhaseSeries()
    out["association"] = [TIMES.copy(), np.asarray(values, dtype=float)]
    return out


def amounts_for(names, spycatcher=SPYCATCHER_NM, occupancy=1.0, u_occupancy=0.05):
    spycatcher = spycatcher if isinstance(spycatcher, dict) else dict.fromkeys(names, spycatcher)
    occupancy = occupancy if isinstance(occupancy, dict) else dict.fromkeys(names, occupancy)
    u_occupancy = (u_occupancy if isinstance(u_occupancy, dict)
                   else dict.fromkeys(names, u_occupancy))
    return pd.DataFrame([{
        "sample": name, "well": "W%d" % i, "delta_SpyCatcher_nm": spycatcher[name],
        "u_delta_SpyCatcher_nm": 4e-4, "drift_SpyCatcher_nm": 0.0,
        "delta_binder_raw_nm": 0.3, "u_delta_binder_raw_nm": 4e-4,
        "delta_binder_ntc_corrected_nm": 0.3, "u_delta_binder_ntc_corrected_nm": 5e-4,
        "drift_binder_nm": 0.0, "occupancy": occupancy.get(name, np.nan),
        "u_occupancy": u_occupancy.get(name, np.nan), "flags": "", "note": ""}
        for i, name in enumerate(names)])


def rank(curves, ntc=None, **amount_options):
    """rank_binders on ``name -> values``, all against one ntc (``ntc`` values) or none."""
    aligned = {name: series(values) for name, values in curves.items()}
    references = {}
    if ntc is not None:
        aligned["ntc"] = series(ntc)
        references = {name: "ntc" for name in aligned}
    return ranking.rank_binders(aligned, amounts_for(list(aligned), **amount_options),
                                references, VHH)


def row(result, sample):
    return result.table.set_index("sample").loc[sample]


# --------------------------------------------------------------------------
# 1. Reading k_half


def test_a_clean_exponential_gives_its_rate():
    half = read_half_time(TIMES, exponential(0.02) + noise(), CAPACITY_NM)
    assert half.kind == "point" and half.k == pytest.approx(0.02, rel=0.05)
    assert half.shape == pytest.approx(1.0, abs=0.1) and not half.dip


def test_a_noise_spike_across_half_capacity_is_not_a_crossing():
    y = exponential(0.01) + noise()
    y[(TIMES >= 11) & (TIMES < 11.4)] += 0.3 * CAPACITY_NM
    half = read_half_time(TIMES, y, CAPACITY_NM)
    assert half.kind == "point" and half.t_half == pytest.approx(math.log(2) / 0.01, abs=3)


def test_falling_back_below_0p4_C_after_crossing_gives_no_k_half():
    y = np.interp(TIMES, [0, 25, 40, 60, 115, 400],
                  [0, .51, .55, .30, .51, .95]) * CAPACITY_NM + noise()
    half = read_half_time(TIMES, y, CAPACITY_NM)
    assert half.kind == "unreliable" and "falls back below 0.40 C" in half.problem


def test_dipping_to_0p45_C_after_crossing_is_tentative():
    y = np.interp(TIMES, [0, 25, 40, 60, 115, 400],
                  [0, .51, .55, .45, .51, .95]) * CAPACITY_NM + noise(scale=0.001)
    assert read_half_time(TIMES, y, CAPACITY_NM).dip
    b1 = row(rank({"b1": y}, ntc=np.zeros_like(TIMES)), "b1")
    assert b1["state"] == ranking.STATE_TENTATIVE and "drops below 0.48 C" in b1["reasons"]


def test_a_plateau_at_0p6_C_is_tentative_as_its_shape_cannot_be_checked():
    b1 = row(rank({"b1": exponential(0.03, 0.6 * CAPACITY_NM) + noise()},
                  ntc=np.zeros_like(TIMES)), "b1")
    assert b1["k_half_kind"] == "point" and np.isnan(b1["t70_s"])
    assert b1["state"] == ranking.STATE_TENTATIVE
    assert "0.7 C not read (never crosses): shape not checked" in b1["reasons"]


def test_slow_gives_an_upper_bound_and_fast_a_lower_bound():
    slow = read_half_time(TIMES, exponential(0.001) + noise(), CAPACITY_NM)
    assert slow.kind == "upper" and slow.bound == pytest.approx(math.log(2) / TIMES[-1])
    fast = read_half_time(TIMES, exponential(0.1) + noise(), CAPACITY_NM)
    assert fast.kind == "lower" and fast.bound == pytest.approx(math.log(2) / 15.0)


def test_a_gap_across_the_crossing_gives_no_k_half_and_one_before_it_does():
    y = exponential(0.03) + noise()                      # t_half 23 s, inside the gap
    y[(TIMES > 20) & (TIMES < 50)] = np.nan
    half = read_half_time(TIMES, y, CAPACITY_NM)
    assert half.kind == "unreliable" and "gap of" in half.problem
    y = exponential(0.01) + noise()                      # t_half 69 s, after it
    y[(TIMES > 20) & (TIMES < 50)] = np.nan
    assert read_half_time(TIMES, y, CAPACITY_NM).t_half == pytest.approx(69.3, abs=3)


def test_a_crossing_not_observed_for_the_hold_is_not_a_crossing():
    """Codex's v5 case: the data stop soon after the crossing, until 50 s later.

    Stopping 1.5 s after it, the crossing itself is observed but not its 2 s
    hold; stopping 0.5 s after it, the smoothing has too few points there and
    the gap is found spanning the crossing. Either way, no k_half."""
    crossing = math.log(2) / 0.02
    for after, words in ((1.5, "not observed"), (0.5, "gap of")):
        y = exponential(0.02) + noise()
        y[(TIMES > crossing + after) & (TIMES < crossing + 50)] = np.nan
        half = read_half_time(TIMES, y, CAPACITY_NM)
        assert half.kind == "unreliable" and words in half.problem, (after, half.problem)


def test_degenerate_curves_give_no_k_half_and_raise_nothing():
    assert read_half_time(TIMES, np.full_like(TIMES, np.nan), CAPACITY_NM).kind == "unreliable"
    above = read_half_time(TIMES, 0.6 * CAPACITY_NM + exponential(0.01) + noise(), CAPACITY_NM)
    assert above.kind == "unreliable" and "starts at or above C/2" in above.problem
    y = exponential(0.02) + noise()
    y[TIMES > 380] = np.nan
    y[(TIMES > 380) & (np.arange(TIMES.size) % 40 == 0)] = 0.9 * CAPACITY_NM
    assert read_half_time(TIMES, y, CAPACITY_NM).kind == "unreliable"


def test_a_gap_after_a_spike_does_not_stop_the_search():
    """Review case A: a spike across C/2, then a gap -- the spike is seen to drop
    back, so the search goes on to the real crossing."""
    y = exponential(0.01)
    y[(TIMES >= 30) & (TIMES < 30.8)] += 0.4 * CAPACITY_NM
    y[(TIMES > 31.4) & (TIMES < 33)] = np.nan
    half = read_half_time(TIMES, y, CAPACITY_NM)
    assert half.kind == "point" and half.t_half == pytest.approx(69.3, abs=1)


def test_a_fall_back_is_found_past_a_spike_and_a_gap():
    """Review case B: held at 0.3 C for 190 s after crossing; a downward spike
    and a gap before it must not hide it."""
    y = np.interp(TIMES, [0, 60, 80, 200, 210, 400], [0, .45, .6, .6, .3, .3]) * CAPACITY_NM
    y[(TIMES >= 150) & (TIMES < 150.8)] -= 0.35 * CAPACITY_NM
    y[(TIMES > 151.4) & (TIMES < 153)] = np.nan
    half = read_half_time(TIMES, y, CAPACITY_NM)
    assert half.kind == "unreliable" and "falls back below 0.40 C" in half.problem


def test_an_excursion_in_the_last_seconds_that_drops_back_is_not_a_crossing():
    """Review case C: a slow curve below C/2 with a short excursion to 0.6 C
    near the end, observed to drop back: an upper bound."""
    y = exponential(0.0015)
    end = TIMES[-1]
    y[(TIMES >= end - 1.6) & (TIMES < end - 0.8)] = 0.6 * CAPACITY_NM
    half = read_half_time(TIMES, y, CAPACITY_NM)
    assert half.kind == "upper"


def test_sparse_sampling_and_no_capacity_are_said_as_such():
    t = np.arange(0, 400.0, 1.0)
    half = read_half_time(t, CAPACITY_NM * (1 - np.exp(-0.02 * t)), CAPACITY_NM)
    assert half.kind == "unreliable" and half.problem.startswith("sampled every 1.00 s")
    assert read_half_time(TIMES, exponential(0.02), 0.0).problem == "no capacity"
    assert read_half_time(TIMES, exponential(0.02), np.nan).problem == "no capacity"


def test_half_time_bounds():
    point = HalfTime("point", k=0.02)
    assert point.at_least == point.at_most == 0.02
    lower = HalfTime("lower", bound=0.046)
    assert lower.at_least == 0.046 and lower.at_most == np.inf
    upper = HalfTime("upper", bound=0.0017, f_end=0.3, T=400.0)
    assert np.isnan(upper.at_least) and upper.at_most == 0.0017
    assert upper.k_end == pytest.approx(-math.log(0.7) / 400)


# --------------------------------------------------------------------------
# 2. Detection, background, the ntc


def test_an_ntc_that_falls_makes_a_high_background_sample():
    result = rank({"b1": 0.0001 * TIMES + noise()}, ntc=-0.0009 * TIMES)
    b1 = row(result, "b1")
    assert b1["state"] == ranking.STATE_HIGH_BACKGROUND and b1["background_ratio"] > 0.85
    assert pd.isna(b1["rank_best"])                        # no rank
    assert json.loads(b1["pairs_json"]) == []


def test_a_negative_matrix_jump_is_subtracted():
    ntc = np.where(TIMES < 5, -0.10 * TIMES / 5, -0.10) + 0.0006 * np.maximum(TIMES - 60, 0)
    b1 = row(rank({"b1": exponential(0.02) + ntc + noise()}, ntc=ntc), "b1")
    assert b1["state"] == ranking.STATE_RANKABLE
    assert b1["k_half_per_s"] == pytest.approx(0.02, rel=0.05) and b1["ntc_subtracted"]


def test_the_conditional_envelope_is_an_upper_bound_when_the_matrix_is_negative():
    """Codex's v4 case: the uncorrected curve is slower than the binder's."""
    ntc = np.where(TIMES < 35, -0.10 * TIMES / 35, -0.10)
    raw = exponential(0.02) + ntc
    assert read_half_time(TIMES, raw, CAPACITY_NM).k < 0.018
    envelope = read_half_time(TIMES, raw - np.minimum(0, ntc), CAPACITY_NM)
    assert envelope.k == pytest.approx(0.02, rel=0.02)


def test_a_high_background_sample_gets_a_conditional_statement_only():
    ntc = 0.0012 * TIMES                                  # a matrix that keeps depositing
    result = rank({"b1": exponential(0.02) + ntc + noise(1),
                   "b2": exponential(0.0005) + ntc + noise(2)}, ntc=ntc)
    b2 = row(result, "b2")
    assert b2["state"] == ranking.STATE_HIGH_BACKGROUND
    assert b2["conditional_below"].startswith("if its matrix signal lies between 0 and the ntc's")
    assert "below b1" in b2["conditional_below"]
    assert "b2" not in row(result, "b1")["above"]


def test_a_plate_without_an_ntc_is_read_uncorrected_and_tentative():
    b1 = row(rank({"b1": exponential(0.02) + noise()}), "b1")
    assert not b1["ntc_subtracted"] and b1["state"] == ranking.STATE_TENTATIVE
    assert "no ntc on this plate" in b1["reasons"] and np.isnan(b1["background_ratio"])


def test_an_ntc_shorter_than_the_sample_is_reported():
    aligned = {"b1": series(exponential(0.02) + noise())}
    ntc = PhaseSeries()
    ntc["association"] = [TIMES[:1500].copy(), np.zeros(1500)]
    aligned["ntc"] = ntc
    result = ranking.rank_binders(aligned, amounts_for(["b1", "ntc"]),
                                  {"b1": "ntc", "ntc": "ntc"}, VHH)
    assert row(result, "b1")["ntc_coverage"].startswith("the ntc ends at 300 s")


def test_no_rise_is_not_detected():
    b1 = row(rank({"b1": noise()}, ntc=np.zeros_like(TIMES)), "b1")
    assert b1["state"] == ranking.STATE_NOT_RANKABLE and "not detected" in b1["reasons"]


# --------------------------------------------------------------------------
# 3. States


def test_a_spycatcher_step_of_zero_leaves_no_capacity():
    result = rank({"b1": exponential(0.02) + noise()}, ntc=np.zeros_like(TIMES),
                  spycatcher={"b1": 0.0, "ntc": SPYCATCHER_NM})
    b1 = row(result, "b1")
    assert b1["state"] == ranking.STATE_NOT_RANKABLE
    assert "no SpyCatcher amount above its noise" in b1["reasons"] and np.isnan(b1["capacity_nm"])


def test_a_spycatcher_amount_not_computed_says_so_rather_than_noise():
    """Found in the whole-branch review: a layout the amounts refused read as
    'no SpyCatcher amount above its noise'."""
    result = rank({"b1": exponential(0.02) + noise()}, ntc=np.zeros_like(TIMES),
                  spycatcher={"b1": float("nan"), "ntc": SPYCATCHER_NM})
    assert "SpyCatcher amount not computed (see amount_note)" in row(result, "b1")["reasons"]


def test_an_occupancy_from_the_raw_step_under_an_ntc_is_tentative():
    """Found in the whole-branch review: with the ntc's binder amount unread,
    the occupancy fell back to the raw step while the curve stayed
    ntc-subtracted, and nothing in the state said so."""
    aligned = {"b1": series(exponential(0.02) + noise()), "ntc": series(np.zeros_like(TIMES))}
    amounts = amounts_for(["b1", "ntc"])
    amounts.loc[amounts["sample"] == "b1", "delta_binder_ntc_corrected_nm"] = np.nan
    result = ranking.rank_binders(aligned, amounts, {"b1": "ntc", "ntc": "ntc"}, VHH)
    b1 = row(result, "b1")
    assert b1["ntc_subtracted"] and b1["occupancy_basis"] == "uncorrected step"
    assert b1["state"] == ranking.STATE_TENTATIVE
    assert "occupancy from the uncorrected step" in b1["reasons"]


def test_no_binder_mw_leaves_no_capacity():
    aligned = {"b1": series(exponential(0.02) + noise())}
    result = ranking.rank_binders(aligned, amounts_for(["b1"]), {}, None)
    assert "the config gives no binder" in row(result, "b1")["reasons"]


@pytest.mark.parametrize("occupancy, state, words", [
    (np.nan, ranking.STATE_TENTATIVE, "occupancy not assessable"),
    (1.5, ranking.STATE_TENTATIVE, "occupancy 1.50"),
    (2.7, ranking.STATE_APPARENT, "above 2: apparent rate only"),
])
def test_the_occupancy_thresholds(occupancy, state, words):
    b1 = row(rank({"b1": exponential(0.02) + noise()}, ntc=np.zeros_like(TIMES),
                  occupancy={"b1": occupancy}), "b1")
    assert b1["state"] == state and words in b1["reasons"]


def test_every_reason_is_listed_including_those_a_higher_state_hides():
    ntc = 0.0012 * TIMES
    b1 = row(rank({"b1": exponential(0.0005) + ntc + noise()}, ntc=ntc,
                  occupancy={"b1": 2.6}), "b1")
    assert b1["state"] == ranking.STATE_APPARENT
    assert "occupancy 2.60 above 2" in b1["reasons"] and "background" in b1["reasons"]
    assert "did not reach C/2" in b1["reasons"]
    fast = row(rank({"b1": exponential(0.1) + noise()}, ntc=np.zeros_like(TIMES),
                    occupancy={"b1": 2.6}), "b1")
    assert fast["state"] == ranking.STATE_APPARENT and "lower bound" in fast["reasons"]
    flat = row(rank({"b1": noise()}, ntc=np.zeros_like(TIMES), occupancy={"b1": 2.6}), "b1")
    assert flat["state"] == ranking.STATE_NOT_RANKABLE
    assert "not detected" in flat["reasons"] and "occupancy 2.60 above 2" in flat["reasons"]


def test_the_original_kT_uses_the_last_measured_point_of_the_net_curve():
    """Review case: an ntc shorter than the samples leaves no net points past
    its end; kT must stop there too."""
    aligned = {"b1": series(exponential(0.004) + noise(1)),
               "b2": series(exponential(0.002) + noise(2))}
    ntc = PhaseSeries()
    ntc["association"] = [TIMES[:751].copy(), np.zeros(751)]
    aligned["ntc"] = ntc
    result = ranking.rank_binders(aligned, amounts_for(list(aligned)),
                                  {"b1": "ntc", "b2": "ntc", "ntc": "ntc"}, VHH)
    b1 = row(result, "b1")
    assert b1["original_all_kT"] == pytest.approx(b1["original_all_k_per_s"] * TIMES[750],
                                                  rel=1e-6)


# --------------------------------------------------------------------------
# 4. Comparisons (records built by hand)


def record(state, kind, k=np.nan, bound=np.nan, original=None, alternatives=()):
    return dict(state=state, half=HalfTime(kind, k=k, bound=bound), original=original or {},
                alternative_states=list(alternatives))


def original(k, bound="free", k2=None, bound2=None, valid=True):
    return {"all": dict(k=k, bound=bound, valid=valid),
            "excluding_occupancy_above_2": dict(k=k if k2 is None else k2,
                                                bound=bound if bound2 is None else bound2,
                                                valid=valid)}


R, T = ranking.STATE_RANKABLE, ranking.STATE_TENTATIVE


def test_k_half_is_required_the_original_never_decides_alone():
    pair = ranking._pair(record(T, "upper", bound=.0017, original=original(.005)),
                         record(T, "upper", bound=.0017, original=original(.001)))
    assert pair["result"] == 0 and "never decides alone" in pair["note"]


def test_the_comparison_tiers():
    both = ranking._pair(record(R, "point", .02, original=original(.010)),
                         record(R, "point", .01, original=original(.005)))
    assert both["result"] == 1 and both["tier"] == "both algorithms"
    unresolved = ranking._pair(record(R, "point", .02, original=original(.004)),
                               record(R, "point", .01, original=original(.010)))
    assert unresolved["result"] == 0 and unresolved["tier"] == "unresolved"
    same = ranking._pair(record(R, "point", .02, original=original(.011)),
                         record(R, "point", .01, original=original(.010)))
    assert same["result"] == 1 and "same direction, below the threshold" in same["tier"]
    opposite = ranking._pair(record(R, "point", .02, original=original(.0095)),
                             record(R, "point", .01, original=original(.010)))
    assert opposite["result"] == 1 and "opposite direction, below" in opposite["tier"]
    changes = ranking._pair(record(R, "point", .02, original=original(.010, k2=.004)),
                            record(R, "point", .01, original=original(.005)))
    assert changes["tier"] == "k_half only" and "changes" in changes["note"]


def test_an_original_that_flips_direction_below_the_threshold_is_not_stable():
    """Codex's v6 case: 1.10 with every sample, 0.90 without the occupancy > 2
    ones, both below 1.25 -- not 'the same direction'."""
    pair = ranking._pair(record(R, "point", .02, original=original(.011, k2=.009)),
                         record(R, "point", .01, original=original(.010)))
    assert pair["result"] == 1 and pair["tier"] == "k_half only"
    assert "changes without the occupancy > 2 samples" in pair["note"]


def test_bounds_are_compared_conservatively():
    pair = ranking._pair(record(T, "lower", bound=.046), record(R, "point", .060))
    assert pair["result"] == 0 and pair["k_kind"] == ">="
    assert pair["k_ratio"] == pytest.approx(.046 / .060)


def test_a_contradiction_through_the_closure_withholds_the_ranks():
    bad = original(.02, valid=False)
    plate = ranking._rank_plate({"A": record(R, "point", .04, original=original(.001)),
                                 "B": record(R, "point", .02, original=bad),
                                 "C": record(R, "point", .01, original=original(.01))})
    assert plate["conflicts"] == {"A", "C"}
    assert plate["ranks"]["B"] == (2, 2) and np.isnan(plate["ranks"]["A"][0])


def test_an_original_below_the_threshold_does_not_break_the_closure():
    """Codex's v5 case: A > B > C, and A/C only 'below the threshold' for the
    original. Ranks 1, 2, 3, no conflict."""
    bad = original(.02, valid=False)
    plate = ranking._rank_plate({"A": record(R, "point", .04, original=original(.012)),
                                 "B": record(R, "point", .02, original=bad),
                                 "C": record(R, "point", .01, original=original(.010))})
    assert not plate["conflicts"]
    assert plate["ranks"] == {"A": (1, 1), "B": (2, 2), "C": (3, 3)}


def test_a_pair_that_changes_across_an_occupancy_threshold_is_flagged():
    """A 1.5-fold ratio passes the 1.25-fold threshold but fails at twofold."""
    plate = ranking._rank_plate({
        "A": record(R, "point", .03, original=original(.015), alternatives=[T]),
        "B": record(R, "point", .02, original=original(.010), alternatives=[T])})
    pair = plate["pairs"][("A", "B")]
    assert pair["result"] == 1 and pair["tier"] == "both algorithms"
    assert pair["occupancy_sensitive"]

    # A threefold ratio exceeds both thresholds.
    plate = ranking._rank_plate({"A": record(R, "point", .03, alternatives=[T]),
                                 "B": record(R, "point", .01)})
    assert not plate["pairs"][("A", "B")]["occupancy_sensitive"]


def test_a_sample_just_above_occupancy_2_is_compared_hypothetically():
    """Codex's v6 case: occupancy 2.01 with u 0.05 is apparent only, but just
    below 2 it would be compared; that is reported, not silently skipped."""
    records = {"X": record(ranking.STATE_APPARENT, "point", .03, alternatives=[T]),
               "A": record(R, "point", .01)}
    plate = ranking._rank_plate(records)
    assert ("X", "A") in plate["hypothetical"]
    assert plate["hypothetical"][("X", "A")]["occupancy_sensitive"]
    entries = ranking._entries_for("X", plate)
    assert entries[0]["kind"] == "hypothetical" and entries[0]["relation"] == "above"


def test_the_rank_note_names_the_hypothetical_partner_from_either_side():
    """Found in the whole-branch review: the sample listed before the
    occupancy-sensitive one did not name it."""
    result = rank({"A": exponential(0.02) + noise(1), "X": exponential(0.01) + noise(2),
                   "B": exponential(0.005) + noise(3)}, ntc=np.zeros_like(TIMES),
                  occupancy={"A": 1.0, "X": 2.02, "B": 1.0},
                  u_occupancy={"A": 0.05, "X": 0.05, "B": 0.05})
    assert row(result, "X")["state"] == ranking.STATE_APPARENT
    for sample in ("A", "B"):
        assert "may change if X entered the comparison" in row(result, sample)["rank_note"]


def test_only_evidence_enters_an_observation():
    """A high-background or not-rankable sample's k_half is not evidence."""
    records = {"H": record(ranking.STATE_HIGH_BACKGROUND, "point", .02),
               "N": record(ranking.STATE_NOT_RANKABLE, "point", .03),
               "B": record(ranking.STATE_BELOW_HALF, "upper", bound=.0017)}
    assert ranking._rank_plate(records)["observations"] == []


def test_a_hypothetical_pair_reports_a_call_only_when_every_combination_agrees():
    """Review case: occupancy 2.05 with a wide u could be rankable (1.25x) or
    tentative (2x); at 1.5x the two disagree."""
    records = {"X": record(ranking.STATE_APPARENT, "point", .015, alternatives=[R, T]),
               "A": record(R, "point", .01)}
    pair = ranking._rank_plate(records)["hypothetical"][("X", "A")]
    assert pair["result"] == 0 and "depends on which side" in pair["note"]
    # Two samples both just above 2 are compared with each other hypothetically.
    records = {"X": record(ranking.STATE_APPARENT, "point", .05, alternatives=[T]),
               "Y": record(ranking.STATE_APPARENT, "point", .01, alternatives=[T]),
               "A": record(R, "point", .001)}
    assert ("X", "Y") in ranking._rank_plate(records)["hypothetical"]


def test_unresolved_and_not_separated_are_different_outcomes():
    """Review case: tentative b is 'not separated' at 2x; as rankable it would be
    'unresolved' at 1.25x -- that is a sensitive pair."""
    records = {"a": record(R, "point", .015, original=original(.010)),
               "b": record(T, "point", .010, original=original(.015), alternatives=[R])}
    pair = ranking._rank_plate(records)["pairs"][("a", "b")]
    assert pair["result"] == 0 and pair["occupancy_sensitive"]


def test_below_half_capacity_is_an_observation_not_an_expression_rank():
    records = {"A": record(R, "point", .02),
               "B": record(ranking.STATE_BELOW_HALF, "upper", bound=.0017)}
    plate = ranking._rank_plate(records)
    assert plate["pool"] == ["A"] and plate["n"] == 1
    assert plate["observations"] == [("A", "B", "reaches C/2 sooner", pytest.approx(.02 / .0017))]


def test_apparent_only_samples_are_ordered_by_bounds():
    records = {"X": record(ranking.STATE_APPARENT, "lower", bound=.046),
               "Y": record(ranking.STATE_APPARENT, "point", .060),
               "Z": record(ranking.STATE_APPARENT, "point", .030)}
    observations = {(a, b) for a, b, _, _ in ranking._rank_plate(records)["observations"]}
    assert ("X", "Z") in observations and ("Y", "Z") in observations
    assert ("X", "Y") not in observations and ("Y", "X") not in observations


def test_the_pair_list_survives_a_csv_round_trip_from_either_side():
    records = {"A": record(R, "point", .02), "B": record(ranking.STATE_BELOW_HALF, "upper",
                                                         bound=.0017)}
    plate = ranking._rank_plate(records)
    cell_a = json.dumps(ranking._entries_for("A", plate), sort_keys=True)
    buffer = io.StringIO()
    pd.DataFrame({"sample": ["A"], "pairs_json": [cell_a]}).to_csv(buffer, index=False)
    buffer.seek(0)
    back = json.loads(pd.read_csv(buffer)["pairs_json"][0])
    assert back == json.loads(cell_a)
    assert back[0]["relation"] == "reaches C/2 sooner" and back[0]["k_half_ratio"] == ">= 11.8"
    seen_from_b = ranking._entries_for("B", plate)[0]
    assert seen_from_b["relation"] == "reaches C/2 later"
    assert seen_from_b["k_half_ratio"] == "<= 0.085"


def test_a_plate_ranks_its_own_samples_only():
    aligned = {"b1": series(exponential(0.02) + noise(1)), "b2": series(exponential(0.005)
                                                                         + noise(2)),
               "b3": series(exponential(0.02) + noise(3)), "b4": series(exponential(0.005)
                                                                        + noise(4))}
    plates = {"b1": "p1", "b2": "p1", "b3": "p2", "b4": "p2"}
    result = ranking.rank_binders(aligned, amounts_for(list(aligned)), {}, VHH, plates=plates)
    table = result.table.set_index("sample")
    assert table.loc["b1", "above"] == "b2" and table.loc["b3", "above"] == "b4"
    assert table.loc["b1", "n_assessable"] == 2 and list(table["plate"]) == ["p1"] * 2 + ["p2"] * 2


# --------------------------------------------------------------------------
# 5. The files


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = workflow.prepare(config)
    config.output_dir = str(tmp_path_factory.mktemp("example_output"))
    return prepared


def test_the_example_loading_table_matches_the_copy_frozen_before_the_ranking(example):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, table = workflow.analyse_loading(example, save=True)
    frozen = pd.read_csv(FROZEN_LOADING_TABLE, keep_default_na=False)
    written = pd.read_csv(example.config.output_file("Nb24_vs_b2m_loading_fit_results.csv"),
                          keep_default_na=False)
    plt.close("all")
    assert list(written.columns) == list(table.columns)
    _check_loading_table(written, frozen)


def _check_loading_table(written, frozen):
    pd.testing.assert_index_equal(written.columns, frozen.columns)
    floats = frozen.select_dtypes(include="floating").columns
    labels = frozen.columns.difference(floats)
    pd.testing.assert_frame_equal(written[labels], frozen[labels], check_exact=True)
    pd.testing.assert_frame_equal(written.isna(), frozen.isna())

    # Nb24 on macOS and Linux differed by up to 5.7e-9 in fit parameters
    # and 1.7e-13 in quality metrics. A control's undetermined fit is arbitrary.
    determined = frozen["determined"] == "yes"
    quality = ["R2", "RMSE", "RMSE/range (%)", "sum_of_squared_residuals"]
    fitted = floats.difference(quality)
    pd.testing.assert_frame_equal(written.loc[determined, fitted],
                                  frozen.loc[determined, fitted], rtol=1e-7, atol=1e-8)
    pd.testing.assert_frame_equal(written.loc[determined, quality],
                                  frozen.loc[determined, quality], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("field,delta", [("RMSE", 1e-10), ("condition_number", 1e-6)])
def test_loading_table_rejects_changes_outside_tolerance(field, delta):
    frozen = pd.read_csv(FROZEN_LOADING_TABLE, keep_default_na=False)
    changed = frozen.copy()
    changed.loc[changed.determined == "yes", field] += delta
    with pytest.raises(AssertionError):
        _check_loading_table(changed, frozen)


def test_analyse_loading_writes_the_loading_tables_and_figures(tmp_path):
    from test_frd_input import _config, _prepare
    from test_octet import standard_plate, write_export

    prepared = _prepare(_config(tmp_path, write_export(tmp_path, standard_plate())))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        workflow.analyse_loading(prepared, save=True)
    config = prepared.config
    written = sorted(name for name in os.listdir(config.output_path) if "loading" in name)
    assert written == ["plate_loading.csv", "plate_loading.png", "plate_loading_agreement.png",
                       "plate_loading_fit_results.csv", "plate_loading_legacy_scatter.png",
                       "plate_loading_net.png"]
    table = pd.read_csv(config.output_file("plate_loading.csv"), keep_default_na=False)
    assert list(table.columns) == list(ranking.LOADING_COLUMNS)
    assert set(table["sample"]) == set(prepared.wells)
    b2 = table.set_index("sample").loc["b2"]
    assert b2["reference"] == "ntc" and b2["run"] == "loading 2020-01-01T13:00:00"
    assert b2["reference_run"] == "full 2020-01-01T12:00:00"
    assert float(b2["minutes_after_reference"]) == pytest.approx(60.0)
    # The synthetic steps are 1 s long: too few points for a k_half, said per sample.
    samples = table[table["state"] != ranking.STATE_REFERENCE]
    assert (samples["state"] == ranking.STATE_NOT_RANKABLE).all()
    assert samples["reasons"].str.contains("fewer than 20 measured points").all()
    plt.close("all")


def test_a_plate_without_an_ntc_is_not_subtracted_in_the_loading_table(tmp_path):
    from test_frd_input import _config, _prepare
    from test_octet import two_plates, write_export

    prepared = _prepare(_config(tmp_path, write_export(tmp_path, two_plates())))
    table = workflow.rank_loading(prepared, save=False).table.set_index("sample")
    assert table.loc["b2", "ntc_subtracted"] and table.loc["b2", "reference"] == "ntc"
    assert not table.loc["b7", "ntc_subtracted"] and table.loc["b7", "reference"] == ""
    assert table.loc["b7", "plate"] == "200102" and table.loc["b2", "plate"] == "200101"


def test_full_loading_writes_paired_fits_and_draws_each_reference_once(example, tmp_path, monkeypatch):
    monkeypatch.setattr(example.config, "output_dir", str(tmp_path))
    monkeypatch.setattr(example.config, "inter_step_correction", "full")
    existing = set(plt.get_fignums())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = workflow.rank_loading(example)
    name = example.config.name
    files = [tmp_path / "inter_step_full" / f"{name}_loading_paired_{side}.png"
             for side in ("before", "after")]
    assert all(file.is_file() for file in files)
    diagnostics = pd.read_csv(files[0].with_name(f"{name}_loading_paired_fits.csv"))
    row = diagnostics.iloc[0]
    assert len(diagnostics) == 1 and row["sample"] == "Nb24"
    assert row["reference"] == "Ref non specific"
    assert row["before_status"] == row["after_status"] == "fitted"
    axes = {ax.get_title(): ax for number in set(plt.get_fignums()) - existing
            for ax in plt.figure(number).axes}
    before, after = (axes[f"{side} reference subtraction"] for side in ("Before", "After"))
    assert before.get_xlim() == after.get_xlim()
    assert before.get_ylim() == after.get_ylim()
    label = example.config.pretty_labels[row["reference"]]
    assert [line.get_label() for line in before.lines].count(label) == 1
    assert all(line.get_label() != label for line in after.lines)
    fits = []
    for axis in (before, after):
        measured = {t: y for line in axis.lines if line.get_zorder() == 2
                    for t, y in line.get_xydata()}
        fit, = [line.get_xydata() for line in axis.lines if line.get_zorder() == 2.5]
        first = fit[np.flatnonzero(np.isfinite(fit[:, 1]))[0]]
        assert first[1] == measured[first[0]]
        fits.append(fit[np.isfinite(fit[:, 1]), 0])
    np.testing.assert_array_equal(*fits)
    assert len(fits[0]) == row["n_fit_points"]
    assert row["after_intercept_nm"] == pytest.approx(result.net["Nb24"]["association"][1][0])
    plt.close("all")


def test_rank_loading_writes_only_when_asked(example, tmp_path):
    example.config.output_dir = str(tmp_path)
    result = workflow.rank_loading(example, save=False)
    assert not os.listdir(tmp_path)
    nb24 = row(result, "Nb24")
    # The example's config gives no binder MW: no capacity, so no k_half.
    assert nb24["state"] == ranking.STATE_NOT_RANKABLE
    assert "the config gives no binder" in nb24["reasons"]
    assert nb24["published_proxy_nM"] == pytest.approx(1195.27, rel=1e-4)
    workflow.rank_loading(example, save=True)
    assert sorted(os.listdir(tmp_path)) == ["Nb24_vs_b2m_loading.csv",
                                           "Nb24_vs_b2m_loading_agreement.png",
                                           "Nb24_vs_b2m_loading_legacy_scatter.png",
                                           "Nb24_vs_b2m_loading_net.png"]
    plt.close("all")


def test_loading_agreement_uses_shared_scale_and_distinguishes_bounds():
    table = pd.DataFrame({
        "well": ["A1", "A2", "A3", "A4", "A5"],
        "sample": ["a1", "a2", "a3", "ntc", "a5"],
        "state": [ranking.STATE_RANKABLE, ranking.STATE_APPARENT, ranking.STATE_BELOW_HALF,
                  ranking.STATE_REFERENCE, ranking.STATE_TENTATIVE],
        "original_all_valid": [True, True, True, True, False],
        "original_all_k_per_s": [0.01, 0.02, 0.03, 0.04, 0.05],
        "original_excluding_occupancy_above_2_valid": [True, False, True, True, False],
        "k_half_kind": ["point", "lower", "upper", "point", "point"],
        "k_half_per_s": [0.015, np.nan, np.nan, 0.025, 0.025],
        "k_half_bound_per_s": [np.nan, 0.04, 0.02, np.nan, np.nan],
        "needs_review": [False] * 5,
        "amount_flags": [""] * 5,
    })
    figure = plotting.plot_loading_agreement(table, inter_step_correction="full")
    ax = figure.axes[0]
    assert "full" in ax.get_title()
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert ax.get_xlim() == ax.get_ylim()
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), ax.lines[0].get_ydata())
    scale = 1e9 / loading.SPYCATCHER003_SPYTAG003_KASS
    assert len(ax.collections) == 3
    for artist, coordinates, marker in zip(
            ax.collections, [(0.01, 0.015), (0.02, 0.04), (0.03, 0.02)], ["o", "^", "v"],
            strict=True):
        np.testing.assert_allclose(artist.get_offsets(), [np.array(coordinates) * scale])
        shape = MarkerStyle(marker)
        np.testing.assert_allclose(artist.get_paths()[0].vertices,
                                   shape.get_path().transformed(shape.get_transform()).vertices)
    assert ax.collections[0].get_facecolors().size
    assert not ax.collections[1].get_facecolors().size
    assert [t.get_text() for t in ax.texts[:3]] == ["A1", "A2*", "A3"]
    assert "1 sample wells omitted" in ax.texts[-1].get_text()
    cells = figure.axes[1].tables[0].get_celld()
    assert cells[2, 0].get_text().get_text() == "A2*"
    assert cells[2, 2].get_text().get_text() == "≥892.8"
    assert cells[3, 2].get_text().get_text() == "≤446.4"
    assert ax.xaxis.get_major_formatter()(1000) == "1,000"
    assert ax.yaxis.get_minor_formatter()(0.02) == "0.02"
    plt.close(figure)

    empty = plotting.plot_loading_agreement(table.iloc[3:])
    assert not empty.axes[0].collections
    assert "No wells with two comparable estimates" in empty.axes[0].texts[0].get_text()
    plt.close(empty)


def test_legacy_loading_scatter_shows_fit_values_and_fixed_plateau():
    table = pd.DataFrame({
        "well": ["A1", "A2", "A3"],
        "sample": ["a1", "a2", "ntc"],
        "state": [ranking.STATE_RANKABLE, ranking.STATE_TENTATIVE, ranking.STATE_REFERENCE],
        "published_proxy_nM": [200.0, 70.0, 250.0],
        "published_slope5_nm_per_s": [0.001, 0.0003, 0.0011],
        "published_Rmax_nm": [0.18, 0.29, 0.25],
        "published_verdict": ["usable", "order of magnitude only", "not applicable"],
    })
    figure = plotting.plot_loading_legacy_scatter(table)
    ax, values_ax = figure.axes
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert [t.get_text() for t in ax.texts[:2]] == ["A1", "A2"]
    assert not ax.collections[1].get_facecolors().size
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[200, 1]])
    guide = ax.lines[0]
    np.testing.assert_allclose(guide.get_ydata() / guide.get_xdata(),
                               44805 * 1e-6 * 0.18)
    cells = values_ax.tables[0].get_celld()
    assert cells[2, 2].get_text().get_text() == "0.3"
    assert cells[2, 3].get_text().get_text() == "Magnitude only"
    plt.close(figure)

    figure = plotting.plot_loading_legacy_scatter(table.iloc[1:])
    assert not figure.axes[0].lines
    assert "no usable Rmax" in figure.axes[0].texts[-1].get_text()
    plt.close(figure)

    figure = plotting.plot_loading_legacy_scatter(table.iloc[2:])
    assert not figure.axes[0].collections
    assert "No samples" in figure.axes[0].texts[0].get_text()
    plt.close(figure)


def test_large_loading_panel_has_distinct_keys_outside_the_data():
    """Found in the whole-branch review: the ninth sample's curve and C/2 mark
    looked exactly like the first's."""
    from spyblianalyzer import plotting
    aligned = {"b%d" % i: series(exponential(0.01 * (i + 1))) for i in range(25)}
    marks = {name: (0.5 * CAPACITY_NM, 50.0) for name in aligned}
    figure = plotting.plot_loading(aligned, marks=marks)
    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert len({lines[key].get_color() for key in aligned}) == len(aligned)
    figure.canvas.draw()
    ax = figure.axes[0]
    legend = ax.get_legend().get_window_extent()
    assert not legend.overlaps(ax.get_window_extent())
    assert not legend.overlaps(ax.xaxis.label.get_window_extent())
    assert legend.y0 >= 0
    assert lines["b0"].get_linestyle() != lines["b8"].get_linestyle()
    plt.close(figure)


def test_the_constants():
    assert (ranking.HOLD_S, ranking.MAX_GAP_S, ranking.T_EARLY_S) == (2.0, 1.0, 15.0)
    assert (ranking.DIP_TENTATIVE, ranking.DIP_UNRELIABLE) == (0.48, 0.40)
    assert (ranking.BACKGROUND_TENTATIVE, ranking.BACKGROUND_HIGH) == (0.2, 0.5)
    assert ranking.OCCUPANCY_TENTATIVE == loading.OCCUPANCY_LIMIT == 1.3
    assert ranking.OCCUPANCY_APPARENT == 2.0
    assert (ranking.THRESHOLD_RANKABLE, ranking.THRESHOLD_OTHER) == (1.25, 2.0)
    assert ranking.SHAPE_RANGE == (0.75, 1.33)
