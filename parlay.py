"""
parlay.py
---------
Combines this project's three independent prediction surfaces --
moneyline (model.py/predict.py), NRFI (nrfi.py), and player-prop edges
(main.py/matchup.py) -- into one normalized list of betting "legs" and a
recommended parlay combination. Pure combination/ranking logic only, no
network calls of its own: every function here takes the ALREADY-COMPUTED
output of predict.predict_slate() / nrfi.predict_todays_nrfi() /
main.analyze_today() as plain arguments, the same "pure functions over
plain data" discipline gui.py's own module docstring uses for its
formatters -- which is what makes this testable without mocking a single
network call (see test_parlay.py).

HONESTY NOTE ON "ODDS" -- read this before trusting or extending the
odds numbers this module produces. Of the three bet types combined here,
only moneyline has any real, live market-odds source anywhere in this
codebase (odds_api.py, and only when ODDS_API_KEY is configured and the
provider actually has a price for that game -- see odds_api.py's own
docstring). NRFI has a trained classifier's own probability but
explicitly NO free NRFI market to compare it to ("no free NRFI odds
signal to fetch" -- see nrfi.py/odds_api.py). Player props have no
probability at all: matchup.edge_score() returns an OPS/ERA-scale
deviation from a player's own career baseline, not a win probability.

So every "odds" figure this module surfaces is MODEL-IMPLIED odds -- the
American-odds price that would exactly match a probability, via
prob_to_american_odds() below -- NOT a real sportsbook price, except for
moneyline legs where predict.py's own market blend (_blend_with_market)
already folded a real price into the probability before it ever reaches
this module. Treat model-implied odds as "how confident the model is,
expressed in odds language," not as "the number a sportsbook would
actually offer" -- an honest model can still be a bad bet if the real
line differs.

Player-prop "odds" are a further, explicitly-flagged layer of
approximation on top of that: edge_to_confidence() below INVENTS a
probability from edge_score via a documented, deliberately conservative
logistic squash (same spirit as odds_api.py's RUN_SHIFT_PER_WINPROB_POINT
constant -- a reasonable, adjustable approximation, not a calibrated or
backtested figure). Every leg built from it carries
is_estimated_confidence=True end to end so a caller (gui.py) can flag it
visibly rather than presenting all three bet types with equal apparent
precision.

INDEPENDENCE ASSUMPTION: combine_parlay() multiplies each leg's own
probability/decimal-odds together, the standard simplifying assumption
every parlay payout calculator uses. Real legs are sometimes correlated
(a team's moneyline pick and a SAME-GAME NRFI pick on that game are not
fully independent events) -- there is no correlation model anywhere in
this codebase to do better. select_parlay_legs() defaults to spreading
selected legs across different games specifically to keep this
assumption closer to reasonable, but it does not make same-game legs
independent if diversify_games=False is ever passed.
"""

import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


DEFAULT_MAX_LEGS = 4
DEFAULT_MIN_PROBABILITY = 0.5
DEFAULT_MAX_PROBABILITY = 0.97

# Scale constants for edge_to_confidence's logistic squash -- see that function's
# docstring for what these do and, more importantly, what they DON'T claim to be.
PROP_CONFIDENCE_SCALE = {
    "hitting": 0.25,   # edge_score is OPS-scale; matchup.py's own dimension weights top
                        # out around 4.6x, so a +0.25 OPS edge held across every matched
                        # dimension at once is already a large, unusual edge.
    "pitching": 1.5,    # edge_score is ERA-scale (sign-flipped by matchup.edge_score so
                        # positive always means "good for the bettor" here too).
}
PROP_CONFIDENCE_CEILING = 0.95  # edge_to_confidence never returns above this, however
                                  # large edge_score gets -- see that function's docstring.


# ---------------------------------------------------------------------------
# Odds <-> probability conversions
# ---------------------------------------------------------------------------

def prob_to_american_odds(prob: Optional[float]) -> Optional[int]:
    """
    Inverse of odds_api.american_odds_to_implied_prob: the American-odds
    price that would exactly imply a given win probability. Returns None
    for prob <= 0 or >= 1 (undefined/infinite odds), same "missing input
    -> None, not a misleading number" convention as the rest of this
    project (see e.g. analysis.compute_fip).
    """
    if prob is None or prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return round(-100 * prob / (1 - prob))
    return round(100 * (1 - prob) / prob)


def american_to_decimal(odds: Optional[float]) -> Optional[float]:
    """American odds -> decimal odds (stake included), e.g. -150 -> 1.667, +150 -> 2.5."""
    if odds is None or odds == 0:
        return None
    if odds > 0:
        return 1 + odds / 100.0
    return 1 + 100.0 / abs(odds)


def decimal_to_american(decimal_odds: Optional[float]) -> Optional[int]:
    """Decimal odds -> American odds. Returns None for decimal_odds <= 1.0 (not a valid price)."""
    if decimal_odds is None or decimal_odds <= 1.0:
        return None
    if decimal_odds >= 2.0:
        return round((decimal_odds - 1) * 100)
    return round(-100 / (decimal_odds - 1))


def edge_to_confidence(edge_score: Optional[float], player_type: str) -> Optional[float]:
    """
    Heuristic-only mapping from matchup.edge_score()'s OPS/ERA-scale
    deviation number to a probability-like "confidence" in (0.5, 0.95),
    so player-prop legs can be ranked and combined alongside real
    trained-model probabilities elsewhere in this module.

    THIS IS NOT A CALIBRATED PROBABILITY -- edge_score has no probability
    interpretation anywhere else in this codebase (matchup.py's own
    edge_score is a weighted, confidence-scaled deviation from a
    player's career baseline, nothing more). This exists only so props
    can be RANKED and PARLAY-COMBINED next to real-model-probability bet
    types, not because a given OPS/ERA edge has been shown anywhere to
    correspond to a specific hit rate. A logistic squash is used because
    it's a standard, well-behaved way to turn an unbounded score into a
    (0, 1) value with the right shape (diminishing returns for extreme
    scores) -- PROP_CONFIDENCE_SCALE above is hand-picked to keep
    "typical" edges in a plausible band, not fit to any real outcome
    data (this project has no ground truth for "did the favorable-
    context player actually outperform today" to fit against). Every
    leg built from this carries is_estimated_confidence=True -- see this
    module's docstring.

    Only positive edges get a confidence at all: edge_score <= 0 returns
    None, filtered out by the caller (build_player_prop_legs) rather
    than clamped here -- a "top bets" tool should never recommend the
    side the model itself thinks is unfavorable.
    """
    if edge_score is None or edge_score <= 0:
        return None
    scale = PROP_CONFIDENCE_SCALE.get(player_type, 1.0)
    x = edge_score / scale if scale else 0.0
    squashed = 1.0 / (1.0 + math.exp(-x))  # in (0.5, 1) since x > 0
    confidence = 0.5 + (squashed - 0.5) * (PROP_CONFIDENCE_CEILING - 0.5) / 0.5
    return round(confidence, 4)


# ---------------------------------------------------------------------------
# Normalized leg representation
# ---------------------------------------------------------------------------

@dataclass
class BetLeg:
    """
    One single-bet candidate, normalized across all three source bet
    types so the selection/combination logic below only ever needs a
    probability and a display label, never a bet-type-specific field.
    """
    bet_type: str                    # "moneyline" | "nrfi" | "player_prop_hitter" | "player_prop_pitcher"
    label: str                        # e.g. "Yankees ML", "Red Sox @ Yankees -- NRFI"
    game: str                          # matchup label -- used for display and same-game diversification
    probability: float                # this leg's own win probability in (0, 1) -- real model output for
                                       # moneyline/nrfi, heuristic (see edge_to_confidence) for props
    american_odds: int                # model-implied American odds for `probability`
    is_estimated_confidence: bool     # True for player-prop legs -- see this module's docstring
    detail: Dict[str, Any] = field(default_factory=dict)  # bet-type-specific extra context for a detail panel


# ---------------------------------------------------------------------------
# Building legs from each source's already-computed output
# ---------------------------------------------------------------------------

def build_moneyline_legs(slate_predictions: List[dict]) -> List[BetLeg]:
    """
    predict.predict_slate() output -> one BetLeg per game, for whichever
    side the model (blended with market odds, if available -- see
    predict.py's _blend_with_market) actually favors. This tool never
    recommends betting against its own model's pick.
    """
    legs = []
    for pred in slate_predictions:
        r = pred["prediction"]
        home_favored = r.predicted_winner == "home"
        prob = r.home_win_prob if home_favored else r.away_win_prob
        odds = prob_to_american_odds(prob)
        if odds is None:
            continue
        away_name, home_name = pred["matchup"].split(" @ ")
        side_label = home_name if home_favored else away_name
        legs.append(BetLeg(
            bet_type="moneyline",
            label=f"{side_label} ML",
            game=pred["matchup"],
            probability=prob,
            american_odds=odds,
            is_estimated_confidence=False,
            detail={
                "venue": pred["venue"],
                "pitchers": f"{pred['away_pitcher']} vs {pred['home_pitcher']}",
                "predicted_run_diff": r.predicted_run_diff,
                "n_imputed": pred["n_imputed"],
                "market_blended": pred.get("market_blended", False),
            },
        ))
    return legs


def build_nrfi_legs(nrfi_predictions: List[dict]) -> List[BetLeg]:
    """
    nrfi.predict_todays_nrfi() output -> one BetLeg per game, for
    whichever side of the yes/no NRFI market the model actually favors
    (probability >= 0.5 -> "NRFI", else "YRFI").
    """
    legs = []
    for pred in nrfi_predictions:
        p_yes = pred["nrfi_probability"]
        favors_yes = p_yes >= 0.5
        prob = p_yes if favors_yes else (1 - p_yes)
        odds = prob_to_american_odds(prob)
        if odds is None:
            continue
        legs.append(BetLeg(
            bet_type="nrfi",
            label=f"{pred['matchup']} -- {'NRFI' if favors_yes else 'YRFI'}",
            game=pred["matchup"],
            probability=prob,
            american_odds=odds,
            is_estimated_confidence=False,
            detail={
                "venue": pred["venue"],
                "pitchers": f"{pred['away_pitcher']} vs {pred['home_pitcher']}",
                "n_imputed": pred["n_imputed"],
            },
        ))
    return legs


def build_player_prop_legs(hitter_results: List[dict], pitcher_results: List[dict]) -> List[BetLeg]:
    """
    main.analyze_today()'s (hitter_results, pitcher_results) -> BetLeg
    list. Only players with a POSITIVE edge_score are included (see
    edge_to_confidence's docstring) -- these legs describe "player X
    looks well-positioned given today's specific matchup context," not a
    real prop line (over/under a specific stat count) -- this project
    has no prop-line data source, so the label deliberately doesn't
    invent one.
    """
    legs = []
    for r in hitter_results:
        conf = edge_to_confidence(r["score"], "hitting")
        if conf is None:
            continue
        odds = prob_to_american_odds(conf)
        if odds is None:
            continue
        base = r["profile"]["career_baseline"]
        legs.append(BetLeg(
            bet_type="player_prop_hitter",
            label=f"{r['player']} -- favorable matchup (hitting)",
            game=r["game"],
            probability=conf,
            american_odds=odds,
            is_estimated_confidence=True,
            detail={
                "edge_score": r["score"], "career_ops": base["OPS"], "career_games": base["games"],
                "opposing_pitcher": r.get("opposing_pitcher"), "venue": r.get("venue"),
                "weather": r.get("weather"),
            },
        ))
    for r in pitcher_results:
        conf = edge_to_confidence(r["score"], "pitching")
        if conf is None:
            continue
        odds = prob_to_american_odds(conf)
        if odds is None:
            continue
        base = r["profile"]["career_baseline"]
        legs.append(BetLeg(
            bet_type="player_prop_pitcher",
            label=f"{r['player']} -- favorable matchup (pitching)",
            game=r["game"],
            probability=conf,
            american_odds=odds,
            is_estimated_confidence=True,
            detail={
                "edge_score": r["score"], "career_era": base["ERA"], "career_games": base["games"],
                "opponent": r.get("opponent"), "venue": r.get("venue"), "weather": r.get("weather"),
            },
        ))
    return legs


# ---------------------------------------------------------------------------
# Filtering, ranking, and parlay combination
# ---------------------------------------------------------------------------

def filter_and_rank_legs(legs: List[BetLeg], bet_types, min_probability: float = DEFAULT_MIN_PROBABILITY,
                          max_probability: float = DEFAULT_MAX_PROBABILITY) -> List[BetLeg]:
    """
    Keeps only legs whose bet_type is in `bet_types` and whose
    probability falls in [min_probability, max_probability], ranked
    most-confident-first. Filtering on PROBABILITY rather than the
    American-odds number itself is deliberate: American odds aren't
    monotonic as raw numbers across the +/-100 boundary (there's no
    valid odds value between -99 and +99, and -110 is a SHORTER/likelier
    price than +110 despite being numerically smaller) -- probability is
    monotonic across its whole domain, so it's the correct thing to
    filter/sort on. Every leg this module builds already has probability
    >= 0.5 by construction (only the model-favored side is ever turned
    into a leg), so min_probability is really an odds FLOOR (how
    confident a leg must be to qualify) and max_probability is a ceiling
    mostly useful for excluding "boring," near-lock favorites.
    """
    kept = [
        leg for leg in legs
        if leg.bet_type in bet_types and min_probability <= leg.probability <= max_probability
    ]
    kept.sort(key=lambda l: l.probability, reverse=True)
    return kept


def select_parlay_legs(candidate_legs: List[BetLeg], max_legs: int = DEFAULT_MAX_LEGS,
                        diversify_games: bool = True) -> List[BetLeg]:
    """
    Picks up to max_legs from candidate_legs (already filtered/ranked by
    filter_and_rank_legs) to recommend as one parlay. Since candidates
    arrive pre-sorted most-confident-first, taking them in order is
    already "the model's own best picks within the user's chosen bet
    types and odds floor" -- no separate ranking pass needed here.

    diversify_games=True (default) skips a candidate if its `game` is
    already represented among already-selected legs -- see this module's
    docstring for why (the independence assumption combine_parlay makes).
    Set False only if you understand and accept that same-game legs will
    make the displayed combined odds an OVERESTIMATE of the parlay's true
    hit probability.
    """
    selected = []
    seen_games = set()
    for leg in candidate_legs:
        if len(selected) >= max_legs:
            break
        if diversify_games and leg.game in seen_games:
            continue
        selected.append(leg)
        seen_games.add(leg.game)
    return selected


def combine_parlay(legs: List[BetLeg]) -> Optional[dict]:
    """
    Combines a list of BetLeg into overall parlay probability + odds,
    assuming independence between legs (see this module's docstring).
    Returns None for an empty list.

    combined_probability is the product of each leg's own (unrounded)
    probability -- the more precise "our actual estimated hit rate".
    combined_decimal_odds/combined_american_odds are built from each
    leg's own ROUNDED american_odds instead (via american_to_decimal),
    i.e. "what this would pay using the displayed per-leg prices" -- the
    same distinction a real sportsbook slip shows between its stated
    payout and the slightly-different number you'd get multiplying exact
    probabilities. The two won't match to the last decimal; that's
    expected, not a bug.
    """
    if not legs:
        return None
    combined_prob = 1.0
    combined_decimal = 1.0
    for leg in legs:
        combined_prob *= leg.probability
        decimal = american_to_decimal(leg.american_odds)
        combined_decimal *= decimal if decimal is not None else 1.0
    return {
        "combined_probability": round(combined_prob, 4),
        "combined_decimal_odds": round(combined_decimal, 3),
        "combined_american_odds": decimal_to_american(combined_decimal),
    }


def parlay_payout(stake: Optional[float], combined_decimal_odds: Optional[float]) -> Optional[float]:
    """Total return (stake + winnings) for a given stake at the combined
    decimal odds -- decimal odds already include the original stake by
    convention, so payout = stake * decimal, profit = payout - stake."""
    if stake is None or combined_decimal_odds is None:
        return None
    return round(stake * combined_decimal_odds, 2)


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

ALL_BET_TYPES = ("moneyline", "nrfi", "player_prop_hitter", "player_prop_pitcher")


def build_recommended_parlay(slate_predictions=None, nrfi_predictions=None,
                              hitter_results=None, pitcher_results=None,
                              bet_types=ALL_BET_TYPES,
                              min_probability: float = DEFAULT_MIN_PROBABILITY,
                              max_probability: float = DEFAULT_MAX_PROBABILITY,
                              max_legs: int = DEFAULT_MAX_LEGS,
                              diversify_games: bool = True) -> dict:
    """
    Top-level entry point gui.py's Top Bets tab (and this module's own
    __main__ block) calls: builds every candidate leg from whichever
    prediction lists are supplied -- pass None/[] for a source the
    caller didn't fetch (e.g. bet_types excludes "nrfi" and the caller
    never ran nrfi.predict_todays_nrfi) -- filters to bet_types and the
    [min_probability, max_probability] band, ranks, and selects up to
    max_legs into one recommended parlay.

    Returns {"selected_legs": [...], "all_candidates": [...], "parlay":
    combine_parlay(selected_legs) or None if nothing qualified}.
    all_candidates is every leg that passed the bet_types/probability
    filter (NOT trimmed to max_legs), so a caller can show "everything
    that qualified" in a browsable table alongside the one specific
    recommended combination in "selected_legs".
    """
    legs = []
    if slate_predictions:
        legs += build_moneyline_legs(slate_predictions)
    if nrfi_predictions:
        legs += build_nrfi_legs(nrfi_predictions)
    if hitter_results or pitcher_results:
        legs += build_player_prop_legs(hitter_results or [], pitcher_results or [])

    candidates = filter_and_rank_legs(legs, bet_types, min_probability, max_probability)
    selected = select_parlay_legs(candidates, max_legs=max_legs, diversify_games=diversify_games)
    parlay_summary = combine_parlay(selected) if selected else None

    return {"selected_legs": selected, "all_candidates": candidates, "parlay": parlay_summary}


if __name__ == "__main__":
    # Simple command-line usage, same style as predict.py/backtest.py:
    #   python parlay.py                 -> whole league, today, all bet types, default odds floor
    #   python parlay.py 2026-07-20       -> a specific date
    import sys
    import predict as _predict
    import nrfi as _nrfi
    import main as _main

    date_arg = sys.argv[1] if len(sys.argv) > 1 else None
    print(f"Building today's candidate legs ({date_arg or 'today'})...\n")

    try:
        _slate_predictions = _predict.predict_slate(date_arg, progress=True)
    except FileNotFoundError:
        print("No trained moneyline model found -- skipping moneyline legs.")
        _slate_predictions = []

    try:
        _nrfi_predictions = _nrfi.predict_todays_nrfi(date_arg, progress=True)
    except FileNotFoundError:
        print("No trained NRFI model found -- skipping NRFI legs.")
        _nrfi_predictions = []

    _hitters, _pitchers, _ = _main.analyze_today(date_str=date_arg, top_n=25, progress=True)

    _result = build_recommended_parlay(
        slate_predictions=_slate_predictions, nrfi_predictions=_nrfi_predictions,
        hitter_results=_hitters, pitcher_results=_pitchers,
    )

    print(f"\n{'=' * 70}\nRECOMMENDED PARLAY\n{'=' * 70}")
    if not _result["selected_legs"]:
        print("No legs qualified -- try again closer to first pitch, or widen the odds floor.")
    else:
        for i, leg in enumerate(_result["selected_legs"], 1):
            sign = "+" if leg.american_odds > 0 else ""
            est = "  [estimated confidence]" if leg.is_estimated_confidence else ""
            print(f"{i}. [{leg.bet_type}] {leg.label}  ({sign}{leg.american_odds}, "
                  f"{leg.probability:.1%}){est}  -- {leg.game}")
        p = _result["parlay"]
        sign = "+" if p["combined_american_odds"] and p["combined_american_odds"] > 0 else ""
        print(f"\nCombined odds: {sign}{p['combined_american_odds']}  "
              f"(decimal {p['combined_decimal_odds']}, ~{p['combined_probability']:.1%} estimated hit rate)")
