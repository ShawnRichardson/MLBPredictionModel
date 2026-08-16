"""
nrfi.py
-------
No-Run-First-Inning predictor: P(neither team scores in the 1st inning)
for today's slate, and the historical-corpus builder + trainer behind it.

SCOPE AND HONESTY NOTE -- read this before trusting or extending the
feature list: this module was built against a specific, researched set of
constraints on what's actually available for free, not the full wishlist
of advanced metrics NRFI bettors often reference. Concretely:
  - xFIP and SIERA are NOT computed here. xFIP needs a league HR/FB%
    assumption this project's data doesn't carry; SIERA is an undisclosed
    FanGraphs regression with no public formula. Fabricating either would
    produce a plausible-looking number that means nothing. FIP IS
    computed instead (see analysis.compute_fip/compute_fip_constant) --
    same spirit (ERA-scale, defense-independent), fully derivable from
    data this project already collects, with its constant solved
    EMPIRICALLY from this corpus's own starters rather than memorized.
  - Hard-hit% and barrel% are NOT computed -- both are Statcast
    (exit-velocity/launch-angle) metrics with no presence in the MLB
    Stats API endpoints this project uses. Ground-ball rate is
    approximated by GO/AO (groundout/airout ratio, MLB's own official
    stat) -- a real, verifiable field, but measured off OUTS specifically,
    not every batted ball, so it's a proxy for groundball TENDENCY, not
    the Statcast ground-ball rate a bettor might see elsewhere.
  - Home-plate umpire strike-zone tendency is NOT included -- no free,
    reliably-fetchable source for aggregated per-umpire zone data exists;
    the umpire's bare identity without that history isn't useful signal.
  - True NRFI-market odds and line movement are NOT fetched -- confirmed
    directly against The Odds API's own docs: this provider has no
    first-inning-only market at all, and even their closest analog
    (first-5-innings period markets) requires a paid Business plan, not
    the free tier this project targets. Line movement additionally needs
    either that same paid snapshot access or a persistently-running
    polling service, neither of which this stateless app has. See
    odds_api.py's module docstring for the same limitation as it applies
    to the moneyline model. What IS included: an "implied total runs"
    feature built from the ordinary (free-tier) h2h + totals markets and
    a documented approximation formula (odds_api.get_todays_market_context
    / _split_implied_runs) -- a related but genuinely different signal
    from a real NRFI line, not a substitute for one.

WHAT IS real and computed here: starting-pitcher ERA/WHIP/K-minus-BB%/
FIP/GO-AO/recent-form, each team's own historical first-inning
scoring/allowing rate (NEW: team.attach_first_inning_data, a per-game
linescore fetch with no batched equivalent -- see its own docstring for
the exact cost, same "opt-in, real added cost" profile as
backtest.py's fetch_lineups), top-3-of-the-order combined OBP/OPS (NEW:
lineup.top_order_rate_stats, reusing career.py's existing per-batter
fetch), team OPS vs. the opposing starter's hand (REUSED unchanged:
backtest._resolve_hand_split_ops), ballpark run factor (REUSED unchanged,
including the point-in-time-by-season fix already applied for the
moneyline model: team.compute_park_factors), and weather including wind
DIRECTION (REUSED: weather_api's existing per-game weather block already
carries wind_direction_deg -- previously fetched but never actually read
by model.py, which only used speed/temp/humidity/condition).

ARCHITECTURE CHOICE -- why this is NOT a home-minus-away DIFFERENCE
feature set the way model.py's moneyline model is: NRFI isn't "which
side is better," it's "do BOTH halves of the 1st go scoreless." A strong
home starter facing a weak away lineup and a strong away starter facing a
weak home lineup should BOTH push the NRFI probability up together, not
cancel out the way a moneyline diff would. So NRFIContext carries each
side's RAW features (this team's own 1st-inning tendency PLUS the
OPPOSING starter's suppression skill, since that's who they actually
face), not a home-minus-away subtraction.

This module deliberately does NOT try to share model.py's train_models/
evaluate/TrainedModel machinery -- NRFI is a single binary classifier
(no run-differential regression side), so most of that machinery doesn't
apply, and forcing a shared abstraction under time pressure risked
destabilizing the working moneyline path for a partial fit. The one
piece that IS 100% generic and safe to reuse as-is: model._build_pipeline
(impute + scale + model, no coupling to FEATURE_NAMES or GameContext).
Evaluation here uses a CHRONOLOGICAL train/test split by default (train
on earlier games, test on the most recent slice) -- the honest way to
measure a system whose real job is predicting FUTURE games, for the same
reason described in this project's own park-factor point-in-time fix.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, List

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score

import mlb_api
import analysis
import team
import lineup
import backtest
import predict
import odds_api
import model
from backtest import _emit  # same coarse-grained progress convention as the rest of this project

DEFAULT_NRFI_MODEL_PATH = os.path.join(model.CACHE_DIR, "nrfi_model.joblib")
MIN_ROWS = 30
STARTER_RECENT_FORM_N = 5  # "recent form (last 3-5 starts)" -- 5 chosen as the upper end of that range

# Single source of truth for feature order, same discipline as model.py's own FEATURE_NAMES.
FEATURE_NAMES = [
    # Home team batting in the BOTTOM of the 1st, facing the AWAY starter
    "home_team_1st_inning_scoring_rate",
    "home_top3_obp",
    "home_top3_ops",
    "home_team_ops_vs_opposing_hand",
    "away_starter_era",
    "away_starter_whip",
    "away_starter_k_minus_bb_pct",
    "away_starter_fip",
    "away_starter_go_ao",
    "away_starter_recent_era",
    "away_team_1st_inning_allowed_rate",
    # Away team batting in the TOP of the 1st, facing the HOME starter
    "away_team_1st_inning_scoring_rate",
    "away_top3_obp",
    "away_top3_ops",
    "away_team_ops_vs_opposing_hand",
    "home_starter_era",
    "home_starter_whip",
    "home_starter_k_minus_bb_pct",
    "home_starter_fip",
    "home_starter_go_ao",
    "home_starter_recent_era",
    "home_team_1st_inning_allowed_rate",
    # Shared context (not a per-side value)
    "park_factor",
    "temp_c",
    "wind_kmh",
    "wind_direction_deg",
    "humidity_pct",
    "is_night",
    "implied_total_runs",
]


# ---------------------------------------------------------------------------
# Input contract
# ---------------------------------------------------------------------------

@dataclass
class NRFISideFeatures:
    """
    One BATTING side's features for their half of the first inning. Named
    around the team that's UP TO BAT: for the home side this is the home
    team's own 1st-inning offensive tendency PLUS the AWAY starting
    pitcher's suppression skill, since the away starter is who the home
    team actually faces in the bottom of the 1st (mirrors exactly how
    backtest.py's hand_split_ops already cross-wires "this team's OPS vs.
    the hand of the pitcher they're actually facing").
    """
    team_1st_inning_scoring_rate: Optional[float] = None
    top3_obp: Optional[float] = None
    top3_ops: Optional[float] = None
    team_ops_vs_opposing_hand: Optional[float] = None
    opposing_starter_era: Optional[float] = None
    opposing_starter_whip: Optional[float] = None
    opposing_starter_k_minus_bb_pct: Optional[float] = None
    opposing_starter_fip: Optional[float] = None
    opposing_starter_go_ao: Optional[float] = None
    opposing_starter_recent_era: Optional[float] = None
    opposing_team_1st_inning_allowed_rate: Optional[float] = None


@dataclass
class NRFIContext:
    """Both batting sides' features, plus shared (non-per-side) context."""
    home: NRFISideFeatures
    away: NRFISideFeatures
    park_factor: float = 1.0
    temp_c: Optional[float] = None
    wind_kmh: Optional[float] = None
    wind_direction_deg: Optional[float] = None
    humidity_pct: Optional[float] = None
    is_night: bool = True
    implied_total_runs: Optional[float] = None  # odds_api.get_todays_market_context -- live-only,
        # same free-tier-covers-current-odds-only limitation as model.py's market_implied_home_prob.
        # None for essentially every historical training row.
    # Bookkeeping only -- not fed into the model.
    date: Optional[str] = None
    game_pk: Optional[int] = None
    home_team_id: Optional[int] = None
    away_team_id: Optional[int] = None


@dataclass
class NRFITrainingRow:
    """One labeled historical game."""
    context: NRFIContext
    no_run_first_inning: int  # 1 if BOTH halves of the 1st were scoreless, else 0


def build_feature_vector(context: NRFIContext) -> List[Optional[float]]:
    """
    Turns an NRFIContext into a flat list of floats/None, in FEATURE_NAMES
    order -- same contract as model.py's build_feature_vector (None
    becomes NaN, mean-imputed inside the fitted pipeline, not here).
    """
    h, a = context.home, context.away
    vector = [
        h.team_1st_inning_scoring_rate,
        h.top3_obp,
        h.top3_ops,
        h.team_ops_vs_opposing_hand,
        h.opposing_starter_era,
        h.opposing_starter_whip,
        h.opposing_starter_k_minus_bb_pct,
        h.opposing_starter_fip,
        h.opposing_starter_go_ao,
        h.opposing_starter_recent_era,
        h.opposing_team_1st_inning_allowed_rate,
        a.team_1st_inning_scoring_rate,
        a.top3_obp,
        a.top3_ops,
        a.team_ops_vs_opposing_hand,
        a.opposing_starter_era,
        a.opposing_starter_whip,
        a.opposing_starter_k_minus_bb_pct,
        a.opposing_starter_fip,
        a.opposing_starter_go_ao,
        a.opposing_starter_recent_era,
        a.opposing_team_1st_inning_allowed_rate,
        context.park_factor,
        context.temp_c,
        context.wind_kmh,
        context.wind_direction_deg,
        context.humidity_pct,
        float(bool(context.is_night)),
        context.implied_total_runs,
    ]
    assert len(vector) == len(FEATURE_NAMES), (
        f"build_feature_vector returned {len(vector)} values but FEATURE_NAMES has "
        f"{len(FEATURE_NAMES)} -- these must always match 1:1."
    )
    return vector


def missing_feature_count(context: NRFIContext) -> int:
    """How many of this game's features came back None (imputed) -- a
    data-completeness signal, same purpose as model.py's version."""
    return sum(1 for v in build_feature_vector(context) if v is None)


# ---------------------------------------------------------------------------
# Per-side feature computation (shared by corpus building and live prediction)
# ---------------------------------------------------------------------------

def build_nrfi_side_features(batting_team_id, batting_team_history, opposing_team_id,
                              opposing_team_history, opposing_starter_id, starter_cache,
                              as_of_date, season, top3_batter_ids, fip_constant):
    """
    Builds one batting side's NRFISideFeatures. Public and reused by both
    the historical corpus builder and the live predict_todays_nrfi --
    same "one implementation, not two that could drift" reasoning as
    backtest.py's build_team_game_features.

    batting_team_history / opposing_team_history: point-in-time team game
    histories (team.get_team_history's output), already enriched with
    first-inning data via team.attach_first_inning_data by the caller.
    starter_cache: {pitcher_id: career game log}, from backtest.
    build_starter_cache, reused unchanged.
    top3_batter_ids: the batting side's own top-3-of-the-order player IDs
    in order (from mlb_api.get_boxscore_lineup for historical rows, or
    the live confirmed lineup for today's games), or None if not fetched
    -- degrades to None/imputed top3_obp/top3_ops, not a crash.
    """
    prior_season = season - 1

    own_rates = team.first_inning_rates(batting_team_history, as_of_date=as_of_date)
    opp_rates = team.first_inning_rates(opposing_team_history, as_of_date=as_of_date)

    top3 = None
    if top3_batter_ids:
        top3 = lineup.top_order_rate_stats(top3_batter_ids, as_of_date, n=3)

    hand_split_ops = backtest._resolve_hand_split_ops(batting_team_id, prior_season, opposing_starter_id)

    starter_games = starter_cache.get(opposing_starter_id) or []
    prior_starter_games = [g for g in starter_games if g.get("date") and g["date"] < as_of_date]
    starter_stats = analysis.compute_pitching_rate_stats([g["stat"] for g in prior_starter_games])
    has_starter_data = bool(starter_stats["games"])
    starter_fip = analysis.compute_fip(starter_stats, fip_constant) if has_starter_data else None
    recent_stats = (analysis.recent_form(prior_starter_games, "pitching", last_n=STARTER_RECENT_FORM_N)
                    if prior_starter_games else None)

    return NRFISideFeatures(
        team_1st_inning_scoring_rate=own_rates.get("scored_pct"),
        top3_obp=top3.get("OBP") if top3 else None,
        top3_ops=top3.get("OPS") if top3 else None,
        team_ops_vs_opposing_hand=hand_split_ops,
        opposing_starter_era=starter_stats.get("ERA") if has_starter_data else None,
        opposing_starter_whip=starter_stats.get("WHIP") if has_starter_data else None,
        opposing_starter_k_minus_bb_pct=starter_stats.get("K_MINUS_BB_PCT"),
        opposing_starter_fip=starter_fip,
        opposing_starter_go_ao=starter_stats.get("GO_AO"),
        opposing_starter_recent_era=recent_stats.get("ERA") if recent_stats and recent_stats["games"] else None,
        opposing_team_1st_inning_allowed_rate=opp_rates.get("allowed_pct"),
    )


# ---------------------------------------------------------------------------
# Historical training corpus
# ---------------------------------------------------------------------------

def _build_nrfi_training_row(home_tid, away_tid, home_rec, away_rec, team_histories,
                              starter_cache, park_factors_by_season, fip_constant, fetch_lineups=False):
    game_date = home_rec["date"]
    season = int(game_date[:4])

    top3_home_ids = top3_away_ids = None
    if fetch_lineups:
        # ONE boxscore fetch per game (not per side) -- same cost/pattern as backtest.py's
        # own fetch_lineups path for the moneyline model's lineup_ops_deviation feature.
        try:
            boxscore = mlb_api.get_boxscore_lineup(home_rec.get("gamePk"))
        except Exception:
            boxscore = {"home": [], "away": []}
        top3_home_ids = boxscore.get("home") or None
        top3_away_ids = boxscore.get("away") or None

    home_features = build_nrfi_side_features(
        batting_team_id=home_tid, batting_team_history=team_histories[home_tid],
        opposing_team_id=away_tid, opposing_team_history=team_histories[away_tid],
        opposing_starter_id=away_rec.get("own_starter_id"), starter_cache=starter_cache,
        as_of_date=game_date, season=season, top3_batter_ids=top3_home_ids, fip_constant=fip_constant,
    )
    away_features = build_nrfi_side_features(
        batting_team_id=away_tid, batting_team_history=team_histories[away_tid],
        opposing_team_id=home_tid, opposing_team_history=team_histories[home_tid],
        opposing_starter_id=home_rec.get("own_starter_id"), starter_cache=starter_cache,
        as_of_date=game_date, season=season, top3_batter_ids=top3_away_ids, fip_constant=fip_constant,
    )

    weather = home_rec.get("weather") or {}
    season_park_factors = park_factors_by_season.get(season) or {}
    venue_factor = (season_park_factors.get(home_rec.get("venue_id")) or {}).get("factor", 1.0)

    context = NRFIContext(
        home=home_features, away=away_features, park_factor=venue_factor,
        temp_c=weather.get("temperature_c"), wind_kmh=weather.get("wind_speed_kmh"),
        wind_direction_deg=weather.get("wind_direction_deg"), humidity_pct=weather.get("humidity_pct"),
        is_night=(home_rec.get("day_night") == "night"),
        implied_total_runs=None,  # no free historical odds source -- see module docstring
        date=game_date, game_pk=home_rec.get("gamePk"), home_team_id=home_tid, away_team_id=away_tid,
    )

    # home_rec's first_inning_runs_for/against are already is_home-relative resolved by
    # team.attach_first_inning_data: for the HOME team's own record, runs_for is the
    # bottom-of-the-1st (home) total and runs_against is the top-of-the-1st (away) total.
    home_1st = home_rec["first_inning_runs_for"]
    away_1st = home_rec["first_inning_runs_against"]
    no_run_first_inning = 1 if (home_1st == 0 and away_1st == 0) else 0

    return NRFITrainingRow(context=context, no_run_first_inning=no_run_first_inning)


def build_nrfi_training_corpus(seasons, team_ids=None, use_cache=True, fetch_lineups=False,
                                max_workers=backtest.DEFAULT_MAX_WORKERS,
                                progress=False, progress_callback=None):
    """
    Builds the full list of NRFITrainingRow objects for the given seasons.
    Reuses backtest.py's team-history and starter-career machinery
    UNCHANGED (same disk cache the moneyline model already populates --
    running this after backtest.py's own corpus build for overlapping
    seasons/teams costs nothing extra for that part), then layers on the
    NRFI-specific first-inning enrichment (real added cost -- see
    team.attach_first_inning_data's docstring) and an empirically-derived
    FIP constant.

    fetch_lineups=True adds ONE extra API call PER GAME (mlb_api.
    get_boxscore_lineup, no batched equivalent) to populate top3_obp/
    top3_ops from real historical top-of-the-order batters instead of
    leaving them None/imputed -- same opt-in-only cost tradeoff as
    backtest.py's own fetch_lineups flag, and stacks with the first-inning
    enrichment's own per-game cost (both are per-game fetches, so turning
    this on roughly triples the per-game API-call count for this corpus:
    one for first-inning linescore, one for the boxscore lineup, plus
    whatever team-history/starter-career calls the underlying data needed
    anyway). Off by default for exactly that reason.
    """
    seasons = list(seasons)
    team_ids = list(team_ids) if team_ids is not None else [tid for tid, _ in mlb_api.get_all_team_ids()]

    _emit(progress, progress_callback,
          f"Building team histories: {len(team_ids)} teams x seasons {seasons} ({max_workers} concurrent)")
    team_histories = backtest.build_team_histories(team_ids, seasons, use_cache=use_cache, fetch_weather=True,
                                                     progress=progress, progress_callback=progress_callback,
                                                     max_workers=max_workers)

    _emit(progress, progress_callback,
          "\nAttaching first-inning data (one extra API call per game, cached to disk -- "
          "the slow, NRFI-specific part of this build)...")
    done = 0
    for tid, games in team_histories.items():
        team.attach_first_inning_data(games, tid, use_cache=use_cache, progress=False)
        done += 1
        if done % 5 == 0 or done == len(team_histories):
            _emit(progress, progress_callback, f"  [{done}/{len(team_histories)}] teams' first-inning data attached")

    starter_ids = backtest.collect_starter_ids(team_histories)
    _emit(progress, progress_callback,
          f"\nFetching career stats for {len(starter_ids)} unique starters ({max_workers} concurrent)...")
    starter_cache = backtest.build_starter_cache(starter_ids, progress=progress, progress_callback=progress_callback,
                                                  max_workers=max_workers)

    all_starter_stats = []
    for games in starter_cache.values():
        s = analysis.compute_pitching_rate_stats([g["stat"] for g in games])
        if s["games"]:
            all_starter_stats.append(s)
    fip_constant = analysis.compute_fip_constant(all_starter_stats)
    _emit(progress, progress_callback,
          f"\nEmpirically-derived FIP constant for this corpus ({len(all_starter_stats)} starters): {fip_constant}")

    seasons_present = sorted({
        int(g["date"][:4]) for games in team_histories.values() for g in games if g.get("date")
    })
    park_factors_by_season = {
        season: team.compute_park_factors(team_histories, as_of_date=f"{season}-01-01")
        for season in seasons_present
    }

    if fetch_lineups:
        _emit(progress, progress_callback,
              "\nfetch_lineups=True: fetching one boxscore per game for real top-3-hitter data -- "
              "adds real time, by design (see this function's docstring)")

    by_team_by_pk = {tid: {g["gamePk"]: g for g in games if g.get("gamePk") is not None}
                      for tid, games in team_histories.items()}

    rows = []
    seen_pks = set()
    skipped = 0
    for tid, games in team_histories.items():
        for home_rec in games:
            pk = home_rec.get("gamePk")
            if not home_rec.get("is_home") or pk is None or pk in seen_pks:
                continue
            seen_pks.add(pk)

            away_tid = home_rec.get("opponent_id")
            away_rec = by_team_by_pk.get(away_tid, {}).get(pk)
            if away_rec is None:
                skipped += 1
                continue

            if home_rec.get("first_inning_runs_for") is None or home_rec.get("first_inning_runs_against") is None:
                skipped += 1  # no first-inning label available for this game -- can't train on it
                continue

            try:
                rows.append(_build_nrfi_training_row(tid, away_tid, home_rec, away_rec, team_histories,
                                                       starter_cache, park_factors_by_season, fip_constant,
                                                       fetch_lineups=fetch_lineups))
            except Exception as e:
                skipped += 1
                _emit(progress, progress_callback, f"    skipped game {pk}: {e}")

    _emit(progress, progress_callback,
          f"\nBuilt {len(rows)} NRFI training rows ({skipped} games skipped: missing first-inning "
          f"data, missing opponent data, or errors).")
    return rows, fip_constant


# ---------------------------------------------------------------------------
# Model definition / training
# ---------------------------------------------------------------------------

@dataclass
class NRFITrainedModel:
    pipeline: object
    feature_names: List[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    n_train_rows: int = 0
    fip_constant: Optional[float] = None
    logreg_c: float = 1.0


@dataclass
class NRFIEvaluationResult:
    n_test: int
    accuracy: float
    log_loss: float
    brier_score: float
    roc_auc: Optional[float]
    nrfi_base_rate: float  # how often NRFI actually happened in the held-out test set --
                            # context for accuracy (a model that always guesses "no" can
                            # look deceptively accurate if the base rate itself is high)
    predictions: List[dict]


def _rows_to_arrays(rows: List[NRFITrainingRow]):
    X = np.array([build_feature_vector(r.context) for r in rows], dtype=float)
    y = np.array([r.no_run_first_inning for r in rows], dtype=int)
    return X, y


def train_nrfi_model(rows: List[NRFITrainingRow], test_size: float = 0.2, random_state: Optional[int] = None,
                      logreg_c: float = 1.0, split_method: str = "chronological", fip_constant: Optional[float] = None):
    """
    Fits a single LogisticRegression classifier (impute + scale + model,
    via model._build_pipeline reused as-is -- fully generic, no reason to
    duplicate it). No regression side: NRFI has no run-differential
    equivalent to predict, just P(no run in the 1st).

    split_method: "chronological" (default) trains on the earliest
    (1-test_size) fraction of games BY DATE and tests on the most recent
    slice -- the honest way to evaluate a system whose real job is
    predicting FUTURE games, for the same reason this project's park
    factors were made point-in-time-by-season rather than computed
    globally across a whole multi-season corpus. "random" reproduces a
    plain shuffled, label-stratified split for direct comparison if
    wanted. Every row's own FEATURES are point-in-time correct either
    way (see team.py/backtest.py's as_of_date filtering) -- this
    parameter only controls which rows end up in the held-out set.

    Returns (NRFITrainedModel, NRFIEvaluationResult).
    """
    if len(rows) < MIN_ROWS:
        raise ValueError(
            f"Only {len(rows)} NRFI training rows -- need at least {MIN_ROWS} (and realistically "
            f"many more) before a train/test split means anything with {len(FEATURE_NAMES)} features. "
            f"Widen the season/team range."
        )

    if split_method == "chronological":
        sorted_rows = sorted(rows, key=lambda r: r.context.date or "")
        n_test = max(1, round(len(sorted_rows) * test_size))
        if n_test >= len(sorted_rows):
            raise ValueError(f"test_size={test_size} leaves no training rows out of {len(sorted_rows)} total.")
        train_rows, test_rows = sorted_rows[:-n_test], sorted_rows[-n_test:]
        X_train, y_train = _rows_to_arrays(train_rows)
        X_test, y_test = _rows_to_arrays(test_rows)
    elif split_method == "random":
        X, y = _rows_to_arrays(rows)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=True, random_state=random_state, stratify=y,
        )
    else:
        raise ValueError(f"split_method must be 'chronological' or 'random', got {split_method!r}")

    pipeline = model._build_pipeline(LogisticRegression(C=logreg_c, max_iter=1000))
    pipeline.fit(X_train, y_train)

    trained = NRFITrainedModel(pipeline=pipeline, n_train_rows=len(X_train),
                                fip_constant=fip_constant, logreg_c=logreg_c)
    result = evaluate_nrfi(pipeline, X_test, y_test)
    return trained, result


def evaluate_nrfi(pipeline, X_test, y_test) -> NRFIEvaluationResult:
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    n = len(X_test)

    accuracy = accuracy_score(y_test, pred)
    ll = log_loss(y_test, proba, labels=[0, 1])
    brier = brier_score_loss(y_test, proba)
    try:
        auc = roc_auc_score(y_test, proba)
    except ValueError:
        auc = None  # only one class present in a small/unlucky test split

    predictions = [
        {"predicted_nrfi_prob": round(float(proba[i]), 3), "actual_nrfi": int(y_test[i])}
        for i in range(n)
    ]

    return NRFIEvaluationResult(
        n_test=n,
        accuracy=round(float(accuracy), 3),
        log_loss=round(float(ll), 3),
        brier_score=round(float(brier), 3),
        roc_auc=round(float(auc), 3) if auc is not None else None,
        nrfi_base_rate=round(float(np.mean(y_test)), 3) if n else 0.0,
        predictions=predictions,
    )


def save_nrfi_model(trained_model: NRFITrainedModel, path: Optional[str] = None):
    path = path or DEFAULT_NRFI_MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(trained_model, path)
    return path


def load_nrfi_model(path: Optional[str] = None) -> NRFITrainedModel:
    """
    Loads a previously-trained NRFI model and validates its feature_names
    match the CURRENT FEATURE_NAMES exactly -- same reasoning and same
    failure mode this guards against as model.py's own load_model (a
    stale model trained before a feature-list change fails deep inside
    sklearn with no indication of why, or worse, silently mismatches
    columns if the count happens to still match).
    """
    path = path or DEFAULT_NRFI_MODEL_PATH
    trained_model = joblib.load(path)

    if trained_model.feature_names != FEATURE_NAMES:
        old_set, new_set = set(trained_model.feature_names), set(FEATURE_NAMES)
        added, removed = new_set - old_set, old_set - new_set
        detail_parts = []
        if added:
            detail_parts.append(f"new features not in the saved model: {sorted(added)}")
        if removed:
            detail_parts.append(f"features in the saved model no longer used: {sorted(removed)}")
        if not detail_parts:
            detail_parts.append("same feature names, but in a different order")
        raise ValueError(
            f"This saved NRFI model ({path}) was trained with {len(trained_model.feature_names)} "
            f"features; the current code expects {len(FEATURE_NAMES)}. {'; '.join(detail_parts)}. "
            f"Retrain before predicting again."
        )

    return trained_model


def run_nrfi_backtest(seasons, team_ids=None, test_size=0.2, random_state=None, use_cache=True,
                       fetch_lineups=False, split_method="chronological",
                       max_workers=backtest.DEFAULT_MAX_WORKERS, progress=False,
                       progress_callback=None, save_path=None):
    """
    End-to-end: build the historical NRFI corpus, train, report held-out
    evaluation, save the trained model -- same shape as backtest.
    run_backtest for the moneyline model.
    """
    rows, fip_constant = build_nrfi_training_corpus(
        seasons, team_ids=team_ids, use_cache=use_cache, fetch_lineups=fetch_lineups,
        max_workers=max_workers, progress=progress, progress_callback=progress_callback,
    )

    held_out_pct = int(test_size * 100)
    _emit(progress, progress_callback,
          f"\nTraining NRFI model on {len(rows)} games ({held_out_pct}% held out, {split_method} split)...")
    trained, result = train_nrfi_model(rows, test_size=test_size, random_state=random_state,
                                        split_method=split_method, fip_constant=fip_constant)

    _emit(progress, progress_callback, f"\nHeld-out NRFI test results ({result.n_test} games):")
    _emit(progress, progress_callback, f"  Accuracy: {result.accuracy}   (NRFI actually happened "
                                        f"in {result.nrfi_base_rate:.1%} of held-out games)")
    _emit(progress, progress_callback,
          f"  Brier score: {result.brier_score}   Log loss: {result.log_loss}   AUC: {result.roc_auc}")

    path = save_nrfi_model(trained, save_path)
    _emit(progress, progress_callback, f"\nNRFI model saved to {path}")

    return trained, result, rows


# ---------------------------------------------------------------------------
# Live prediction for today's / a given date's slate
# ---------------------------------------------------------------------------

def predict_nrfi_game(trained_model: NRFITrainedModel, context: NRFIContext) -> float:
    """P(no run in the first inning) for one game, in [0, 1]."""
    x = np.array([build_feature_vector(context)], dtype=float)
    prob = float(trained_model.pipeline.predict_proba(x)[0, 1])
    return round(prob, 3)


def predict_todays_nrfi(date_str=None, model_path=None, use_cache=True, progress=False, progress_callback=None):
    """
    Returns a list of prediction dicts, one per today's game with a
    confirmed probable starter on both sides (REUSES predict.
    get_slate_games unchanged -- same slate-eligibility rule as the
    moneyline model), sorted highest-NRFI-probability first.

    Live cost is bounded and cheap relative to a historical corpus build:
    team.attach_first_inning_data only needs to cover each playing team's
    OWN last ~1-2 seasons of games (already fetched for other features
    anyway), not a full-league multi-season sweep, and top-3-hitter data
    comes from the SAME confirmed-lineup hydration predict.py's own
    lineup_ops_deviation feature already reads -- no additional live-only
    cost beyond what get_slate_games already fetches.
    """
    slate = predict.get_slate_games(date_str)
    if not slate:
        _emit(progress, progress_callback,
              "No games with confirmed probable pitchers on both sides yet -- try again closer to first pitch.")
        return []

    trained = load_nrfi_model(model_path)

    team_ids = sorted({g["home_team_id"] for g in slate} | {g["away_team_id"] for g in slate})
    current_season = datetime.now(timezone.utc).year
    seasons = [current_season - 1, current_season]

    _emit(progress, progress_callback, f"Fetching recent history for {len(team_ids)} teams playing today...")
    team_histories = backtest.build_team_histories(team_ids, seasons, use_cache=use_cache, fetch_weather=True,
                                                     progress=progress, progress_callback=progress_callback)

    _emit(progress, progress_callback, "Attaching first-inning data for these teams' recent games...")
    for tid, games in team_histories.items():
        team.attach_first_inning_data(games, tid, use_cache=use_cache, progress=False)

    starter_ids = {g["home_pitcher_id"] for g in slate} | {g["away_pitcher_id"] for g in slate}
    _emit(progress, progress_callback, f"Fetching career stats for {len(starter_ids)} probable starters...")
    starter_cache = backtest.build_starter_cache(starter_ids, progress=progress, progress_callback=progress_callback)

    all_starter_stats = []
    for games in starter_cache.values():
        s = analysis.compute_pitching_rate_stats([g["stat"] for g in games])
        if s["games"]:
            all_starter_stats.append(s)
    fip_constant = analysis.compute_fip_constant(all_starter_stats) or trained.fip_constant

    park_factors = team.compute_park_factors(team_histories)  # live: as_of_date=None is correct here --
                                                                # every collected game already happened
    venue_coords_cache = {}
    today_str = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    _emit(progress, progress_callback, "Fetching implied run totals (if ODDS_API_KEY is configured)...")
    market_context = odds_api.get_todays_market_context()

    predictions = []
    for g in slate:
        weather, day_night = predict._forecast_weather_for_game(g["venue_id"], g["game_date"], venue_coords_cache)

        home_top3 = (g.get("home_lineup_ids") or [])[:3] or None
        away_top3 = (g.get("away_lineup_ids") or [])[:3] or None

        try:
            home_features = build_nrfi_side_features(
                batting_team_id=g["home_team_id"], batting_team_history=team_histories[g["home_team_id"]],
                opposing_team_id=g["away_team_id"], opposing_team_history=team_histories[g["away_team_id"]],
                opposing_starter_id=g["away_pitcher_id"], starter_cache=starter_cache,
                as_of_date=today_str, season=current_season, top3_batter_ids=home_top3, fip_constant=fip_constant,
            )
            away_features = build_nrfi_side_features(
                batting_team_id=g["away_team_id"], batting_team_history=team_histories[g["away_team_id"]],
                opposing_team_id=g["home_team_id"], opposing_team_history=team_histories[g["home_team_id"]],
                opposing_starter_id=g["home_pitcher_id"], starter_cache=starter_cache,
                as_of_date=today_str, season=current_season, top3_batter_ids=away_top3, fip_constant=fip_constant,
            )
        except Exception as e:
            _emit(progress, progress_callback, f"  skipped {g['away_team_name']} @ {g['home_team_name']}: {e}")
            continue

        mkt = market_context.get((g["home_team_name"], g["away_team_name"])) or {}

        context = NRFIContext(
            home=home_features, away=away_features,
            park_factor=(park_factors.get(g["venue_id"]) or {}).get("factor", 1.0),
            temp_c=(weather or {}).get("temperature_c"), wind_kmh=(weather or {}).get("wind_speed_kmh"),
            wind_direction_deg=(weather or {}).get("wind_direction_deg"),
            humidity_pct=(weather or {}).get("humidity_pct"),
            is_night=(day_night == "night"), implied_total_runs=mkt.get("total_runs"),
            date=today_str, game_pk=g["game_pk"], home_team_id=g["home_team_id"], away_team_id=g["away_team_id"],
        )

        prob = predict_nrfi_game(trained, context)
        predictions.append({
            "matchup": f"{g['away_team_name']} @ {g['home_team_name']}",
            "venue": g["venue_name"],
            "home_pitcher": g["home_pitcher_name"], "away_pitcher": g["away_pitcher_name"],
            "nrfi_probability": prob,
            "context": context,
            "n_imputed": missing_feature_count(context),
        })

    predictions.sort(key=lambda p: p["nrfi_probability"], reverse=True)
    _emit(progress, progress_callback, f"\n{len(predictions)} NRFI prediction(s) ready.")
    return predictions




