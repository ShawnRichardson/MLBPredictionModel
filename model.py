"""
model.py
--------
Turns a game's already-collected features into a prediction: P(home wins),
P(away wins), and expected run differential ("spread" -- our own projected
margin, not a real betting line; see README/plan notes on why).
 
SCOPE: this file does no data fetching. It doesn't know about mlb_api.py,
weather_api.py, career.py, or the live MLB API at all -- it consumes plain,
already-resolved numbers (via GameContext/TeamGameFeatures below) and turns
them into a feature vector, then a prediction. Building the actual
historical training corpus (fetching team histories, fetching starter
careers, deduplicating games) is backtest.py's job, not built yet.
 
CRITICAL CONTRACT -- point-in-time correctness is NOT enforced here:
every number inside a GameContext must already reflect only information
that would genuinely have been available before that game, for TRAINING
rows. This module trusts the caller. For a live "today" prediction this is
automatic (today's data literally can't include future games). For a
historical training row, the caller (backtest.py) must have already
applied an as_of_date cutoff via team.py's point-in-time-aware functions
(recent_form, season_form, home_road_splits, rest_info) and via career.py's
own game-log date filtering for starter stats. Season-only endpoints with
no date-cutoff support FOR THE CURRENT SEASON (team.season_rate_stats,
team.handedness_splits, team.fielding_profile -- see team.py's module
docstring) are still usable in training, but only by always sourcing them
from the most recently COMPLETED season relative to the game being
featurized. A finished season is fixed historical fact, so that's
leak-free whether the game in question is today's or a historical
backtest row from years ago -- one rule, not a different one for training
vs. predicting. That's why TeamGameFeatures below stores
prior_season_ops/prior_season_fielding_pct/hand_split_ops rather than
"season_ops" -- the "prior" in the name is load-bearing, not decorative:
it is always the season before the one being predicted, full stop.
 
team.injury_count is different and doesn't need the prior-season
workaround: mlb_api.get_40man_roster's `date` parameter means the 40-man
roster (and therefore IL status) can be queried as of a specific historical
date directly, confirmed against a documented usage example. So
injury_count below is sourced identically for training rows and live
predictions -- no substitution needed for that one.
 
Missing values (None) are allowed throughout -- they become NaN and are
mean-imputed by a fitted SimpleImputer inside the model pipeline, using
values learned from the TRAINING set (not a hardcoded league-average
guess), applied identically at both training and prediction time.
"""
 
import os
from dataclasses import dataclass, field, asdict
from typing import Optional, List
 
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss, roc_auc_score,
    mean_absolute_error, mean_squared_error,
)
 
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mlb_analyzer")
DEFAULT_MODEL_PATH = os.path.join(CACHE_DIR, "model.joblib")
 
# Standard MLB run line. There's no real odds/lines data source in this
# project (see README) -- this is used only to evaluate how often OUR OWN
# projected margin would have covered a conventional line, not a real one.
STANDARD_RUN_LINE = 1.5
 
# Single source of truth for feature order -- build_feature_vector,
# training, and prediction all key off this list, so it can't silently
# drift out of sync with itself.
FEATURE_NAMES = [
    "recent_offense_diff",       # home recent runs-for avg  - away recent runs-for avg
    "recent_defense_diff",       # away recent runs-against  - home recent runs-against (lower=better defense)
    "season_offense_diff",
    "season_defense_diff",
    "home_road_offense_diff",    # home's HOME offense       - away's ROAD offense
    "home_road_defense_diff",    # away's ROAD runs-against  - home's HOME runs-against
    "pythag_diff",               # home pythag win%          - away pythag win%
    "prior_ops_diff",            # home prior-season team OPS - away prior-season team OPS
    "prior_fielding_diff",       # home prior-season fielding% - away prior-season fielding%
    "hand_split_ops_diff",       # home OPS vs today's opposing hand - away OPS vs today's opposing hand (prior season)
    "starter_era_diff",          # away starter ERA          - home starter ERA (lower ERA = better)
    "starter_whip_diff",
    "starter_k_pct_diff",        # home starter K%           - away starter K%
    "starter_bb_pct_diff",       # away starter BB%          - home starter BB% (lower BB% = better)
    "starter_ip_per_start_diff", # home starter IP/start     - away starter IP/start
    "bullpen_era_diff",          # away bullpen proxy ERA    - home bullpen proxy ERA
    "bullpen_workload_diff",     # away recent bullpen IP    - home recent bullpen IP (more IP = more tired)
    "rest_days_diff",            # home rest days            - away rest days
    "day_after_night_diff",      # away is_day_after_night   - home is_day_after_night (as 0/1)
    "injury_count_diff",         # away IL count             - home IL count (fewer injuries = better)
    "lineup_deviation_diff",     # home lineup OPS deviation - away lineup OPS deviation from own baseline
    "park_factor",               # shared context, not a diff -- same value for both teams
    "temp_c",
    "wind_kmh",
    "humidity_pct",
    "is_rain",
    "is_night",
    "market_implied_home_prob",  # odds_api.py -- live-only, see GameContext's field comment
]
 
 
# ---------------------------------------------------------------------------
# Input contract
# ---------------------------------------------------------------------------
 
@dataclass
class TeamGameFeatures:
    """
    Already-resolved numbers for ONE team's side of ONE game. Every field is
    Optional -- None means "couldn't be computed" (thin sample, early
    season, dome game with no weather, etc.) and is handled by imputation,
    not by this dataclass. See module docstring for the point-in-time
    contract these values must satisfy.
    """
    recent_runs_for: Optional[float] = None
    recent_runs_against: Optional[float] = None
    season_runs_for: Optional[float] = None
    season_runs_against: Optional[float] = None
    home_or_road_runs_for: Optional[float] = None      # home split if this side is home today, road split if away
    home_or_road_runs_against: Optional[float] = None
    pythag_win_pct: Optional[float] = None
    prior_season_ops: Optional[float] = None           # team.season_rate_stats, ALWAYS the season before this one
    prior_season_fielding_pct: Optional[float] = None  # team.fielding_profile, same prior-season rule
    hand_split_ops: Optional[float] = None             # this team's prior-season OPS vs TODAY's opposing starter's hand
                                                        # (caller resolves which side -- vs_lhp/vs_rhp -- applies)
    starter_era: Optional[float] = None                # already fallback-adjusted by the caller if thin sample
    starter_whip: Optional[float] = None
    starter_k_pct: Optional[float] = None              # no team-level fallback for a thin-sample starter -- None
    starter_bb_pct: Optional[float] = None              # is just imputed by the pipeline like any other gap
    starter_ip_per_start: Optional[float] = None
    bullpen_era_proxy: Optional[float] = None
    bullpen_recent_workload: Optional[float] = None
    rest_days: Optional[float] = None
    is_day_after_night: bool = False
    injury_count: Optional[float] = None               # team.injury_count -- point-in-time correct via the
                                                        # roster endpoint's date param, no prior-season rule needed
    lineup_ops_deviation: Optional[float] = None        # lineup.py -- see its module docstring for the
                                                        # live-cheap/historical-expensive cost asymmetry
 
 
@dataclass
class GameContext:
    """Both sides of one game, plus shared (non-differenced) context."""
    home: TeamGameFeatures
    away: TeamGameFeatures
    park_factor: float = 1.0            # 1.0 = league-neutral, from team.compute_park_factors
    temp_c: Optional[float] = None
    wind_kmh: Optional[float] = None
    humidity_pct: Optional[float] = None
    is_rain: bool = False
    is_night: bool = True
    market_implied_home_prob: Optional[float] = None  # odds_api.py -- see its docstring for the
        # live-only, not-trainable-yet limitation. None for virtually every historical training
        # row (no free historical odds source), populated for real by predict.py when available.
    # Bookkeeping only -- not fed into the model, just carried along for
    # reporting/debugging so a caller can trace a prediction back to a game.
    date: Optional[str] = None
    game_pk: Optional[int] = None
    home_team_id: Optional[int] = None
    away_team_id: Optional[int] = None
 
 
@dataclass
class TrainingRow:
    """One labeled historical game."""
    context: GameContext
    home_win: int      # 1 or 0
    run_diff: float     # home_runs - away_runs
 
 
# ---------------------------------------------------------------------------
# Feature vector construction
# ---------------------------------------------------------------------------
 
def _diff(home_val, away_val):
    """home - away, propagating None (becomes NaN -> imputed) if either side
    is missing, rather than silently treating a missing value as zero."""
    if home_val is None or away_val is None:
        return None
    return home_val - away_val
 
 
def build_feature_vector(context: GameContext) -> List[Optional[float]]:
    """
    Turns a GameContext into a flat list of floats/None, in FEATURE_NAMES
    order. None entries become NaN when converted to a numpy array, and are
    mean-imputed inside the trained pipeline -- this function itself does
    no imputation, so the same vector is valid whether it's headed into
    fitting (imputer learns the fill value) or prediction (imputer already
    fit).
    """
    h, a = context.home, context.away
    vector = [
        _diff(h.recent_runs_for, a.recent_runs_for),
        _diff(a.recent_runs_against, h.recent_runs_against),
        _diff(h.season_runs_for, a.season_runs_for),
        _diff(a.season_runs_against, h.season_runs_against),
        _diff(h.home_or_road_runs_for, a.home_or_road_runs_for),
        _diff(a.home_or_road_runs_against, h.home_or_road_runs_against),
        _diff(h.pythag_win_pct, a.pythag_win_pct),
        _diff(h.prior_season_ops, a.prior_season_ops),
        _diff(h.prior_season_fielding_pct, a.prior_season_fielding_pct),
        _diff(h.hand_split_ops, a.hand_split_ops),
        _diff(a.starter_era, h.starter_era),
        _diff(a.starter_whip, h.starter_whip),
        _diff(h.starter_k_pct, a.starter_k_pct),
        _diff(a.starter_bb_pct, h.starter_bb_pct),
        _diff(h.starter_ip_per_start, a.starter_ip_per_start),
        _diff(a.bullpen_era_proxy, h.bullpen_era_proxy),
        _diff(a.bullpen_recent_workload, h.bullpen_recent_workload),
        _diff(h.rest_days, a.rest_days),
        float(bool(a.is_day_after_night)) - float(bool(h.is_day_after_night)),
        _diff(a.injury_count, h.injury_count),
        _diff(h.lineup_ops_deviation, a.lineup_ops_deviation),
        context.park_factor,
        context.temp_c,
        context.wind_kmh,
        context.humidity_pct,
        float(bool(context.is_rain)),
        float(bool(context.is_night)),
        context.market_implied_home_prob,
    ]
    assert len(vector) == len(FEATURE_NAMES), (
        f"build_feature_vector returned {len(vector)} values but FEATURE_NAMES has "
        f"{len(FEATURE_NAMES)} entries -- these two must always match 1:1; this guard "
        f"exists specifically so the two lists can never silently drift out of sync."
    )
    return vector
 
 
def missing_feature_count(context: GameContext) -> int:
    """
    How many of this game's features came back None (and were therefore
    mean-imputed rather than reflecting real data). Not fed into the model
    itself -- a diagnostic for whoever assembles GameContext rows (backtest.py,
    not built yet) to flag or downweight rows built from unusually sparse
    data, rather than trusting a heavily-imputed row exactly as much as a
    fully-populated one.
    """
    return sum(1 for v in build_feature_vector(context) if v is None)
 
 
def _rows_to_arrays(rows: List[TrainingRow]):
    X = np.array([build_feature_vector(r.context) for r in rows], dtype=float)
    y_win = np.array([r.home_win for r in rows], dtype=int)
    y_diff = np.array([r.run_diff for r in rows], dtype=float)
    return X, y_win, y_diff
 
 
# ---------------------------------------------------------------------------
# Model definitions / training
# ---------------------------------------------------------------------------
 
def _build_pipeline(estimator):
    """
    Every model gets the same preprocessing: mean-impute missing values
    (learned from whatever training set is passed in, not a hardcoded
    guess), then standardize (features here are on very different scales --
    ERA ~2-6, runs/game ~2-9, rest days ~0-5, temp_c ~-10-40 -- so an
    unscaled regularized linear model would penalize large-scale features
    unevenly).
    """
    return Pipeline([
        # keep_empty_features=True is load-bearing, not a style preference: without it,
        # SimpleImputer silently DROPS any column that's entirely missing in the training
        # set (confirmed via a real test run -- it emits an easy-to-miss UserWarning and
        # shrinks the output). That shifts every downstream column index, which would
        # silently misattribute feature_importances' coefficients to the wrong feature
        # names whenever any column happens to be fully missing in a given training run --
        # not a crash, a wrong number attributed to the wrong name. With this flag, an
        # all-missing column is instead filled with 0 and keeps its position, so
        # FEATURE_NAMES stays aligned with the model's coefficients no matter what the
        # training set's missingness pattern looks like.
        ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", estimator),
    ])
 
 
@dataclass
class TrainedModel:
    win_pipeline: object
    diff_pipeline: object
    feature_names: List[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    n_train_rows: int = 0
 
 
@dataclass
class EvaluationResult:
    n_test: int
    accuracy: float
    log_loss: float
    brier_score: float
    roc_auc: Optional[float]
    mae_run_diff: float
    rmse_run_diff: float
    run_line_cover_rate: float
    model_agreement_rate: float   # how often the regressor's sign matches the classifier's pick
    predictions: List[dict]        # per-test-game detail, for further analysis by a report layer
 
 
def train_models(rows: List[TrainingRow], test_size: float = 0.2, random_state: Optional[int] = None,
                  logreg_c: float = 1.0, ridge_alpha: float = 1.0):
    """
    Fits both models on a random train/test split (test_size fraction held
    out, shuffled; random_state=None means genuinely random each call --
    pass an int for a reproducible split). Stratifies the split on the
    win/loss label so an unlucky shuffle can't leave the test set with a
    wildly skewed home-win rate.
 
    Returns (TrainedModel, EvaluationResult) -- the trained pipelines plus
    honest, held-out-only performance numbers.
    """
    MIN_ROWS = 30
    if len(rows) < MIN_ROWS:
        raise ValueError(
            f"Only {len(rows)} training rows -- need at least {MIN_ROWS} (and realistically many more) "
            f"before a train/test split means anything with {len(FEATURE_NAMES)} features. Widen the "
            f"season/team range passed to backtest.py."
        )
 
    X, y_win, y_diff = _rows_to_arrays(rows)
 
    (X_train, X_test, ywin_train, ywin_test, ydiff_train, ydiff_test) = train_test_split(
        X, y_win, y_diff, test_size=test_size, shuffle=True, random_state=random_state, stratify=y_win,
    )
 
    win_pipeline = _build_pipeline(LogisticRegression(C=logreg_c, max_iter=1000))
    win_pipeline.fit(X_train, ywin_train)
 
    diff_pipeline = _build_pipeline(Ridge(alpha=ridge_alpha))
    diff_pipeline.fit(X_train, ydiff_train)
 
    trained = TrainedModel(win_pipeline=win_pipeline, diff_pipeline=diff_pipeline, n_train_rows=len(X_train))
    result = evaluate(win_pipeline, diff_pipeline, X_test, ywin_test, ydiff_test)
    return trained, result
 
 
def evaluate(win_pipeline, diff_pipeline, X_test, ywin_test, ydiff_test) -> EvaluationResult:
    win_proba = win_pipeline.predict_proba(X_test)[:, 1]
    win_pred = (win_proba >= 0.5).astype(int)
    diff_pred = diff_pipeline.predict(X_test)
 
    n = len(X_test)
    accuracy = accuracy_score(ywin_test, win_pred)
    ll = log_loss(ywin_test, win_proba, labels=[0, 1])
    brier = brier_score_loss(ywin_test, win_proba)
    try:
        auc = roc_auc_score(ywin_test, win_proba)
    except ValueError:
        auc = None  # only one class present in a small/unlucky test split
 
    mae = mean_absolute_error(ydiff_test, diff_pred)
    rmse = mean_squared_error(ydiff_test, diff_pred) ** 0.5
 
    # Run-line cover rate: whichever side the REGRESSION favors (sign of
    # predicted margin) is treated as "the -1.5 favorite" for evaluation
    # purposes (no real odds data exists to know who Vegas would favor --
    # see module docstring). Checks how often that side actually won by
    # more than the standard MLB run line.
    covers = []
    agreements = []
    predictions = []
    for i in range(n):
        pred_margin = diff_pred[i]
        actual_margin = ydiff_test[i]
        favorite_is_home = pred_margin > 0
        actual_margin_for_favorite = actual_margin if favorite_is_home else -actual_margin
        covers.append(actual_margin_for_favorite > STANDARD_RUN_LINE)
 
        classifier_favors_home = win_proba[i] >= 0.5
        agreements.append(classifier_favors_home == favorite_is_home)
 
        predictions.append({
            "predicted_home_win_prob": round(float(win_proba[i]), 3),
            "actual_home_win": int(ywin_test[i]),
            "predicted_run_diff": round(float(pred_margin), 2),
            "actual_run_diff": float(actual_margin),
        })
 
    return EvaluationResult(
        n_test=n,
        accuracy=round(float(accuracy), 3),
        log_loss=round(float(ll), 3),
        brier_score=round(float(brier), 3),
        roc_auc=round(float(auc), 3) if auc is not None else None,
        mae_run_diff=round(float(mae), 2),
        rmse_run_diff=round(float(rmse), 2),
        run_line_cover_rate=round(float(np.mean(covers)), 3) if covers else 0.0,
        model_agreement_rate=round(float(np.mean(agreements)), 3) if agreements else 0.0,
        predictions=predictions,
    )
 
 
# ---------------------------------------------------------------------------
# Prediction on a single new game
# ---------------------------------------------------------------------------
 
@dataclass
class PredictionResult:
    home_win_prob: float
    away_win_prob: float
    predicted_run_diff: float   # positive favors home
    predicted_winner: str        # "home" or "away", from the classifier
    models_agree: bool           # does the regression's sign match the classifier's pick
 
 
def predict_game(trained_model: TrainedModel, context: GameContext) -> PredictionResult:
    x = np.array([build_feature_vector(context)], dtype=float)
    home_win_prob = float(trained_model.win_pipeline.predict_proba(x)[0, 1])
    predicted_run_diff = float(trained_model.diff_pipeline.predict(x)[0])
 
    predicted_winner = "home" if home_win_prob >= 0.5 else "away"
    regression_pick = "home" if predicted_run_diff > 0 else "away"
 
    return PredictionResult(
        home_win_prob=round(home_win_prob, 3),
        away_win_prob=round(1 - home_win_prob, 3),
        predicted_run_diff=round(predicted_run_diff, 2),
        predicted_winner=predicted_winner,
        models_agree=(predicted_winner == regression_pick),
    )
 
 
# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------
 
def feature_importances(trained_model: TrainedModel) -> dict:
    """
    Pairs each model's learned coefficients with FEATURE_NAMES -- lets a
    caller (or a human reviewing this) sanity-check that the model is
    weighting things the way domain knowledge would suggest (e.g. starter
    quality and recent form should carry real weight; a sign that's
    backwards from expectation is worth investigating before trusting
    predictions). Coefficients are in STANDARDIZED units (post-StandardScaler),
    so magnitudes are comparable across features despite very different
    raw scales.
    """
    win_coefs = trained_model.win_pipeline.named_steps["model"].coef_[0]
    diff_coefs = trained_model.diff_pipeline.named_steps["model"].coef_
    return {
        name: {"win_model_coef": round(float(w), 3), "run_diff_model_coef": round(float(d), 3)}
        for name, w, d in zip(trained_model.feature_names, win_coefs, diff_coefs)
    }
 
 
# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
 
def save_model(trained_model: TrainedModel, path: Optional[str] = None):
    path = path or DEFAULT_MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(trained_model, path)
    return path
 
 
def load_model(path: Optional[str] = None) -> TrainedModel:
    """
    Loads a previously-trained model bundle, and validates that its
    feature_names match the CURRENT FEATURE_NAMES exactly (same names,
    same order) before returning it.
 
    Why this check exists: this project's feature list has changed
    several times as features got added (market odds, lineup deviation,
    more to come). A model trained before one of those additions is
    PERMANENTLY incompatible with the current code -- no fix on the
    loading side can repair it, only retraining can. Without this check,
    using a stale saved model fails deep inside sklearn ("X has 28
    features, but SimpleImputer is expecting 27") with no indication of
    WHY or what to do about it. Worse: if a feature were ever removed and
    a different one added such that the COUNT happened to still match,
    there'd be no error at all -- just silently wrong predictions from
    misaligned columns. This check catches both cases immediately, before
    any network fetching happens upstream in predict_slate(), not just
    at the moment predict_game() is finally called.
    """
    path = path or DEFAULT_MODEL_PATH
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
            f"This saved model ({path}) was trained with {len(trained_model.feature_names)} "
            f"features; the current code expects {len(FEATURE_NAMES)}. {'; '.join(detail_parts)}. "
            f"The project's feature set has changed since this model was trained -- retrain "
            f"(Train/Backtest tab, or backtest.run_backtest(...)) before predicting again."
        )
 
    return trained_model
 