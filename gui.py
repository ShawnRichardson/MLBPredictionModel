"""
gui.py
------
The desktop app -- primary entry point for this project (`python gui.py`).
Five tabs: "Today's Slate" (load a trained model, predict today's games),
"Player Props" (main.py's per-player matchup-edge finder, browsable
instead of a console dump), "NRFI" (nrfi.py's no-run-first-inning
predictor -- combines its own train + predict controls in one tab, since
it's a lighter, single-purpose addition rather than a whole sub-app),
"Train / Backtest" (build the moneyline model's historical corpus, train,
report accuracy), and "Top Bets" (parlay.py's cross-bet-type combiner --
checkboxes choose which of moneyline/NRFI/player-prop legs to draw from,
a slider sets a minimum-odds floor, and the tab returns a browsable table
of every qualifying leg plus one recommended parlay). See parlay.py's own
module docstring for the caveat this tab surfaces prominently in its own
summary panel: only moneyline legs (and only when live odds are
available) carry a real market price -- NRFI and player-prop "odds" here
are model-implied or, for props, a frankly-labeled heuristic estimate,
never a real sportsbook line.

Framework: CustomTkinter, chosen over pywebview back when this was
discussed -- pure `pip install customtkinter`, no embedded browser engine
to manage per-OS (pywebview needs system WebView2 on Windows or
GTK+WebKit on Linux, which isn't just a pip install). CustomTkinter itself
still depends on Tkinter, which ships with the standard Windows/Mac
installers but occasionally needs a separate system package on Linux
(`sudo apt install python3-tk`) -- see the README note on this.

ARCHITECTURE NOTE ON WHAT'S TESTED AND WHAT ISN'T: every other file in
this project has been verified against synthetic fixtures standing in for
real API responses. That approach mostly doesn't work here, since it
needs a Tkinter window to render -- most of this file was written and is
still maintained in an environment with no display (Tkinter itself isn't
even installed there to import). So this file is deliberately split into
two kinds of code:
  - Pure functions (confidence_label, format_slate_row, format_detail_text,
    format_backtest_summary, seasons_from_lookback,
    format_hitter_prop_row, format_pitcher_prop_row, format_prop_detail_text,
    format_leg_row, format_parlay_summary_text, format_leg_detail_text)
    that take plain data in and return plain strings/tuples out -- NO
    tkinter/customtkinter references anywhere in them. These ARE tested,
    the same way everything else in this project has been -- including the
    three Player Props formatters, against a real (mocked-network)
    main.analyze_today() run, not just hand-built fixtures. The three Top
    Bets formatters take parlay.BetLeg objects; parlay.py's own
    combination/ranking/filtering math (which BUILDS those BetLeg objects)
    is tested independently and thoroughly in test_parlay.py, so gui.py's
    formatters only need to prove they render a BetLeg correctly, not
    re-derive parlay.py's own odds/probability math.
  - The App class, which is the thinnest possible layer of actual widget
    code wired to those tested functions and to predict.py/backtest.py/
    main.py/parlay.py. This part is NOT interactively tested (no
    click-through of the running app) -- but unlike the rest of this
    file's early history, the Player Props, NRFI, and Top Bets tabs were
    each smoke-tested at least once, in an environment that happened to
    have Tkinter + a virtual display available: the app was instantiated
    for real, its widgets built without error, and (for these three
    tabs specifically) real data was pushed through the actual
    populate/selection code paths -- see test_gui_smoke.py. That's a
    meaningfully weaker bar than clicking through it by hand, so treat
    your own first real run as the actual validation, same as before.

THREADING: every button click spawns a background thread that does the
slow work (network calls via predict.py/backtest.py/main.py) and reports
back through a queue.Queue -- Tkinter widgets are not thread-safe to touch
from anything but the main thread, so the worker thread NEVER touches a
widget directly, only ever queue.put()s a message. A recurring
self.after(100, ...) poll on the main thread is the only thing that ever
updates a widget.
"""

import threading
import queue
import traceback
from datetime import datetime

import customtkinter as ctk
from tkinter import ttk

import backtest
import predict
import model
import main
import nrfi
import parlay

CONFIDENCE_THRESHOLDS = (2, 6)  # <=2 imputed features = High, <=6 = Medium, else Low
BET_TYPE_LABELS = {
    "moneyline": "Moneyline",
    "nrfi": "NRFI",
    "player_prop_hitter": "Player Prop (Hitter)",
    "player_prop_pitcher": "Player Prop (Pitcher)",
}




# ===========================================================================
# Pure formatting/logic functions -- no tkinter/customtkinter imports above
# this line are used by any of these. Fully unit-testable on their own.
# ===========================================================================

def confidence_label(n_imputed):
    """How much of a prediction's feature set had to be imputed (missing
    data filled with a neutral/mean value) rather than reflecting real
    numbers. Not a statement about the MODEL's confidence in its
    probability -- see model.py's calibration metrics (Brier score/AUC)
    for that. This is purely a data-completeness signal."""
    low, high = CONFIDENCE_THRESHOLDS
    if n_imputed <= low:
        return "High"
    if n_imputed <= high:
        return "Medium"
    return "Low"


def format_slate_row(pred):
    """One prediction dict (from predict.predict_slate) -> a tuple of
    display strings for one Treeview row."""
    r = pred["prediction"]
    pitchers = f"{pred['away_pitcher']} vs {pred['home_pitcher']}"
    pick = "HOME" if r.predicted_winner == "home" else "AWAY"
    return (
        pred["matchup"],
        pred["venue"] or "--",
        pitchers,
        f"{r.home_win_prob:.1%}",
        f"{r.away_win_prob:.1%}",
        f"{r.predicted_run_diff:+.1f}",
        pick,
        confidence_label(pred["n_imputed"]),
    )


def _fmt(value, suffix="", decimals=3):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}{suffix}"
    return str(value)


def format_detail_text(pred):
    """One prediction dict -> a readable multi-line string for the detail
    panel, showing the raw context a prediction was built from -- so the
    number on the row isn't just taken on faith."""
    ctx = pred["context"]
    h, a = ctx.home, ctx.away
    r = pred["prediction"]
    lines = [
        pred["matchup"],
        f"{pred['venue']}   |   {pred['away_pitcher']} vs {pred['home_pitcher']}",
        "",
        f"PREDICTION: home {r.home_win_prob:.1%} / away {r.away_win_prob:.1%}   "
        f"margin {r.predicted_run_diff:+.1f}   pick: {r.predicted_winner.upper()}"
        f"   (models agree: {_fmt(r.models_agree)})",
        f"Data quality: {pred['n_imputed']} feature(s) imputed ({confidence_label(pred['n_imputed'])} confidence)",
        "",
        f"{'':22s}{'HOME':>12s}{'AWAY':>12s}",
        f"{'Recent runs for/gm':22s}{_fmt(h.recent_runs_for, decimals=2):>12s}{_fmt(a.recent_runs_for, decimals=2):>12s}",
        f"{'Recent runs vs/gm':22s}{_fmt(h.recent_runs_against, decimals=2):>12s}{_fmt(a.recent_runs_against, decimals=2):>12s}",
        f"{'Season runs for/gm':22s}{_fmt(h.season_runs_for, decimals=2):>12s}{_fmt(a.season_runs_for, decimals=2):>12s}",
        f"{'Prior-season OPS':22s}{_fmt(h.prior_season_ops):>12s}{_fmt(a.prior_season_ops):>12s}",
        f"{'Prior fielding %':22s}{_fmt(h.prior_season_fielding_pct):>12s}{_fmt(a.prior_season_fielding_pct):>12s}",
        f"{'vs opposing hand OPS':22s}{_fmt(h.hand_split_ops):>12s}{_fmt(a.hand_split_ops):>12s}",
        f"{'Starter ERA':22s}{_fmt(h.starter_era, decimals=2):>12s}{_fmt(a.starter_era, decimals=2):>12s}",
        f"{'Starter WHIP':22s}{_fmt(h.starter_whip, decimals=2):>12s}{_fmt(a.starter_whip, decimals=2):>12s}",
        f"{'Starter K%':22s}{_fmt(h.starter_k_pct, decimals=3):>12s}{_fmt(a.starter_k_pct, decimals=3):>12s}",
        f"{'Starter BB%':22s}{_fmt(h.starter_bb_pct, decimals=3):>12s}{_fmt(a.starter_bb_pct, decimals=3):>12s}",
        f"{'IP/start':22s}{_fmt(h.starter_ip_per_start, decimals=1):>12s}{_fmt(a.starter_ip_per_start, decimals=1):>12s}",
        f"{'Bullpen ERA proxy':22s}{_fmt(h.bullpen_era_proxy, decimals=2):>12s}{_fmt(a.bullpen_era_proxy, decimals=2):>12s}",
        f"{'Rest days':22s}{_fmt(h.rest_days, decimals=0):>12s}{_fmt(a.rest_days, decimals=0):>12s}",
        f"{'Injuries on IL':22s}{_fmt(h.injury_count, decimals=0):>12s}{_fmt(a.injury_count, decimals=0):>12s}",
        f"{'Lineup OPS deviation':22s}{_fmt(h.lineup_ops_deviation):>12s}{_fmt(a.lineup_ops_deviation):>12s}",
        "",
        f"Park factor: {_fmt(ctx.park_factor)}   Temp: {_fmt(ctx.temp_c, ' C', 1)}   "
        f"Wind: {_fmt(ctx.wind_kmh, ' km/h', 1)}   Humidity: {_fmt(ctx.humidity_pct, '%', 0)}   "
        f"Rain: {_fmt(ctx.is_rain)}   Night game: {_fmt(ctx.is_night)}",
        f"Market implied home win%: {f'{ctx.market_implied_home_prob:.1%}' if ctx.market_implied_home_prob is not None else 'n/a'}",
    ]
    return "\n".join(lines)


def seasons_from_lookback(n_seasons, current_year=None):
    """'3 seasons back' -> [2024, 2025, 2026] when current_year=2026 --
    inclusive of the current (in-progress) season."""
    current_year = current_year or datetime.now().year
    return list(range(current_year - n_seasons + 1, current_year + 1))


def parse_team_filter(text):
    """'Yankees, Dodgers' -> ['Yankees', 'Dodgers']; blank/whitespace -> None
    (meaning: whole league). Resolving names to IDs is the caller's job
    (needs mlb_api, which this function deliberately doesn't import, to
    stay tkinter-and-network-free and directly testable)."""
    text = (text or "").strip()
    if not text:
        return None
    return [t.strip() for t in text.split(",") if t.strip()]


def format_backtest_summary(result, n_rows):
    """EvaluationResult -> an ordered list of (label, value_str) pairs for
    the stat-card grid."""
    return [
        ("Training games", str(n_rows)),
        ("Held-out test games", str(result.n_test)),
        ("Moneyline accuracy", f"{result.accuracy:.1%}"),
        ("Brier score", f"{result.brier_score:.4f}"),
        ("Log loss", f"{result.log_loss:.4f}" if result.log_loss is not None else "n/a"),
        ("AUC", f"{result.roc_auc:.3f}"),
        ("Run-diff MAE", f"{result.mae_run_diff:.2f} runs"),
        ("Run-diff RMSE", f"{result.rmse_run_diff:.2f} runs"),
        ("Run-line cover rate", f"{result.run_line_cover_rate:.1%}"),
        ("Classifier/regressor agree", f"{result.model_agreement_rate:.1%}"),
    ]


def format_test_game_rows(result):
    """
    EvaluationResult.predictions -> Treeview row tuples for the held-out
    test games. No team names are available here -- model.py's evaluate()
    works on plain numpy arrays after they've been stripped of row
    identity, so this is necessarily anonymous (Test Game #7, not
    "Yankees @ Red Sox"). Still genuinely useful: lets you see AT A GLANCE
    whether the model's misses tend to be near-toss-ups it was
    appropriately unsure about, or confident calls that were simply wrong
    -- a distinction the aggregate accuracy number alone can't show.
    """
    rows = []
    for i, p in enumerate(result.predictions):
        actual_win = "HOME" if p["actual_home_win"] == 1 else "AWAY"
        predicted_win = "HOME" if p["predicted_home_win_prob"] >= 0.5 else "AWAY"
        correct = "yes" if actual_win == predicted_win else "no"
        rows.append((
            f"#{i + 1}",
            f"{p['predicted_home_win_prob']:.1%}",
            actual_win,
            f"{p['predicted_run_diff']:+.1f}",
            f"{p['actual_run_diff']:+.1f}",
            correct,
        ))
    return rows


def format_hitter_prop_row(result):
    """One hitter result dict (from main.analyze_today's hitter_results) ->
    a Treeview row tuple. See format_pitcher_prop_row for the pitcher
    counterpart -- kept separate rather than one shared function because
    the two carry different opponent-context keys (opposing_pitcher vs.
    opponent) and different baseline metrics (OPS vs. ERA), same reason
    main.py's own print_report formats them in two separate loops."""
    base = result["profile"]["career_baseline"]
    return (
        result["player"],
        result["game"],
        result["opposing_pitcher"],
        f"{result['score']:+.3f}",
        f"{base['OPS']:.3f}",
        str(base["games"]),
    )


def format_pitcher_prop_row(result):
    """One pitcher result dict (from main.analyze_today's pitcher_results)
    -> a Treeview row tuple."""
    base = result["profile"]["career_baseline"]
    return (
        result["player"],
        result["game"],
        result["opponent"],
        f"{result['score']:+.3f}",
        f"{base['ERA']:.2f}",
        str(base["games"]),
    )


def format_prop_detail_text(result):
    """
    One player-prop result dict (hitter OR pitcher, from
    main.analyze_today) -> a readable multi-line string for the shared
    detail panel below both Treeviews. Mirrors main.py's print_report
    per-player breakdown -- same dimensions, same [low sample] tagging,
    same "no prior history" handling -- just returned as a string instead
    of printed, so both formatters can share one panel regardless of
    which table the selection came from.

    is_hitting is inferred from which key is present (mirrors
    main.py's own _evaluate_player, which sets opposing_pitcher for
    hitters and opponent for pitchers, never both) rather than being
    passed in separately, so callers can't accidentally mismatch a
    hitter result against the pitcher formatting path or vice versa.
    """
    base = result["profile"]["career_baseline"]
    is_hitting = "opposing_pitcher" in result
    metric = "OPS" if is_hitting else "ERA"
    games_label = "career games" if is_hitting else "career starts"

    lines = [
        result["player"],
        f"{result['game']}   |   @ {result['venue']}   |   weather={result['weather']}",
        "",
        f"EDGE SCORE: {result['score']:+.3f}   career {metric}={base[metric]}   "
        f"({base['games']} {games_label})",
        f"vs {result['opposing_pitcher']}" if is_hitting else f"vs {result['opponent']}",
        "",
    ]

    dims = ("opposing_pitcher", "opponent_team", "venue", "weather", "day_night") if is_hitting \
        else ("opponent_team", "venue", "weather", "day_night")
    for dim in dims:
        if dim not in result["profile"]:
            continue
        s = result["profile"][dim]
        label = dim.replace("_", " ")
        if s["games"] == 0:
            lines.append(f"  {label:<18} no prior history in this player's career")
            continue
        tag = "" if s["confidence"] == "normal" else "  [low sample]"
        lines.append(f"  {label:<18} n={s['games']:<3} {metric}={s[metric]}{tag}")

    lines += [
        "",
        "Edge score = weighted deviation from career baseline across matched dimensions,",
        "confidence-scaled by sample size. Not a prediction -- weigh alongside odds,",
        "injuries, bullpen usage, and lineup news before betting.",
    ]
    return "\n".join(lines)


def format_nrfi_row(pred):
    """One NRFI prediction dict (from nrfi.predict_todays_nrfi) -> a tuple
    of display strings for one Treeview row."""
    pitchers = f"{pred['away_pitcher']} vs {pred['home_pitcher']}"
    return (
        pred["matchup"],
        pred["venue"] or "--",
        pitchers,
        f"{pred['nrfi_probability']:.1%}",
        confidence_label(pred["n_imputed"]),
    )


def format_nrfi_detail_text(pred):
    """
    One NRFI prediction dict -> a readable multi-line string for the
    detail panel, showing the per-side features the probability was
    built from. Same _fmt/table-row style as format_detail_text above,
    for visual consistency across tabs.

    Column headers read "AWAY STARTER"/"HOME STARTER" (not "HOME"/"AWAY")
    for the pitcher-suppression rows specifically, because the home
    side's features are about the pitcher the home team FACES (the away
    starter), not the home team's own starter -- see nrfi.py's module
    docstring ("ARCHITECTURE CHOICE") for why that cross-wiring is
    correct, not a bug.
    """
    ctx = pred["context"]
    h, a = ctx.home, ctx.away
    lines = [
        pred["matchup"],
        f"{pred['venue']}   |   {pred['away_pitcher']} vs {pred['home_pitcher']}",
        "",
        f"NRFI PROBABILITY: {pred['nrfi_probability']:.1%}   "
        f"Data quality: {pred['n_imputed']} feature(s) imputed ({confidence_label(pred['n_imputed'])} confidence)",
        "",
        f"{'':28s}{'HOME (bats bot 1st)':>20s}{'AWAY (bats top 1st)':>20s}",
        f"{'Team 1st-inning scoring':28s}{_fmt(h.team_1st_inning_scoring_rate):>20s}{_fmt(a.team_1st_inning_scoring_rate):>20s}",
        f"{'Top-3 order OBP':28s}{_fmt(h.top3_obp):>20s}{_fmt(a.top3_obp):>20s}",
        f"{'Top-3 order OPS':28s}{_fmt(h.top3_ops):>20s}{_fmt(a.top3_ops):>20s}",
        f"{'OPS vs opposing hand':28s}{_fmt(h.team_ops_vs_opposing_hand):>20s}{_fmt(a.team_ops_vs_opposing_hand):>20s}",
        "",
        f"{'':28s}{'AWAY STARTER':>20s}{'HOME STARTER':>20s}",
        f"{'Opposing starter ERA':28s}{_fmt(h.opposing_starter_era, decimals=2):>20s}{_fmt(a.opposing_starter_era, decimals=2):>20s}",
        f"{'Opposing starter WHIP':28s}{_fmt(h.opposing_starter_whip, decimals=2):>20s}{_fmt(a.opposing_starter_whip, decimals=2):>20s}",
        f"{'Opposing starter K-BB%':28s}{_fmt(h.opposing_starter_k_minus_bb_pct):>20s}{_fmt(a.opposing_starter_k_minus_bb_pct):>20s}",
        f"{'Opposing starter FIP':28s}{_fmt(h.opposing_starter_fip, decimals=2):>20s}{_fmt(a.opposing_starter_fip, decimals=2):>20s}",
        f"{'Opposing starter GO/AO':28s}{_fmt(h.opposing_starter_go_ao, decimals=2):>20s}{_fmt(a.opposing_starter_go_ao, decimals=2):>20s}",
        f"{'Opposing starter recent ERA':28s}{_fmt(h.opposing_starter_recent_era, decimals=2):>20s}{_fmt(a.opposing_starter_recent_era, decimals=2):>20s}",
        f"{'Opp. team 1st-inning allowed':28s}{_fmt(h.opposing_team_1st_inning_allowed_rate):>20s}{_fmt(a.opposing_team_1st_inning_allowed_rate):>20s}",
        "",
        f"Park factor: {_fmt(ctx.park_factor)}   Temp: {_fmt(ctx.temp_c, ' C', 1)}   "
        f"Wind: {_fmt(ctx.wind_kmh, ' km/h', 1)} @ {_fmt(ctx.wind_direction_deg, ' deg', 0)}   "
        f"Humidity: {_fmt(ctx.humidity_pct, '%', 0)}   Night game: {_fmt(ctx.is_night)}",
        f"Implied total runs (market): {_fmt(ctx.implied_total_runs, decimals=1)}",
        "",
        "NRFI = No Run in the First Inning. Several requested features (xFIP, SIERA, hard-hit%/",
        "barrel%, umpire zone tendency, true NRFI market odds) aren't included -- see nrfi.py's",
        "module docstring for exactly why and what's used instead. Not a prediction to bet",
        "blindly on -- weigh alongside your own read of lineups, bullpen, and matchup history.",
    ]
    return "\n".join(lines)


def format_leg_row(leg):
    """One parlay.BetLeg -> a Treeview row tuple for the Top Bets tab's
    'All Qualifying Legs' table."""
    sign = "+" if leg.american_odds > 0 else ""
    return (
        BET_TYPE_LABELS.get(leg.bet_type, leg.bet_type),
        leg.label,
        leg.game,
        f"{leg.probability:.1%}",
        f"{sign}{leg.american_odds}",
        "Estimated" if leg.is_estimated_confidence else "Model",
    )


def format_leg_detail_text(leg):
    """One parlay.BetLeg -> a readable multi-line string for the shared
    detail panel, mirroring format_prop_detail_text/format_nrfi_detail_text's
    "show your work" style -- the leg's own bet-type-specific detail dict
    (venue, pitchers, edge score, etc.) is printed below the headline
    probability/odds line so a number on the row isn't just taken on faith."""
    sign = "+" if leg.american_odds > 0 else ""
    lines = [
        f"[{BET_TYPE_LABELS.get(leg.bet_type, leg.bet_type)}] {leg.label}",
        leg.game,
        "",
        f"Probability: {leg.probability:.1%}   Model-implied odds: {sign}{leg.american_odds}",
    ]
    if leg.is_estimated_confidence:
        lines.append("(Estimated confidence derived from the matchup edge score -- NOT a calibrated")
        lines.append(" model probability the way moneyline/NRFI legs use. See parlay.py's module")
        lines.append(" docstring for exactly what this is and isn't.)")
    lines.append("")
    for key, value in leg.detail.items():
        if value is None:
            continue
        label = key.replace("_", " ")
        lines.append(f"  {label:<20} {_fmt(value)}")
    return "\n".join(lines)


def format_parlay_summary_text(result, stake=None):
    """
    parlay.build_recommended_parlay()'s return dict -> a readable
    multi-line summary of the recommended combination, for the Top Bets
    tab's headline summary panel. stake, if given, adds a payout line via
    parlay.parlay_payout -- omitted (not zero) when no stake was entered,
    same "missing input -> omitted, not a misleading number" convention
    the rest of this project uses throughout.
    """
    selected = result["selected_legs"]
    parlay_info = result["parlay"]
    if not selected or parlay_info is None:
        return ("No legs qualified for the selected bet types and odds floor -- lower the odds "
                "floor, check more bet types, or try again closer to first pitch once more "
                "starters/lineups are confirmed.")

    lines = [f"RECOMMENDED PARLAY -- {len(selected)} leg(s)", ""]
    for i, leg in enumerate(selected, 1):
        sign = "+" if leg.american_odds > 0 else ""
        tag = "  [estimated confidence]" if leg.is_estimated_confidence else ""
        lines.append(f"  {i}. [{BET_TYPE_LABELS.get(leg.bet_type, leg.bet_type)}] {leg.label}"
                      f"  ({sign}{leg.american_odds}, {leg.probability:.1%}){tag}")
        lines.append(f"       {leg.game}")

    combined_odds = parlay_info["combined_american_odds"]
    sign = "+" if combined_odds is not None and combined_odds > 0 else ""
    lines += [
        "",
        f"Combined odds: {sign}{combined_odds}   (decimal {parlay_info['combined_decimal_odds']})",
        f"Estimated hit probability: {parlay_info['combined_probability']:.1%}",
    ]
    if stake:
        payout = parlay.parlay_payout(stake, parlay_info["combined_decimal_odds"])
        lines.append(f"${stake:.2f} stake -> ${payout:.2f} total return "
                      f"(${payout - stake:.2f} profit) if every leg hits")

    lines += [
        "",
        "Assumes every leg is independent -- legs are spread across different games where possible,",
        "but a real correlation (e.g. a team's moneyline pick and a same-game NRFI pick) isn't",
        "modeled. Player-prop legs use an ESTIMATED confidence derived from the matchup edge score,",
        "not a real trained-model probability the way moneyline/NRFI legs use -- treat those as a",
        "rougher signal. Not a prediction to bet blindly on -- weigh alongside real sportsbook",
        "lines, injuries, and lineup news.",
    ]
    return "\n".join(lines)


# ===========================================================================
# The actual app. Widget-construction smoke-tested once (see module
# docstring); no interactive click-through testing.
# ===========================================================================

SLATE_COLUMNS = ("matchup", "venue", "pitchers", "home_win", "away_win", "margin", "pick", "confidence")
SLATE_HEADINGS = ("Matchup", "Venue", "Pitchers", "Home Win%", "Away Win%", "Margin", "Pick", "Data Quality")

HITTER_PROP_COLUMNS = ("player", "matchup", "opposing_pitcher", "edge", "career_ops", "career_games")
HITTER_PROP_HEADINGS = ("Player", "Matchup", "Opposing Pitcher", "Edge", "Career OPS", "Career G")

PITCHER_PROP_COLUMNS = ("player", "matchup", "opponent", "edge", "career_era", "career_starts")
PITCHER_PROP_HEADINGS = ("Player", "Matchup", "Opponent", "Edge", "Career ERA", "Career GS")

NRFI_COLUMNS = ("matchup", "venue", "pitchers", "nrfi_prob", "confidence")
NRFI_HEADINGS = ("Matchup", "Venue", "Pitchers", "NRFI Probability", "Data Quality")

TOPBETS_COLUMNS = ("bet_type", "pick", "game", "probability", "odds", "source")
TOPBETS_HEADINGS = ("Type", "Pick", "Game", "Probability", "Odds", "Source")



class MLBPredictorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("MLB Moneyline & Spread Predictor")
        self.geometry("1150x780")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self._queue = queue.Queue()
        self._current_predictions = []
        self._current_hitter_props = []
        self._current_pitcher_props = []
        self._current_nrfi_predictions = []
        self._current_legs = []
        self._current_stake = None

        self._style_treeview()
        self._build_layout()
        self.after(100, self._poll_queue)

    # --- layout -------------------------------------------------------

    def _style_treeview(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#2b2b2b", fieldbackground="#2b2b2b",
                         foreground="#dce4ee", rowheight=26, borderwidth=0)
        style.configure("Treeview.Heading", background="#1f6aa5", foreground="white", borderwidth=0)
        style.map("Treeview", background=[("selected", "#1f6aa5")])

    def _build_layout(self):
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=16, pady=16)
        self.tabview.add("Today's Slate")
        self.tabview.add("Player Props")
        self.tabview.add("NRFI")
        self.tabview.add("Train / Backtest")
        self.tabview.add("Top Bets")
        self._build_slate_tab(self.tabview.tab("Today's Slate"))
        self._build_props_tab(self.tabview.tab("Player Props"))
        self._build_nrfi_tab(self.tabview.tab("NRFI"))
        self._build_train_tab(self.tabview.tab("Train / Backtest"))
        self._build_topbets_tab(self.tabview.tab("Top Bets"))

    def _build_slate_tab(self, parent):
        controls = ctk.CTkFrame(parent, fg_color="transparent")
        controls.pack(fill="x", padx=8, pady=(8, 4))

        ctk.CTkLabel(controls, text="Date (YYYY-MM-DD, blank = today):").pack(side="left", padx=(0, 8))
        self.slate_date_entry = ctk.CTkEntry(controls, width=140, placeholder_text="today")
        self.slate_date_entry.pack(side="left", padx=(0, 12))

        self.slate_run_btn = ctk.CTkButton(controls, text="Run Predictions", command=self._on_run_predictions)
        self.slate_run_btn.pack(side="left")

        self.slate_progress = ctk.CTkProgressBar(controls, mode="indeterminate", width=160)

        self.slate_log = ctk.CTkTextbox(parent, height=90)
        self.slate_log.pack(fill="x", padx=8, pady=4)
        self.slate_log.configure(state="disabled")

        body = ctk.CTkFrame(parent, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=8, pady=(4, 8))

        table_frame = ctk.CTkFrame(body)
        table_frame.pack(fill="both", expand=True, side="top")
        self.slate_tree = ttk.Treeview(table_frame, columns=SLATE_COLUMNS, show="headings", height=10)
        for col, heading in zip(SLATE_COLUMNS, SLATE_HEADINGS):
            self.slate_tree.heading(col, text=heading)
            self.slate_tree.column(col, width=120, anchor="center")
        self.slate_tree.column("matchup", width=200, anchor="w")
        self.slate_tree.column("pitchers", width=220, anchor="w")
        self.slate_tree.pack(fill="both", expand=True, side="left")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.slate_tree.yview)
        self.slate_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.slate_tree.bind("<<TreeviewSelect>>", self._on_slate_row_selected)

        self.slate_detail = ctk.CTkTextbox(body, height=220, font=("Courier", 12))
        self.slate_detail.pack(fill="x", side="bottom", pady=(8, 0))
        self.slate_detail.insert("1.0", "Select a row above to see what the prediction was built from.")
        self.slate_detail.configure(state="disabled")

    def _build_props_tab(self, parent):
        controls = ctk.CTkFrame(parent, fg_color="transparent")
        controls.pack(fill="x", padx=8, pady=(8, 4))

        ctk.CTkLabel(controls, text="Date:").pack(side="left", padx=(0, 6))
        self.props_date_entry = ctk.CTkEntry(controls, width=100, placeholder_text="today")
        self.props_date_entry.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Teams:").pack(side="left", padx=(0, 6))
        self.props_teams_entry = ctk.CTkEntry(controls, width=170, placeholder_text="blank = whole league")
        self.props_teams_entry.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Player:").pack(side="left", padx=(0, 6))
        self.props_player_entry = ctk.CTkEntry(controls, width=150, placeholder_text="blank = full slate")
        self.props_player_entry.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Top N:").pack(side="left", padx=(0, 6))
        self.props_top_n_menu = ctk.CTkOptionMenu(controls, values=["10", "15", "25", "40"], width=70)
        self.props_top_n_menu.set("15")
        self.props_top_n_menu.pack(side="left", padx=(0, 12))

        self.props_skip_weather_cb = ctk.CTkCheckBox(controls, text="Skip weather (faster)")
        self.props_skip_weather_cb.pack(side="left", padx=(0, 12))

        self.props_run_btn = ctk.CTkButton(controls, text="Find Edges", command=self._on_run_props)
        self.props_run_btn.pack(side="left")

        self.props_progress = ctk.CTkProgressBar(controls, mode="indeterminate", width=140)

        self.props_log = ctk.CTkTextbox(parent, height=80)
        self.props_log.pack(fill="x", padx=8, pady=4)
        self.props_log.configure(state="disabled")

        tables = ctk.CTkFrame(parent, fg_color="transparent")
        tables.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        ctk.CTkLabel(tables, text="Top Hitter Edges", font=("", 12), text_color="#9aa5b1").pack(
            anchor="w", padx=4)
        hitter_frame = ctk.CTkFrame(tables)
        hitter_frame.pack(fill="both", expand=True, pady=(2, 8))
        self.hitter_prop_tree = ttk.Treeview(hitter_frame, columns=HITTER_PROP_COLUMNS, show="headings", height=6)
        for col, heading in zip(HITTER_PROP_COLUMNS, HITTER_PROP_HEADINGS):
            self.hitter_prop_tree.heading(col, text=heading)
            self.hitter_prop_tree.column(col, width=100, anchor="center")
        self.hitter_prop_tree.column("player", width=170, anchor="w")
        self.hitter_prop_tree.column("matchup", width=190, anchor="w")
        self.hitter_prop_tree.column("opposing_pitcher", width=170, anchor="w")
        self.hitter_prop_tree.pack(fill="both", expand=True, side="left")
        h_scroll = ttk.Scrollbar(hitter_frame, orient="vertical", command=self.hitter_prop_tree.yview)
        self.hitter_prop_tree.configure(yscrollcommand=h_scroll.set)
        h_scroll.pack(side="right", fill="y")
        self.hitter_prop_tree.bind("<<TreeviewSelect>>", self._on_hitter_prop_selected)

        ctk.CTkLabel(tables, text="Top Pitcher Edges", font=("", 12), text_color="#9aa5b1").pack(
            anchor="w", padx=4)
        pitcher_frame = ctk.CTkFrame(tables)
        pitcher_frame.pack(fill="both", expand=True, pady=(2, 4))
        self.pitcher_prop_tree = ttk.Treeview(pitcher_frame, columns=PITCHER_PROP_COLUMNS, show="headings", height=6)
        for col, heading in zip(PITCHER_PROP_COLUMNS, PITCHER_PROP_HEADINGS):
            self.pitcher_prop_tree.heading(col, text=heading)
            self.pitcher_prop_tree.column(col, width=100, anchor="center")
        self.pitcher_prop_tree.column("player", width=170, anchor="w")
        self.pitcher_prop_tree.column("matchup", width=190, anchor="w")
        self.pitcher_prop_tree.column("opponent", width=170, anchor="w")
        self.pitcher_prop_tree.pack(fill="both", expand=True, side="left")
        p_scroll = ttk.Scrollbar(pitcher_frame, orient="vertical", command=self.pitcher_prop_tree.yview)
        self.pitcher_prop_tree.configure(yscrollcommand=p_scroll.set)
        p_scroll.pack(side="right", fill="y")
        self.pitcher_prop_tree.bind("<<TreeviewSelect>>", self._on_pitcher_prop_selected)

        self.props_detail = ctk.CTkTextbox(parent, height=190, font=("Courier", 12))
        self.props_detail.pack(fill="x", side="bottom", padx=8, pady=(0, 8))
        self.props_detail.insert("1.0", "Select a player above to see the full matchup breakdown.")
        self.props_detail.configure(state="disabled")

    def _build_nrfi_tab(self, parent):
        train_controls = ctk.CTkFrame(parent, fg_color="transparent")
        train_controls.pack(fill="x", padx=8, pady=(8, 2))

        ctk.CTkLabel(train_controls, text="Train:", font=("", 12, "bold")).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(train_controls, text="Seasons back:").pack(side="left", padx=(0, 6))
        self.nrfi_seasons_menu = ctk.CTkOptionMenu(train_controls, values=["1", "2", "3"], width=70)
        self.nrfi_seasons_menu.set("1")
        self.nrfi_seasons_menu.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(train_controls, text="Teams:").pack(side="left", padx=(0, 6))
        self.nrfi_train_teams_entry = ctk.CTkEntry(train_controls, width=160, placeholder_text="blank = whole league")
        self.nrfi_train_teams_entry.pack(side="left", padx=(0, 12))

        self.nrfi_fetch_lineups_cb = ctk.CTkCheckBox(train_controls, text="Real top-3-hitter data (slower)")
        self.nrfi_fetch_lineups_cb.pack(side="left", padx=(0, 12))

        self.nrfi_train_btn = ctk.CTkButton(train_controls, text="Train NRFI Model", command=self._on_run_nrfi_train)
        self.nrfi_train_btn.pack(side="left")

        self.nrfi_train_progress = ctk.CTkProgressBar(train_controls, mode="indeterminate", width=120)

        predict_controls = ctk.CTkFrame(parent, fg_color="transparent")
        predict_controls.pack(fill="x", padx=8, pady=(2, 4))

        ctk.CTkLabel(predict_controls, text="Predict:", font=("", 12, "bold")).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(predict_controls, text="Date:").pack(side="left", padx=(0, 6))
        self.nrfi_predict_date_entry = ctk.CTkEntry(predict_controls, width=100, placeholder_text="today")
        self.nrfi_predict_date_entry.pack(side="left", padx=(0, 12))

        self.nrfi_predict_btn = ctk.CTkButton(predict_controls, text="Find NRFI Edges",
                                               command=self._on_run_nrfi_predict)
        self.nrfi_predict_btn.pack(side="left")

        self.nrfi_predict_progress = ctk.CTkProgressBar(predict_controls, mode="indeterminate", width=120)

        ctk.CTkLabel(parent, text="Training builds a real (opt-in-cost) NRFI model from historical games; "
                                   "Predict uses whichever model was most recently trained or loaded.",
                     font=("", 11), text_color="#9aa5b1").pack(anchor="w", padx=8)

        self.nrfi_log = ctk.CTkTextbox(parent, height=90)
        self.nrfi_log.pack(fill="x", padx=8, pady=4)
        self.nrfi_log.configure(state="disabled")

        body = ctk.CTkFrame(parent, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=8, pady=(4, 8))

        table_frame = ctk.CTkFrame(body)
        table_frame.pack(fill="both", expand=True, side="top")
        self.nrfi_tree = ttk.Treeview(table_frame, columns=NRFI_COLUMNS, show="headings", height=10)
        for col, heading in zip(NRFI_COLUMNS, NRFI_HEADINGS):
            self.nrfi_tree.heading(col, text=heading)
            self.nrfi_tree.column(col, width=120, anchor="center")
        self.nrfi_tree.column("matchup", width=200, anchor="w")
        self.nrfi_tree.column("pitchers", width=220, anchor="w")
        self.nrfi_tree.pack(fill="both", expand=True, side="left")
        nrfi_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.nrfi_tree.yview)
        self.nrfi_tree.configure(yscrollcommand=nrfi_scroll.set)
        nrfi_scroll.pack(side="right", fill="y")
        self.nrfi_tree.bind("<<TreeviewSelect>>", self._on_nrfi_row_selected)

        self.nrfi_detail = ctk.CTkTextbox(body, height=260, font=("Courier", 12))
        self.nrfi_detail.pack(fill="x", side="bottom", pady=(8, 0))
        self.nrfi_detail.insert("1.0", "Select a row above to see what the NRFI probability was built from.")
        self.nrfi_detail.configure(state="disabled")

    def _build_train_tab(self, parent):
        controls = ctk.CTkFrame(parent, fg_color="transparent")
        controls.pack(fill="x", padx=8, pady=(8, 4))

        ctk.CTkLabel(controls, text="Seasons back:").pack(side="left", padx=(0, 8))
        self.train_seasons_menu = ctk.CTkOptionMenu(controls, values=["1", "2", "3", "5"])
        self.train_seasons_menu.set("3")
        self.train_seasons_menu.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Teams (comma-separated, blank = whole league):").pack(side="left", padx=(0, 8))
        self.train_teams_entry = ctk.CTkEntry(controls, width=240, placeholder_text="e.g. Yankees, Dodgers")
        self.train_teams_entry.pack(side="left", padx=(0, 12))

        self.train_run_btn = ctk.CTkButton(controls, text="Run Training", command=self._on_run_training)
        self.train_run_btn.pack(side="left")

        self.train_progress = ctk.CTkProgressBar(controls, mode="indeterminate", width=160)

        self.train_log = ctk.CTkTextbox(parent, height=280)
        self.train_log.pack(fill="both", expand=True, padx=8, pady=4)
        self.train_log.configure(state="disabled")

        self.train_stats_frame = ctk.CTkFrame(parent, fg_color="transparent")
        self.train_stats_frame.pack(fill="x", padx=8, pady=(4, 8))

        test_frame = ctk.CTkFrame(parent)
        test_frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        ctk.CTkLabel(test_frame, text="Held-out test games (never seen during training)",
                     font=("", 12), text_color="#9aa5b1").pack(anchor="w", padx=8, pady=(6, 0))
        columns = ("game", "pred_win", "actual", "pred_margin", "actual_margin", "correct")
        headings = ("Test Game", "Predicted Home Win%", "Actual Winner", "Pred. Margin", "Actual Margin", "Correct")
        self.test_games_tree = ttk.Treeview(test_frame, columns=columns, show="headings", height=6)
        for col, heading in zip(columns, headings):
            self.test_games_tree.heading(col, text=heading)
            self.test_games_tree.column(col, width=110, anchor="center")
        self.test_games_tree.pack(fill="both", expand=True, padx=8, pady=(2, 8))

    def _build_topbets_tab(self, parent):
        controls = ctk.CTkFrame(parent, fg_color="transparent")
        controls.pack(fill="x", padx=8, pady=(8, 4))

        ctk.CTkLabel(controls, text="Date:").pack(side="left", padx=(0, 6))
        self.topbets_date_entry = ctk.CTkEntry(controls, width=100, placeholder_text="today")
        self.topbets_date_entry.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Teams:").pack(side="left", padx=(0, 6))
        self.topbets_teams_entry = ctk.CTkEntry(controls, width=150, placeholder_text="blank = whole league")
        self.topbets_teams_entry.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Max Legs:").pack(side="left", padx=(0, 6))
        self.topbets_max_legs_menu = ctk.CTkOptionMenu(controls, values=["2", "3", "4", "5", "6"], width=70)
        self.topbets_max_legs_menu.set("4")
        self.topbets_max_legs_menu.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(controls, text="Stake $:").pack(side="left", padx=(0, 6))
        self.topbets_stake_entry = ctk.CTkEntry(controls, width=80, placeholder_text="optional")
        self.topbets_stake_entry.pack(side="left", padx=(0, 12))

        self.topbets_run_btn = ctk.CTkButton(controls, text="Find Top Bets", command=self._on_run_topbets)
        self.topbets_run_btn.pack(side="left")

        self.topbets_progress = ctk.CTkProgressBar(controls, mode="indeterminate", width=140)

        bettype_row = ctk.CTkFrame(parent, fg_color="transparent")
        bettype_row.pack(fill="x", padx=8, pady=(0, 4))
        ctk.CTkLabel(bettype_row, text="Include:", font=("", 12, "bold")).pack(side="left", padx=(0, 8))
        self.topbets_ml_cb = ctk.CTkCheckBox(bettype_row, text="Moneyline")
        self.topbets_ml_cb.select()
        self.topbets_ml_cb.pack(side="left", padx=(0, 10))
        self.topbets_nrfi_cb = ctk.CTkCheckBox(bettype_row, text="NRFI")
        self.topbets_nrfi_cb.select()
        self.topbets_nrfi_cb.pack(side="left", padx=(0, 10))
        self.topbets_hitter_cb = ctk.CTkCheckBox(bettype_row, text="Player Props (Hitters)")
        self.topbets_hitter_cb.select()
        self.topbets_hitter_cb.pack(side="left", padx=(0, 10))
        self.topbets_pitcher_cb = ctk.CTkCheckBox(bettype_row, text="Player Props (Pitchers)")
        self.topbets_pitcher_cb.select()
        self.topbets_pitcher_cb.pack(side="left", padx=(0, 10))
        self.topbets_diversify_cb = ctk.CTkCheckBox(bettype_row, text="Avoid same-game stacking")
        self.topbets_diversify_cb.select()
        self.topbets_diversify_cb.pack(side="left", padx=(0, 10))

        slider_row = ctk.CTkFrame(parent, fg_color="transparent")
        slider_row.pack(fill="x", padx=8, pady=(0, 4))
        ctk.CTkLabel(slider_row, text="Odds floor (min. confidence a leg must clear):").pack(
            side="left", padx=(0, 8))
        # Slider domain is PROBABILITY (0.5-0.95), not the raw American-odds number --
        # see parlay.filter_and_rank_legs's docstring for why odds aren't monotonic
        # across the +/-100 boundary and probability is the correct thing to slide on.
        # The label next to it shows the equivalent odds via parlay.prob_to_american_odds,
        # so what the user actually SEES and drags toward is odds language throughout.
        self.topbets_odds_slider = ctk.CTkSlider(slider_row, from_=0.5, to=0.95, number_of_steps=45,
                                                  width=220, command=self._on_topbets_odds_slider)
        self.topbets_odds_slider.set(0.55)
        self.topbets_odds_slider.pack(side="left", padx=(0, 12))
        self.topbets_odds_label = ctk.CTkLabel(slider_row, text="", width=110)
        self.topbets_odds_label.pack(side="left")
        self._on_topbets_odds_slider(0.55)

        self.topbets_log = ctk.CTkTextbox(parent, height=80)
        self.topbets_log.pack(fill="x", padx=8, pady=4)
        self.topbets_log.configure(state="disabled")

        self.topbets_summary = ctk.CTkTextbox(parent, height=170, font=("Courier", 12))
        self.topbets_summary.pack(fill="x", padx=8, pady=(0, 4))
        self.topbets_summary.insert("1.0", "Choose your bet types and odds floor above, then click "
                                            "Find Top Bets to build a recommended parlay.")
        self.topbets_summary.configure(state="disabled")

        body = ctk.CTkFrame(parent, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        ctk.CTkLabel(body, text="All Qualifying Legs", font=("", 12), text_color="#9aa5b1").pack(
            anchor="w", padx=4)
        table_frame = ctk.CTkFrame(body)
        table_frame.pack(fill="both", expand=True, pady=(2, 8))
        self.topbets_tree = ttk.Treeview(table_frame, columns=TOPBETS_COLUMNS, show="headings", height=8)
        for col, heading in zip(TOPBETS_COLUMNS, TOPBETS_HEADINGS):
            self.topbets_tree.heading(col, text=heading)
            self.topbets_tree.column(col, width=110, anchor="center")
        self.topbets_tree.column("pick", width=220, anchor="w")
        self.topbets_tree.column("game", width=190, anchor="w")
        self.topbets_tree.pack(fill="both", expand=True, side="left")
        t_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.topbets_tree.yview)
        self.topbets_tree.configure(yscrollcommand=t_scroll.set)
        t_scroll.pack(side="right", fill="y")
        self.topbets_tree.bind("<<TreeviewSelect>>", self._on_topbets_row_selected)

        self.topbets_detail = ctk.CTkTextbox(parent, height=140, font=("Courier", 12))
        self.topbets_detail.pack(fill="x", side="bottom", padx=8, pady=(0, 8))
        self.topbets_detail.insert("1.0", "Select a leg above to see its full detail.")
        self.topbets_detail.configure(state="disabled")

    # --- worker dispatch (main thread: only ever queues work, never blocks) --

    def _on_run_predictions(self):
        date_str = self.slate_date_entry.get().strip() or None
        self._set_slate_busy(True)
        self._clear_log(self.slate_log)
        threading.Thread(target=self._predict_worker, args=(date_str,), daemon=True).start()

    def _on_run_props(self):
        date_str = self.props_date_entry.get().strip() or None
        teams_text = self.props_teams_entry.get().strip() or None
        player_text = self.props_player_entry.get().strip() or None
        top_n = int(self.props_top_n_menu.get())
        skip_weather = bool(self.props_skip_weather_cb.get())
        self._set_props_busy(True)
        self._clear_log(self.props_log)
        threading.Thread(target=self._props_worker,
                          args=(date_str, teams_text, player_text, top_n, skip_weather), daemon=True).start()

    def _on_run_nrfi_train(self):
        n_seasons = int(self.nrfi_seasons_menu.get())
        seasons = seasons_from_lookback(n_seasons)
        team_names = parse_team_filter(self.nrfi_train_teams_entry.get())
        fetch_lineups = bool(self.nrfi_fetch_lineups_cb.get())
        self._set_nrfi_train_busy(True)
        self._clear_log(self.nrfi_log)
        threading.Thread(target=self._nrfi_train_worker, args=(seasons, team_names, fetch_lineups),
                          daemon=True).start()

    def _on_run_nrfi_predict(self):
        date_str = self.nrfi_predict_date_entry.get().strip() or None
        self._set_nrfi_predict_busy(True)
        self._clear_log(self.nrfi_log)
        threading.Thread(target=self._nrfi_predict_worker, args=(date_str,), daemon=True).start()

    def _on_run_training(self):
        n_seasons = int(self.train_seasons_menu.get())
        seasons = seasons_from_lookback(n_seasons)
        team_names = parse_team_filter(self.train_teams_entry.get())
        self._set_train_busy(True)
        self._clear_log(self.train_log)
        threading.Thread(target=self._train_worker, args=(seasons, team_names), daemon=True).start()

    def _on_topbets_odds_slider(self, value):
        """Live-updates the label next to the slider as it moves -- the slider's own
        value is a probability (see _build_topbets_tab's comment on why), but the
        label always shows the equivalent American odds, since that's the language
        the person actually asked to filter on."""
        odds = parlay.prob_to_american_odds(float(value))
        if odds is None:
            self.topbets_odds_label.configure(text="--")
            return
        sign = "+" if odds > 0 else ""
        self.topbets_odds_label.configure(text=f"{sign}{odds}   ({float(value):.0%} min.)")

    def _on_run_topbets(self):
        date_str = self.topbets_date_entry.get().strip() or None
        teams_text = self.topbets_teams_entry.get().strip() or None

        bet_types = []
        if bool(self.topbets_ml_cb.get()):
            bet_types.append("moneyline")
        if bool(self.topbets_nrfi_cb.get()):
            bet_types.append("nrfi")
        if bool(self.topbets_hitter_cb.get()):
            bet_types.append("player_prop_hitter")
        if bool(self.topbets_pitcher_cb.get()):
            bet_types.append("player_prop_pitcher")

        if not bet_types:
            self._clear_log(self.topbets_log)
            self._append_log(self.topbets_log, "Check at least one bet type above before running.")
            return

        diversify = bool(self.topbets_diversify_cb.get())
        max_legs = int(self.topbets_max_legs_menu.get())
        min_prob = float(self.topbets_odds_slider.get())

        stake_text = self.topbets_stake_entry.get().strip()
        stake = None
        if stake_text:
            try:
                stake = float(stake_text)
            except ValueError:
                stake = None
        self._current_stake = stake

        self._set_topbets_busy(True)
        self._clear_log(self.topbets_log)
        threading.Thread(target=self._topbets_worker,
                          args=(date_str, teams_text, bet_types, min_prob, max_legs, diversify),
                          daemon=True).start()

    # --- background workers (NEVER touch a widget directly -- queue only) --

    def _predict_worker(self, date_str):
        try:
            def cb(msg):
                self._queue.put({"type": "slate_log", "text": msg})
            preds = predict.predict_slate(date_str, progress_callback=cb)
            self._queue.put({"type": "slate_done", "predictions": preds})
        except FileNotFoundError:
            # No model.joblib on disk yet -- Train / Backtest hasn't been run. Caught here
            # (not in model.py's load_model, which stays consistent with nrfi.py's own
            # load_nrfi_model: no special-casing at the library level) for a clear,
            # actionable message instead of a raw traceback.
            self._queue.put({"type": "slate_error",
                              "error": "No trained model found yet -- use the Train / Backtest tab "
                                       "first (even a quick run works), then Run Predictions.",
                              "trace": ""})
        except Exception as e:
            self._queue.put({"type": "slate_error", "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()})

    def _props_worker(self, date_str, teams_text, player_text, top_n, skip_weather):
        try:
            def cb(msg):
                self._queue.put({"type": "props_log", "text": msg})
            hitters, pitchers, display_date = main.analyze_today(
                date_str=date_str, fetch_weather=not skip_weather, top_n=top_n,
                team_filter=teams_text, single_player=player_text,
                progress_callback=cb,
            )
            self._queue.put({"type": "props_done", "hitters": hitters, "pitchers": pitchers,
                              "display_date": display_date})
        except Exception as e:
            self._queue.put({"type": "props_error", "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()})

    def _train_worker(self, seasons, team_names):
        try:
            def cb(msg):
                self._queue.put({"type": "train_log", "text": msg})

            team_ids = None
            if team_names:
                import mlb_api
                team_ids = []
                for name in team_names:
                    tid, resolved_name = mlb_api.get_team_id(name)
                    team_ids.append(tid)
                    cb(f"Resolved '{name}' -> {resolved_name} (id {tid})")

            trained, result, rows = backtest.run_backtest(
                seasons, team_ids=team_ids, progress_callback=cb
            )
            self._queue.put({"type": "train_done", "result": result, "n_rows": len(rows)})
        except Exception as e:
            self._queue.put({"type": "train_error", "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()})

    def _nrfi_train_worker(self, seasons, team_names, fetch_lineups):
        try:
            def cb(msg):
                self._queue.put({"type": "nrfi_log", "text": msg})

            team_ids = None
            if team_names:
                import mlb_api
                team_ids = []
                for name in team_names:
                    tid, resolved_name = mlb_api.get_team_id(name)
                    team_ids.append(tid)
                    cb(f"Resolved '{name}' -> {resolved_name} (id {tid})")

            trained, result, rows = nrfi.run_nrfi_backtest(
                seasons, team_ids=team_ids, fetch_lineups=fetch_lineups, progress_callback=cb,
            )
            self._queue.put({"type": "nrfi_train_done", "result": result, "n_rows": len(rows)})
        except Exception as e:
            self._queue.put({"type": "nrfi_error", "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()})

    def _nrfi_predict_worker(self, date_str):
        try:
            def cb(msg):
                self._queue.put({"type": "nrfi_log", "text": msg})
            preds = nrfi.predict_todays_nrfi(date_str, progress_callback=cb)
            self._queue.put({"type": "nrfi_predict_done", "predictions": preds})
        except FileNotFoundError:
            # Specifically the "no trained model on disk yet" case -- caught here rather
            # than in nrfi.py itself (which stays consistent with model.py's load_model:
            # no special-casing at the library level) so the interactive UI can give a
            # clear next step instead of a raw traceback.
            self._queue.put({"type": "nrfi_error",
                              "error": "No trained NRFI model found yet -- use Train above first "
                                       "(even a quick 1-season run works), then Find NRFI Edges.",
                              "trace": ""})
        except Exception as e:
            self._queue.put({"type": "nrfi_error", "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()})

    def _topbets_worker(self, date_str, teams_text, bet_types, min_prob, max_legs, diversify):
        try:
            def cb(msg):
                self._queue.put({"type": "topbets_log", "text": msg})

            slate_predictions = []
            nrfi_predictions = []
            hitter_results = []
            pitcher_results = []

            if "moneyline" in bet_types:
                cb("Fetching moneyline predictions...")
                try:
                    slate_predictions = predict.predict_slate(date_str, progress_callback=cb)
                except FileNotFoundError:
                    # Same "no trained model on disk yet" case the Today's Slate tab handles --
                    # degrade gracefully here rather than aborting the whole Top Bets run just
                    # because one of several possible leg sources isn't available yet.
                    cb("No trained moneyline model found -- skipping moneyline legs "
                       "(use the Train / Backtest tab first).")

            if "nrfi" in bet_types:
                cb("Fetching NRFI predictions...")
                try:
                    nrfi_predictions = nrfi.predict_todays_nrfi(date_str, progress_callback=cb)
                except FileNotFoundError:
                    cb("No trained NRFI model found -- skipping NRFI legs "
                       "(use the NRFI tab's Train button first).")

            if "player_prop_hitter" in bet_types or "player_prop_pitcher" in bet_types:
                # analyze_today() always evaluates both sides together in one pass (no flag to
                # fetch just one) -- same cost either way, so ask for both and discard whichever
                # side wasn't checked rather than trying to avoid a fetch that isn't avoidable.
                cb("Fetching player-prop edges...")
                hitters, pitchers, _ = main.analyze_today(
                    date_str=date_str, team_filter=teams_text, top_n=25, progress_callback=cb,
                )
                hitter_results = hitters if "player_prop_hitter" in bet_types else []
                pitcher_results = pitchers if "player_prop_pitcher" in bet_types else []

            result = parlay.build_recommended_parlay(
                slate_predictions=slate_predictions, nrfi_predictions=nrfi_predictions,
                hitter_results=hitter_results, pitcher_results=pitcher_results,
                bet_types=bet_types, min_probability=min_prob, max_probability=0.97,
                max_legs=max_legs, diversify_games=diversify,
            )
            self._queue.put({"type": "topbets_done", "result": result})
        except Exception as e:
            self._queue.put({"type": "topbets_error", "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()})

    # --- queue polling (main thread only -- the ONLY place widgets are touched) --

    def _poll_queue(self):
        try:
            while True:
                msg = self._queue.get_nowait()
                self._handle_message(msg)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _handle_message(self, msg):
        t = msg["type"]
        if t == "slate_log":
            self._append_log(self.slate_log, msg["text"])
        elif t == "slate_done":
            self._set_slate_busy(False)
            self._populate_slate_table(msg["predictions"])
        elif t == "slate_error":
            self._set_slate_busy(False)
            self._append_log(self.slate_log, f"ERROR: {msg['error']}\n{msg['trace']}")
        elif t == "props_log":
            self._append_log(self.props_log, msg["text"])
        elif t == "props_done":
            self._set_props_busy(False)
            self._populate_props_tables(msg["hitters"], msg["pitchers"])
        elif t == "props_error":
            self._set_props_busy(False)
            self._append_log(self.props_log, f"ERROR: {msg['error']}\n{msg['trace']}")
        elif t == "nrfi_log":
            self._append_log(self.nrfi_log, msg["text"])
        elif t == "nrfi_train_done":
            self._set_nrfi_train_busy(False)
            self._append_log(self.nrfi_log,
                              f"Training complete: {msg['n_rows']} row(s), "
                              f"held-out accuracy {msg['result'].accuracy:.1%} "
                              f"(NRFI base rate {msg['result'].nrfi_base_rate:.1%}).")
        elif t == "nrfi_predict_done":
            self._set_nrfi_predict_busy(False)
            self._populate_nrfi_table(msg["predictions"])
        elif t == "nrfi_error":
            self._set_nrfi_train_busy(False)
            self._set_nrfi_predict_busy(False)
            trace = f"\n{msg['trace']}" if msg["trace"] else ""
            self._append_log(self.nrfi_log, f"ERROR: {msg['error']}{trace}")
        elif t == "train_log":
            self._append_log(self.train_log, msg["text"])
        elif t == "train_done":
            self._set_train_busy(False)
            self._populate_train_stats(msg["result"], msg["n_rows"])
        elif t == "train_error":
            self._set_train_busy(False)
            self._append_log(self.train_log, f"ERROR: {msg['error']}\n{msg['trace']}")
        elif t == "topbets_log":
            self._append_log(self.topbets_log, msg["text"])
        elif t == "topbets_done":
            self._set_topbets_busy(False)
            self._populate_topbets(msg["result"])
        elif t == "topbets_error":
            self._set_topbets_busy(False)
            self._append_log(self.topbets_log, f"ERROR: {msg['error']}\n{msg['trace']}")

    # --- widget updates (main thread only) -----------------------------

    def _clear_log(self, textbox):
        textbox.configure(state="normal")
        textbox.delete("1.0", "end")
        textbox.configure(state="disabled")

    def _append_log(self, textbox, text):
        textbox.configure(state="normal")
        textbox.insert("end", text + "\n")
        textbox.see("end")
        textbox.configure(state="disabled")

    def _set_slate_busy(self, busy):
        self.slate_run_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.slate_progress.pack(side="left", padx=(12, 0))
            self.slate_progress.start()
        else:
            self.slate_progress.stop()
            self.slate_progress.pack_forget()

    def _set_props_busy(self, busy):
        self.props_run_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.props_progress.pack(side="left", padx=(12, 0))
            self.props_progress.start()
        else:
            self.props_progress.stop()
            self.props_progress.pack_forget()

    def _set_train_busy(self, busy):
        self.train_run_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.train_progress.pack(side="left", padx=(12, 0))
            self.train_progress.start()
        else:
            self.train_progress.stop()
            self.train_progress.pack_forget()

    def _set_nrfi_train_busy(self, busy):
        self.nrfi_train_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.nrfi_train_progress.pack(side="left", padx=(12, 0))
            self.nrfi_train_progress.start()
        else:
            self.nrfi_train_progress.stop()
            self.nrfi_train_progress.pack_forget()

    def _set_nrfi_predict_busy(self, busy):
        self.nrfi_predict_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.nrfi_predict_progress.pack(side="left", padx=(12, 0))
            self.nrfi_predict_progress.start()
        else:
            self.nrfi_predict_progress.stop()
            self.nrfi_predict_progress.pack_forget()

    def _set_topbets_busy(self, busy):
        self.topbets_run_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.topbets_progress.pack(side="left", padx=(12, 0))
            self.topbets_progress.start()
        else:
            self.topbets_progress.stop()
            self.topbets_progress.pack_forget()

    def _populate_slate_table(self, predictions):
        self._current_predictions = predictions
        self.slate_tree.delete(*self.slate_tree.get_children())
        for i, pred in enumerate(predictions):
            self.slate_tree.insert("", "end", iid=str(i), values=format_slate_row(pred))
        if not predictions:
            self._append_log(self.slate_log, "No games with confirmed starters yet -- try again closer to first pitch.")

    def _on_slate_row_selected(self, _event):
        selection = self.slate_tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        pred = self._current_predictions[idx]
        self.slate_detail.configure(state="normal")
        self.slate_detail.delete("1.0", "end")
        self.slate_detail.insert("1.0", format_detail_text(pred))
        self.slate_detail.configure(state="disabled")

    def _populate_nrfi_table(self, predictions):
        self._current_nrfi_predictions = predictions
        self.nrfi_tree.delete(*self.nrfi_tree.get_children())
        for i, p in enumerate(predictions):
            self.nrfi_tree.insert("", "end", iid=str(i), values=format_nrfi_row(p))
        if not predictions:
            self._append_log(self.nrfi_log,
                              "No games with confirmed starters yet -- try again closer to first pitch.")

    def _on_nrfi_row_selected(self, _event):
        selection = self.nrfi_tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        pred = self._current_nrfi_predictions[idx]
        self.nrfi_detail.configure(state="normal")
        self.nrfi_detail.delete("1.0", "end")
        self.nrfi_detail.insert("1.0", format_nrfi_detail_text(pred))
        self.nrfi_detail.configure(state="disabled")

    def _populate_props_tables(self, hitters, pitchers):
        self._current_hitter_props = hitters
        self._current_pitcher_props = pitchers

        self.hitter_prop_tree.delete(*self.hitter_prop_tree.get_children())
        for i, r in enumerate(hitters):
            self.hitter_prop_tree.insert("", "end", iid=str(i), values=format_hitter_prop_row(r))

        self.pitcher_prop_tree.delete(*self.pitcher_prop_tree.get_children())
        for i, r in enumerate(pitchers):
            self.pitcher_prop_tree.insert("", "end", iid=str(i), values=format_pitcher_prop_row(r))

        if not hitters and not pitchers:
            self._append_log(self.props_log,
                              "No players evaluated -- check the log above for 'roster fetch FAILED' or "
                              "'no confirmed lineup yet' messages (a data-availability issue, not a sign "
                              "nothing looked good), or try again closer to first pitch.")

    def _on_hitter_prop_selected(self, _event):
        selection = self.hitter_prop_tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        self._show_prop_detail(self._current_hitter_props[idx])

    def _on_pitcher_prop_selected(self, _event):
        selection = self.pitcher_prop_tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        self._show_prop_detail(self._current_pitcher_props[idx])

    def _show_prop_detail(self, result):
        self.props_detail.configure(state="normal")
        self.props_detail.delete("1.0", "end")
        self.props_detail.insert("1.0", format_prop_detail_text(result))
        self.props_detail.configure(state="disabled")

    def _populate_train_stats(self, result, n_rows):
        for widget in self.train_stats_frame.winfo_children():
            widget.destroy()
        for label, value in format_backtest_summary(result, n_rows):
            card = ctk.CTkFrame(self.train_stats_frame)
            card.pack(side="left", padx=6, pady=4, fill="both", expand=True)
            ctk.CTkLabel(card, text=label, font=("", 12), text_color="#9aa5b1").pack(pady=(10, 2))
            ctk.CTkLabel(card, text=value, font=("", 20, "bold")).pack(pady=(0, 10))

        self.test_games_tree.delete(*self.test_games_tree.get_children())
        for i, row in enumerate(format_test_game_rows(result)):
            self.test_games_tree.insert("", "end", iid=str(i), values=row)

    def _populate_topbets(self, result):
        self._current_legs = result["all_candidates"]
        self.topbets_tree.delete(*self.topbets_tree.get_children())
        for i, leg in enumerate(self._current_legs):
            self.topbets_tree.insert("", "end", iid=str(i), values=format_leg_row(leg))

        self.topbets_summary.configure(state="normal")
        self.topbets_summary.delete("1.0", "end")
        self.topbets_summary.insert("1.0", format_parlay_summary_text(result, stake=self._current_stake))
        self.topbets_summary.configure(state="disabled")

        if not self._current_legs:
            self._append_log(self.topbets_log,
                              "No legs qualified -- try lowering the odds floor, checking more bet "
                              "types, or running again closer to first pitch once more starters/"
                              "lineups are confirmed.")

    def _on_topbets_row_selected(self, _event):
        selection = self.topbets_tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        leg = self._current_legs[idx]
        self.topbets_detail.configure(state="normal")
        self.topbets_detail.delete("1.0", "end")
        self.topbets_detail.insert("1.0", format_leg_detail_text(leg))
        self.topbets_detail.configure(state="disabled")


if __name__ == "__main__":
    MLBPredictorApp().mainloop()
