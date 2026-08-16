"""
odds_api.py
-----------
Wraps a real moneyline-odds provider -- for LIVE predictions only. Read
this docstring before wiring it in anywhere; the limitation below isn't a
minor footnote, it changes what this feature actually does for the model.

THE ASYMMETRY, different from every other data source in this project:
every provider checked gates HISTORICAL odds behind a paid plan. The Odds
API's own docs, verified directly: "Historical MLB odds data is available
on paid usage plans." Free tiers cover CURRENT odds only. Consequences:
  - predict.py (today's slate) CAN use this for a real, live market signal.
  - backtest.py (historical training) CANNOT populate this feature for
    free -- it stays None/imputed for essentially every training row
    unless you get a paid historical-odds plan (or another source) and
    write a backfill, which this file does not attempt.
  - Net effect: this is real signal at PREDICTION time, but the trained
    model hasn't learned to weight it, since it's almost always missing
    during training -- same situation as confirmed-lineup features. It's
    wired in and ready; it doesn't make the model itself smarter yet.
  - predict.py now compensates for exactly that gap with a small post-hoc
    blend (see its MARKET_BLEND_WEIGHT / _blend_with_market): after a
    prediction is made, the model's own home-win probability is combined
    with this module's (de-vigged) implied probability at a fixed weight,
    rather than relying on a training-time coefficient that never had
    enough non-missing rows to learn from. Deliberately kept in predict.py
    rather than here or in model.py -- this module stays a pure
    odds-fetching/parsing wrapper, and model.py stays fetch-agnostic (see
    its own module docstring).
  - If you DO get historical odds later and this becomes a dominant
    input: "accuracy" stops being the right thing to report. A model that
    mostly parrots the market will look accurate without adding any real
    edge. At that point, evaluate deviation FROM the market specifically,
    not raw win-prediction accuracy -- flagged back when this project's
    feature list was first designed, worth repeating now that it's real.
    The same caution applies to MARKET_BLEND_WEIGHT itself: it isn't
    backtested against real historical odds (none exist for free, per
    above), so treat its current value as a conservative starting point,
    not a tuned one.

Provider: The Odds API (the-odds-api.com), used below since it has a
genuine free tier covering MLB moneylines (25 requests/day as of this
writing) -- verified against their own docs, not assumed. The endpoint
returns the WHOLE day's slate in one call, so one predict_slate() run
costs one request regardless of how many games are on the slate. If you
use a different provider, only _parse_odds_response and PROVIDER_BASE_URL
need to change -- get_todays_moneyline_odds()'s return shape is the
actual contract predict.py depends on.

CONFIGURATION: set the ODDS_API_KEY environment variable. With no key
set, get_todays_moneyline_odds() returns {} -- every caller treats that
identically to "no market data available today," the same graceful
degradation used everywhere else in this project, not a crash.

ON NRFI/FIRST-INNING MARKETS SPECIFICALLY (checked directly against The
Odds API's own docs before nrfi.py was built): this provider has no
first-inning-only market at all. Their closest analog, first-5-innings
period markets (h2h_1st_5_innings, totals_1st_5_innings, etc.), requires
their Business plan, not the free tier this file targets, and covers five
innings, not one. nrfi.py's implied-run-total feature (get_todays_
market_context, below) is therefore built from the ordinary h2h + totals
markets (both free-tier) and a documented approximation formula, NOT a
real NRFI-market fetch -- there is no free NRFI odds signal to fetch. If
you upgrade to a paid plan with period-market access later, wiring in
totals_1st_5_innings as an additional, more-direct signal would be a
natural next step; this file does not attempt it.
"""

import os
import requests

PROVIDER_BASE_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"
API_KEY_ENV_VAR = "ODDS_API_KEY"


def _get_api_key():
    return os.environ.get(API_KEY_ENV_VAR)


def american_odds_to_implied_prob(odds):
    """
    Standard American-odds-to-probability conversion. Positive odds
    (e.g. +150, an underdog) -> 100/(odds+100). Negative odds (e.g. -150,
    a favorite) -> |odds|/(|odds|+100). Pure, well-established math -- no
    external verification needed, unlike the parsing logic below.

    NOT vig-removed: a book's home + away implied probabilities will sum
    to slightly over 1.0 (their built-in margin). If you want the "fair"
    probability instead, divide each side by the sum of both sides'
    implied probs. _parse_odds_response below is that caller -- it does
    exactly this whenever it has both sides' prices, so this raw function
    stays simple and auditable rather than silently adjusting numbers
    itself.
    """
    if odds is None:
        return None
    try:
        odds = float(odds)
    except (TypeError, ValueError):
        return None
    if odds > 0:
        return 100.0 / (odds + 100.0)
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return None  # 0 isn't a valid American odds value


def _parse_odds_response(events):
    """
    events: the raw JSON list from the /v4/sports/baseball_mlb/odds
    endpoint. Shape inferred from the provider's own documented example
    (event -> bookmakers -> markets -> outcomes, each outcome named after
    a team with a 'price') -- I could not verify this field-by-field
    against a live response the way every other endpoint in this project
    was verified, since that needs a real API key. Treat this function as
    the one part of this file most likely to need a small adjustment
    against your actual first real response.

    Returns {(home_team_name, away_team_name): fair_implied_home_prob},
    using the MEDIAN price across books as each side's consensus line --
    less sensitive to one outlier book than a plain average.

    De-vigged whenever the away side's price could also be parsed:
    divides the home side's implied probability by (home implied + away
    implied), which sum to slightly over 1.0 because of the book's
    built-in margin (see american_odds_to_implied_prob's docstring). This
    is that docstring's "caller" -- doing the de-vig once, here, means
    every downstream consumer (predict.py's market blend) works with a
    fair probability without each having to remember to adjust it
    itself. Falls back to the raw (vigged) implied probability if the
    away side's price couldn't be found -- still a meaningfully useful
    signal, just with the book's few-percent margin baked in.
    """
    result = {}
    for event in events:
        home_team = event.get("home_team")
        away_team = event.get("away_team")
        if not home_team or not away_team:
            continue

        home_prices = []
        away_prices = []
        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for outcome in market.get("outcomes", []):
                    name = outcome.get("name")
                    if name == home_team:
                        home_prices.append(outcome.get("price"))
                    elif name == away_team:
                        away_prices.append(outcome.get("price"))

        if not home_prices:
            continue
        home_prices.sort()
        median_home_price = home_prices[len(home_prices) // 2]
        implied_home = american_odds_to_implied_prob(median_home_price)
        if implied_home is None:
            continue

        fair_home_prob = implied_home
        if away_prices:
            away_prices.sort()
            median_away_price = away_prices[len(away_prices) // 2]
            implied_away = american_odds_to_implied_prob(median_away_price)
            if implied_away is not None and (implied_home + implied_away) > 0:
                fair_home_prob = implied_home / (implied_home + implied_away)

        result[(home_team, away_team)] = round(fair_home_prob, 4)

    return result


def _fetch_events(markets):
    """
    Raw fetch from the odds provider for the given markets (comma-separated,
    e.g. 'h2h' or 'h2h,totals'), or None if no key is configured or the
    request fails. Shared by get_todays_moneyline_odds (h2h only, unchanged
    behavior/cost from before this function existed) and
    get_todays_market_context (h2h + totals together, one call) below --
    pulled out so the NRFI predictor's extra need for a totals line doesn't
    change what the existing moneyline path requests or costs.
    """
    api_key = _get_api_key()
    if not api_key:
        return None
    try:
        resp = requests.get(PROVIDER_BASE_URL, params={
            "regions": "us", "markets": markets, "oddsFormat": "american", "apiKey": api_key,
        }, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def get_todays_moneyline_odds():
    """
    Returns {(home_team_name, away_team_name): implied_home_prob} for
    today's/upcoming MLB games, or {} if no API key is configured or the
    request fails for any reason -- designed to degrade to "no market
    signal" rather than break a prediction run that doesn't have odds
    configured, or one where the provider is temporarily unavailable.

    NOTE on team name matching: this returns the odds PROVIDER's own team
    name strings (e.g. whatever The Odds API calls the Yankees), which
    may not exactly match the MLB Stats API's own team names that the
    rest of this project uses. predict.py does a direct string match;
    if your provider's naming differs, that match will silently come up
    empty rather than error -- worth spot-checking on a real run.
    """
    events = _fetch_events("h2h")
    if events is None:
        return {}
    return _parse_odds_response(events)


RUN_SHIFT_PER_WINPROB_POINT = 0.60  # see _split_implied_runs's docstring


def _parse_totals(event):
    """
    Median total-runs LINE (not a probability) across books for one event.
    Unlike h2h, a totals market's two sides (Over/Under) are prices on the
    same number, not competing win probabilities, so there's nothing to
    de-vig here the way _parse_odds_response de-vigs h2h -- just the
    consensus line itself.
    """
    lines = []
    for bookmaker in event.get("bookmakers", []):
        for market in bookmaker.get("markets", []):
            if market.get("key") != "totals":
                continue
            for outcome in market.get("outcomes", []):
                point = outcome.get("point")
                if point is not None:
                    lines.append(point)
    if not lines:
        return None
    lines.sort()
    return lines[len(lines) // 2]


def _split_implied_runs(total_runs, fair_home_prob):
    """
    Splits a game's total-runs line between the two teams using their
    relative win-probability skew -- a standard bettor approximation, not
    a single universally-agreed formula (there isn't one):

        implied_home_runs = total/2 + (fair_home_prob - 0.5) * RUN_SHIFT_PER_WINPROB_POINT * total
        implied_away_runs = total - implied_home_runs

    RUN_SHIFT_PER_WINPROB_POINT (0.60) is a deliberately moderate,
    documented constant, NOT calibrated against this project's own data
    the way analysis.compute_fip_constant is -- there's no free historical
    odds source to calibrate it against (see this module's docstring on
    that exact limitation, which applies here too). Treat the resulting
    implied_home_runs/implied_away_runs as a reasonable, adjustable
    approximation of the market's view, not a precise number the market
    itself publishes.

    Returns (None, None) if either input is missing.
    """
    if total_runs is None or fair_home_prob is None:
        return None, None
    shift = (fair_home_prob - 0.5) * RUN_SHIFT_PER_WINPROB_POINT * total_runs
    implied_home = total_runs / 2 + shift
    implied_away = total_runs - implied_home
    return round(implied_home, 2), round(implied_away, 2)


def _parse_market_context(events):
    result = {}
    for event in events:
        home_team = event.get("home_team")
        away_team = event.get("away_team")
        if not home_team or not away_team:
            continue
        # Reuses _parse_odds_response's existing, already-tested h2h/de-vig logic
        # (called on a single-event list) rather than duplicating it.
        fair_home_prob = _parse_odds_response([event]).get((home_team, away_team))
        total_runs = _parse_totals(event)
        implied_home, implied_away = _split_implied_runs(total_runs, fair_home_prob)
        result[(home_team, away_team)] = {
            "fair_home_prob": fair_home_prob,
            "total_runs": total_runs,
            "implied_home_runs": implied_home,
            "implied_away_runs": implied_away,
        }
    return result


def get_todays_market_context():
    """
    Returns {(home_team, away_team): {"fair_home_prob", "total_runs",
    "implied_home_runs", "implied_away_runs"}} for today's/upcoming MLB
    games -- built for the NRFI predictor's team-implied-runs feature,
    which needs both the win-probability skew AND the total-runs line
    (see _split_implied_runs for the exact, documented formula). {} if no
    key is configured or the request fails; any individual field a
    specific game is missing (e.g. totals not offered by your region/plan)
    comes back None inside that game's dict rather than dropping the
    game entirely -- same graceful-degradation convention as everywhere
    else in this file.

    Costs a SEPARATE API call/credit from get_todays_moneyline_odds (which
    only ever requests h2h) -- this one additionally requests totals, so a
    caller wanting both the main model's market_implied_home_prob feature
    AND the NRFI predictor's implied-run-total feature will use 2 calls,
    not 1. Kept as two functions rather than merging them so the existing
    moneyline path's request (and cost) is completely unaffected by
    whatever the NRFI predictor does or doesn't need.
    """
    events = _fetch_events("h2h,totals")
    if events is None:
        return {}
    return _parse_market_context(events)

