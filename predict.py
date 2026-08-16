"""
predict.py
----------
Predicts moneyline win probability and projected run differential for
today's (or a given date's) MLB slate, using an already-trained model
(model.py's save_model/load_model) plus live, point-in-time-correct team
and starter context.

This is the "today" counterpart to backtest.py's historical corpus
builder -- it reuses backtest.py's build_team_game_features,
build_team_histories, and build_starter_cache AS-IS (none of them are
historical-specific; they take as_of_date/season as plain parameters, so
today's date and current season work exactly the same way a historical
game's would). The only things genuinely different here:
  - mlb_api.get_todays_schedule() instead of a completed historical game
  - weather_api.get_weather_forecast() instead of the historical archive
  - team.rest_info() instead of team.py's per-game historical rest fields
    (a live game isn't in any team's history yet, so there's nothing to
    read those off of directly)
  - no home_win/run_diff labels, since the outcome is unknown -- this
    module returns predictions, not TrainingRow objects
  - a post-hoc market-odds blend (_blend_with_market) applied to the
    model's own win probability when live odds are available -- see
    odds_api.py's module docstring for why this can't just be a trained
    feature weight

Requires a trained model already saved to disk (backtest.py's
run_backtest saves one automatically). This module does not train
anything itself.

Every test in this project so far, including this file's,
uses mocked API responses -- the environment this was written in has no
network access, so none of it has been run against the real MLB API or
Open-Meteo. The __main__ block below is meant to be the first real
end-to-end check: run it for real, and either it produces sensible
predictions for actual games, or something in the chain surfaces an
error worth knowing about before trusting any of this.
"""

import sys
from datetime import datetime, timezone

import mlb_api
import weather_api
import team
import analysis
import model
import backtest
import odds_api
import lineup
from backtest import _emit


def _team_id_from_side(game, side):
    return (game.get("teams", {}).get(side, {}) or {}).get("team", {}).get("id")


def _team_name_from_side(game, side):
    return (game.get("teams", {}).get(side, {}) or {}).get("team", {}).get("name")


def _probable_pitcher(game, side):
    p = (game.get("teams", {}).get(side, {}) or {}).get("probablePitcher") or {}
    return p.get("id"), p.get("fullName")


def get_slate_games(date_str=None):
    """
    Today's (or a given date's) games reduced to just what predict_slate
    needs. Games without a confirmed probable pitcher on both sides are
    skipped - MLB doesn't post these until a few hours before first pitch,
    so an early-morning run will show fewer games than a
    same-day-afternoon run. Lineup IDs come along too, via mlb_api.get_confirmed_lineup 
    - may be [] even when starters are confirmed, since lineups post later.
    """
    raw_games = mlb_api.get_todays_schedule(date_str)
    games = []
    for g in raw_games:
        home_id, away_id = _team_id_from_side(g, "home"), _team_id_from_side(g, "away")
        home_pid, home_pname = _probable_pitcher(g, "home")
        away_pid, away_pname = _probable_pitcher(g, "away")
        if not (home_id and away_id and home_pid and away_pid):
            continue
        games.append({
            "game_pk": g.get("gamePk"),
            "game_date": g.get("gameDate"),
            "venue_id": (g.get("venue") or {}).get("id"),
            "venue_name": (g.get("venue") or {}).get("name"),
            "home_team_id": home_id, "away_team_id": away_id,
            "home_team_name": _team_name_from_side(g, "home"),
            "away_team_name": _team_name_from_side(g, "away"),
            "home_pitcher_id": home_pid, "home_pitcher_name": home_pname,
            "away_pitcher_id": away_pid, "away_pitcher_name": away_pname,
            "home_lineup_ids": mlb_api.get_confirmed_lineup(g, "home"),
            "away_lineup_ids": mlb_api.get_confirmed_lineup(g, "away"),
        })
    return games


def _forecast_weather_for_game(venue_id, game_date_str, venue_coords_cache):
    """Returns (weather_dict_or_None, day_night_or_None). Mirrors
    team.py's own dome/coordinate handling so a live prediction's weather
    treatment matches how the training data treated the same venue."""
    if venue_id is None or mlb_api.is_dome_venue(venue_id):
        return None, None
    if venue_id not in venue_coords_cache:
        try:
            lat, lon, _ = mlb_api.get_venue_coordinates(venue_id)
        except Exception:
            lat, lon = None, None
        venue_coords_cache[venue_id] = (lat, lon)
    lat, lon = venue_coords_cache[venue_id]

    dt_utc = mlb_api.parse_game_datetime(game_date_str) if game_date_str else None
    day_night = analysis.day_or_night(dt_utc, lon) if dt_utc else None
    if not lat or not lon or not dt_utc:
        return None, day_night

    try:
        weather = weather_api.get_weather_forecast(lat, lon, dt_utc.strftime("%Y-%m-%d"), dt_utc.hour)
    except Exception:
        weather = None
    return weather, day_night


def _resolve_live_rest(team_history, as_of_date, this_game_day_night):
    """team.rest_info() gives rest_days + whether the last game was a
    night game; combined with today's own day/night, that's the same
    day-after-night definition team.py's historical enrichment uses
    (rest <= 1 and night-then-day), just computed for a game that isn't
    in the history yet."""
    info = team.rest_info(team_history, as_of_date=as_of_date)
    rest_days = info.get("rest_days")
    is_day_after_night = bool(
        info.get("last_game_was_night") and (rest_days or 0) <= 1 and this_game_day_night == "day"
    )
    return rest_days, is_day_after_night


MARKET_BLEND_WEIGHT = 0.35  # weight given to the market's own (de-vigged) implied
                             # probability when blending it with the model's own
                             # home-win probability -- see _blend_with_market below.
                             # Deliberately conservative (the model still gets the
                             # majority vote 0.65/0.35): this number isn't backtested
                             # against real historical odds (none exist for free --
                             # see odds_api.py's module docstring), so treat it as a
                             # reasonable starting point to revisit if a historical
                             # odds source ever becomes available.


def _blend_with_market(model_home_prob, market_home_prob, weight=MARKET_BLEND_WEIGHT):
    """
    Combines the model's own home-win probability with the market's
    de-vigged implied probability for the same game, when live odds were
    available.

    market_implied_home_prob is already one of model.py's
    FEATURE_NAMES, so it already sits inside the feature vector
    predict_game scores against - but it's missing (None -> imputed) for
    virtually every historical training row, since free odds APIs cover
    only current odds, not historical ones. A column that's almost always
    missing in training ends up with almost no learned weight, no matter
    how predictive it genuinely is live. This blend is a deliberate,
    explicit correction for that specific train/live asymmetry, applied
    after the model's own prediction rather than trusting the model to
    have learned it unaided. It lives here (not in model.py) because
    model.py is intentionally fetch- and source-agnostic; this blend only
    makes sense once you know the extra probability came specifically
    from the betting market.

    Only touches the win-probability side of a prediction - moneyline
    odds carry no margin/spread information, so predicted_run_diff is
    left as the model's own regression output, unblended.

    Returns model_home_prob unchanged if market_home_prob is None, so
    callers can apply this unconditionally rather than branching first.
    """
    if market_home_prob is None:
        return model_home_prob
    return round((1 - weight) * model_home_prob + weight * market_home_prob, 3)


def predict_slate(date_str=None, model_path=None, use_cache=True, progress=False, progress_callback=None):
    """
    Returns a list of prediction dicts, one per today's game with a
    confirmed probable starter on both sides, sorted by how far the
    predicted win probability is from a toss-up (most confident first).
    Each dict includes the raw GameContext it was built from, so a report
    layer (gui.py) can show its work rather than just a bare number.
    """
    slate = get_slate_games(date_str)
    if not slate:
        _emit(progress, progress_callback,
              "No games with confirmed probable pitchers on both sides yet -- try again closer to first pitch.")
        return []

    trained = model.load_model(model_path)

    team_ids = sorted({g["home_team_id"] for g in slate} | {g["away_team_id"] for g in slate})
    current_season = datetime.now(timezone.utc).year
    seasons = [current_season - 1, current_season]  # need last season too, for the prior-season features

    _emit(progress, progress_callback, f"Fetching recent history for {len(team_ids)} teams playing today...")
    team_histories = backtest.build_team_histories(team_ids, seasons, use_cache=use_cache, fetch_weather=True,
                                                     progress=progress, progress_callback=progress_callback)

    starter_ids = {g["home_pitcher_id"] for g in slate} | {g["away_pitcher_id"] for g in slate}
    _emit(progress, progress_callback, f"Fetching career stats for {len(starter_ids)} probable starters...")
    starter_cache = backtest.build_starter_cache(starter_ids, progress=progress, progress_callback=progress_callback)

    park_factors = team.compute_park_factors(team_histories)
    venue_coords_cache = {}
    today_str = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    _emit(progress, progress_callback, "Fetching live moneyline odds (if ODDS_API_KEY is configured)...")
    odds_by_matchup = odds_api.get_todays_moneyline_odds()
    if odds_by_matchup:
        _emit(progress, progress_callback, f"  got market odds for {len(odds_by_matchup)} game(s)")
    else:
        _emit(progress, progress_callback,
              "  no market odds available (no ODDS_API_KEY set, or provider request failed/returned nothing) "
              "-- predictions will proceed without a market signal, same as before this feature existed")

    predictions = []
    for g in slate:
        weather, day_night = _forecast_weather_for_game(g["venue_id"], g["game_date"], venue_coords_cache)

        try:
            home_features = backtest.build_team_game_features(
                team_id=g["home_team_id"], opposing_starter_id=g["away_pitcher_id"],
                team_history=team_histories[g["home_team_id"]], as_of_date=today_str, season=current_season,
                is_home_side=True, starter_id=g["home_pitcher_id"], starter_cache=starter_cache,
            )
            home_features.rest_days, home_features.is_day_after_night = _resolve_live_rest(
                team_histories[g["home_team_id"]], today_str, day_night
            )

            away_features = backtest.build_team_game_features(
                team_id=g["away_team_id"], opposing_starter_id=g["home_pitcher_id"],
                team_history=team_histories[g["away_team_id"]], as_of_date=today_str, season=current_season,
                is_home_side=False, starter_id=g["away_pitcher_id"], starter_cache=starter_cache,
            )
            away_features.rest_days, away_features.is_day_after_night = _resolve_live_rest(
                team_histories[g["away_team_id"]], today_str, day_night
            )

            if g["home_lineup_ids"]:
                home_features.lineup_ops_deviation = lineup.lineup_strength_deviation(
                    g["home_lineup_ids"], today_str, home_features.prior_season_ops
                )
            if g["away_lineup_ids"]:
                away_features.lineup_ops_deviation = lineup.lineup_strength_deviation(
                    g["away_lineup_ids"], today_str, away_features.prior_season_ops
                )
        except Exception as e:
            _emit(progress, progress_callback, f"  skipped {g['away_team_name']} @ {g['home_team_name']}: {e}")
            continue

        # Exact string match against the odds provider's own team names -- see odds_api.py's
        # docstring: this may need adjusting for your specific provider's naming.
        market_prob = odds_by_matchup.get((g["home_team_name"], g["away_team_name"]))

        context = model.GameContext(
            home=home_features, away=away_features,
            park_factor=(park_factors.get(g["venue_id"]) or {}).get("factor", 1.0),
            temp_c=(weather or {}).get("temperature_c"),
            wind_kmh=(weather or {}).get("wind_speed_kmh"),
            humidity_pct=(weather or {}).get("humidity_pct"),
            is_rain=((weather or {}).get("condition") == "rain"),
            is_night=(day_night == "night"),
            market_implied_home_prob=market_prob,
            date=today_str, game_pk=g["game_pk"],
            home_team_id=g["home_team_id"], away_team_id=g["away_team_id"],
        )

        result = model.predict_game(trained, context)

        if market_prob is not None:
            # Post-hoc market blend -- see _blend_with_market's docstring for why this is
            # necessary on top of market_implied_home_prob already being a model feature.
            # predicted_run_diff is untouched (moneyline odds carry no margin info);
            # models_agree is recomputed against the SAME regression sign as before, just
            # compared to the blended winner instead of the model-only one.
            blended_home_prob = _blend_with_market(result.home_win_prob, market_prob)
            blended_winner = "home" if blended_home_prob >= 0.5 else "away"
            regression_pick = "home" if result.predicted_run_diff > 0 else "away"
            result = model.PredictionResult(
                home_win_prob=blended_home_prob,
                away_win_prob=round(1 - blended_home_prob, 3),
                predicted_run_diff=result.predicted_run_diff,
                predicted_winner=blended_winner,
                models_agree=(blended_winner == regression_pick),
            )

        predictions.append({
            "matchup": f"{g['away_team_name']} @ {g['home_team_name']}",
            "venue": g["venue_name"],
            "home_pitcher": g["home_pitcher_name"], "away_pitcher": g["away_pitcher_name"],
            "prediction": result,
            "context": context,
            "n_imputed": model.missing_feature_count(context),
            "market_blended": market_prob is not None,
        })

    predictions.sort(key=lambda p: abs(p["prediction"].home_win_prob - 0.5), reverse=True)
    _emit(progress, progress_callback, f"\n{len(predictions)} prediction(s) ready.")
    return predictions


if __name__ == "__main__":
    date_arg = sys.argv[1] if len(sys.argv) > 1 else None
    preds = predict_slate(date_arg, progress=True)
    print(f"\n{'=' * 70}\nTODAY'S SLATE -- {len(preds)} game(s) with confirmed starters\n{'=' * 70}")
    for p in preds:
        r = p["prediction"]
        print(f"\n{p['matchup']}  ({p['venue']})")
        print(f"  {p['away_pitcher']} vs {p['home_pitcher']}")
        print(f"  Home win: {r.home_win_prob:.1%}   Away win: {r.away_win_prob:.1%}")
        print(f"  Projected margin (home perspective): {r.predicted_run_diff:+.1f}   Pick: {r.predicted_winner}")
        print(f"  Data quality: {p['n_imputed']} feature(s) imputed"
              + ("   (blended with live market odds)" if p.get("market_blended") else ""))
