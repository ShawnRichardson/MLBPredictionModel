"""
career.py
---------
Builds a player's FULL MLB career game log (every season since debut, not
just the current year), with each game enriched with venue / weather /
day-night / opponent / opposing-pitcher context.

PERFORMANCE NOTE: this fetches schedule and weather data in BATCHES (one
API call per team-season for schedule, one call per venue-season for
weather) rather than one call per individual game. A player's career game
log itself is still one call per season (that's unavoidable -- it's the
per-game stat lines), but the enrichment context is batched, which turns
what used to be ~300+ calls per season into ~3-6.

Completed past seasons are cached to disk (they never change), so
re-running the analyzer doesn't re-fetch a 10-year career every time. The
current in-progress season is always re-fetched fresh since it's still
accumulating games.
"""

import os
import json
import time
from collections import defaultdict
from datetime import datetime

import mlb_api
import weather_api
from analysis import day_or_night as _day_or_night

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mlb_analyzer")


def _cache_path(player_id, season, player_type):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{player_id}_{season}_{player_type}.json")


def _load_cache(player_id, season, player_type):
    path = _cache_path(player_id, season, player_type)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _save_cache(player_id, season, player_type, enriched_games):
    path = _cache_path(player_id, season, player_type)
    try:
        with open(path, "w") as f:
            json.dump(enriched_games, f)
    except OSError:
        pass


def enrich_season(player_id, season, player_type="hitting", fetch_weather=True,
                   rate_limit_sec=0.05, progress=False):
    """
    Fetches and enriches a single season's game log using BATCHED schedule
    and weather lookups (a handful of API calls total, not one per game).
    """
    group = "hitting" if player_type == "hitting" else "pitching"
    game_log = mlb_api.get_game_log(player_id, season, group=group)
    if not game_log:
        return []

    # --- Step 1: batch-fetch each team's full season schedule (handles trades) ---
    team_ids = set()
    for entry in game_log:
        tid = entry.get("team", {}).get("id")
        if tid:
            team_ids.add(tid)

    game_info = {}  # gamePk -> schedule game dict (venue, probable pitchers, gameDate)
    for team_id in team_ids:
        try:
            sched_games = mlb_api.get_team_season_schedule(team_id, season)
        except Exception:
            sched_games = []
        for sg in sched_games:
            game_info[sg.get("gamePk")] = sg
        time.sleep(rate_limit_sec)

    if progress:
        print(f"      {season}: {len(game_log)} games played, "
              f"{len(team_ids)} team-schedule call(s) fetched")

    # --- Step 2: walk the game log, attach venue/pitcher/day-night, collect ---
    #             which (venue, date, hour) weather lookups we'll need ---
    venue_coords = {}
    venue_dates_needed = defaultdict(list)  # venue_id -> [(date_str, hour, game_pk)]
    partial = []

    for entry in game_log:
        game_pk = entry.get("game", {}).get("gamePk")
        date_str = entry.get("date")
        opponent = entry.get("opponent", {}).get("name")
        is_home = entry.get("isHome", None)
        stat = entry.get("stat", {})

        venue_id = venue_name = opposing_pitcher = day_night = None
        sched_game = game_info.get(game_pk)

        if sched_game:
            venue = sched_game.get("venue", {})
            venue_id = venue.get("id")
            venue_name = venue.get("name")

            game_datetime_str = sched_game.get("gameDate")
            dt_utc = mlb_api.parse_game_datetime(game_datetime_str) if game_datetime_str else None

            teams = sched_game.get("teams", {})
            for side in ("home", "away"):
                is_this_side_the_player_team = (side == "home") == bool(is_home)
                if not is_this_side_the_player_team:
                    opposing_pitcher = teams.get(side, {}).get("probablePitcher", {}).get("fullName")

            if venue_id and venue_id not in venue_coords:
                try:
                    lat, lon, _ = mlb_api.get_venue_coordinates(venue_id)
                    venue_coords[venue_id] = (lat, lon)
                except Exception:
                    venue_coords[venue_id] = (None, None)
                time.sleep(rate_limit_sec)
            lat, lon = venue_coords.get(venue_id, (None, None))

            if dt_utc:
                day_night = _day_or_night(dt_utc, lon)
                if fetch_weather and venue_id and not mlb_api.is_dome_venue(venue_id) and lat and lon:
                    venue_dates_needed[venue_id].append((dt_utc.strftime("%Y-%m-%d"), dt_utc.hour, game_pk))

        partial.append({
            "date": date_str,
            "stat": stat,
            "team_id": entry.get("team", {}).get("id"),
            "venue_id": venue_id,
            "venue_name": venue_name,
            "opponent": opponent,
            "is_home": is_home,
            "day_night": day_night,
            "weather": None,  # filled in below
            "opposing_pitcher": opposing_pitcher,
            "_game_pk": game_pk,
        })

    # --- Step 3: batch-fetch weather, ONE call per venue covering its full date range ---
    weather_by_game_pk = {}
    if fetch_weather:
        for venue_id, needed in venue_dates_needed.items():
            dates = [d for d, h, gp in needed]
            start, end = min(dates), max(dates)
            lat, lon = venue_coords.get(venue_id, (None, None))
            if not lat or not lon:
                continue
            try:
                batch = weather_api.get_weather_range(lat, lon, start, end)
            except Exception:
                batch = {}
            for date_str, hour, game_pk in needed:
                day_data = batch.get(date_str, {})
                weather_by_game_pk[game_pk] = day_data.get(hour)
            time.sleep(rate_limit_sec)

        if progress and venue_dates_needed:
            print(f"      {season}: weather fetched for {len(venue_dates_needed)} venue(s) "
                  f"(1 batched call each)")

    for rec in partial:
        gp = rec.pop("_game_pk")
        rec["game_pk"] = gp
        rec["weather"] = weather_by_game_pk.get(gp)

    return partial


def get_career_games(player_id, player_type="hitting", end_season=None, fetch_weather=True,
                      use_cache=True, progress=False, player_label=None):
    """
    Returns the player's FULL career, every season since their MLB debut
    through end_season (default: current year), each game enriched with
    venue/weather/day-night/opponent/opposing-pitcher context.
    """
    current_year = datetime.now().year
    end_season = end_season or current_year
    debut_year = mlb_api.get_player_debut_year(player_id)

    label = player_label or f"player {player_id}"
    if progress:
        print(f"  {label}: career spans {debut_year}-{end_season}")

    all_games = []
    for season in range(debut_year, end_season + 1):
        is_current_season = (season == current_year)
        cached = None if is_current_season else (_load_cache(player_id, season, player_type) if use_cache else None)

        if cached is not None:
            if progress:
                print(f"      {season}: loaded from cache ({len(cached)} games)")
            season_games = cached
        else:
            try:
                season_games = enrich_season(
                    player_id, season, player_type, fetch_weather=fetch_weather, progress=progress
                )
            except Exception as e:
                if progress:
                    print(f"      {season}: skipped ({e})")
                season_games = []
            if season_games and not is_current_season and use_cache:
                _save_cache(player_id, season, player_type, season_games)

        all_games.extend(season_games)

    return all_games
