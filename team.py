"""
team.py
-------
Team-level counterpart to career.py. Builds a team's full game history
(final score, venue, weather, day/night, opponent, own/opposing starter,
rest days) using the same batched-schedule + batched-weather approach
already proven out in career.py, then turns that history into the
offense/defense/recent-form/situational numbers the moneyline & spread
model needs.

SCOPE: this module is data collection + derived-stat computation ONLY. It
does not build model feature vectors (home-minus-away diffs, etc.), do any
train/test splitting, or import scikit-learn -- that's model.py's job
(not built yet). Everything here returns plain dicts, the same convention
analysis.py already uses for player rate stats.

Two families of function here, deliberately kept separate:
  - GAME-HISTORY functions (recent_form, season_form, home_road_splits,
    rest_info, compute_park_factors) are built from our OWN collected
    per-game data, so they're point-in-time correct -- you can pass
    as_of_date and get a number that only reflects games strictly before
    that date. This is what makes backtesting honest (see README/plan
    notes on point-in-time features).
  - SEASON-STATS pass-throughs (season_rate_stats, fielding_profile,
    handedness_splits, injury_count) wrap MLB's own season-aggregate
    endpoints, which compute rate stats (OPS, ERA, fielding%) correctly
    weighted -- more reliable than us re-deriving them from box scores.
    IMPORTANT CAVEAT: these have no historical date-cutoff parameter (confirmed
    against the documented endpoint parameters -- only the all-teams plural
    endpoint supports startDate/endDate, not the single-team one used here),
    so they are season-to-date as of whenever they're called. Fine for
    "today's slate" predictions. For historical backtest training rows,
    the caller will need to use the prior completed season's number instead,
    or fall back to the point-in-time game-history stats above -- a decision
    for backtest.py, not this module.
"""

import os
import json
import time
from collections import defaultdict
from datetime import datetime

import mlb_api
import weather_api
import analysis

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mlb_analyzer")
MIN_SAMPLE_FOR_CONFIDENCE = analysis.MIN_SAMPLE_FOR_CONFIDENCE


# ---------------------------------------------------------------------------
# Caching (mirrors career.py's cache, separate filename namespace so team
# and player caches never collide)
# ---------------------------------------------------------------------------

def _cache_path(team_id, season):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"team_{team_id}_{season}.json")


def _load_cache(team_id, season):
    path = _cache_path(team_id, season)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _save_cache(team_id, season, games):
    path = _cache_path(team_id, season)
    try:
        with open(path, "w") as f:
            json.dump(games, f)
    except OSError:
        pass


def _first_innings_cache_path(team_id, season):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"team_{team_id}_{season}_first_innings.json")


def _load_first_innings_cache(team_id, season):
    path = _first_innings_cache_path(team_id, season)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _save_first_innings_cache(team_id, season, by_game_pk):
    path = _first_innings_cache_path(team_id, season)
    try:
        with open(path, "w") as f:
            json.dump(by_game_pk, f)
    except OSError:
        pass


def _days_between(date_str_a, date_str_b):
    if not date_str_a or not date_str_b:
        return None
    a = datetime.strptime(date_str_a, "%Y-%m-%d")
    b = datetime.strptime(date_str_b, "%Y-%m-%d")
    return (b - a).days


# ---------------------------------------------------------------------------
# Game history collection (batched schedule + batched weather, same
# philosophy as career.py's enrich_season)
# ---------------------------------------------------------------------------

def enrich_team_season(team_id, season, fetch_weather=True, rate_limit_sec=0.05, progress=False):
    """
    Fetches and enriches one team's completed-game history for one season,
    keyed on the TEAM's own results (runs for/against) rather than an
    individual player's stat line. One schedule call (now hydrated with
    linescore) + a handful of batched weather calls, same as career.py.
    """
    sched_games = mlb_api.get_team_season_schedule(team_id, season)
    if not sched_games:
        return []

    venue_coords = {}
    venue_dates_needed = defaultdict(list)
    partial = []

    for sg in sched_games:
        score = mlb_api.extract_final_score(sg)
        if score is None:
            continue  # not yet played, postponed, or suspended without a final score
        home_runs, away_runs = score

        teams = sg.get("teams", {})
        home_team_id = teams.get("home", {}).get("team", {}).get("id")
        is_home = (home_team_id == team_id)
        own_side, opp_side = ("home", "away") if is_home else ("away", "home")
        own_runs, opp_runs = (home_runs, away_runs) if is_home else (away_runs, home_runs)

        opponent_team = teams.get(opp_side, {}).get("team", {})
        own_pitcher = teams.get(own_side, {}).get("probablePitcher") or {}
        opp_pitcher = teams.get(opp_side, {}).get("probablePitcher") or {}

        venue = sg.get("venue", {})
        venue_id = venue.get("id")
        venue_name = venue.get("name")

        game_datetime_str = sg.get("gameDate")
        dt_utc = mlb_api.parse_game_datetime(game_datetime_str) if game_datetime_str else None
        date_str = sg.get("officialDate") or (game_datetime_str[:10] if game_datetime_str else None)

        if venue_id and venue_id not in venue_coords:
            try:
                lat, lon, _ = mlb_api.get_venue_coordinates(venue_id)
            except Exception:
                lat, lon = None, None
            venue_coords[venue_id] = (lat, lon)
            time.sleep(rate_limit_sec)
        lat, lon = venue_coords.get(venue_id, (None, None))

        day_night = analysis.day_or_night(dt_utc, lon) if dt_utc else None

        if fetch_weather and dt_utc and venue_id and not mlb_api.is_dome_venue(venue_id) and lat and lon:
            venue_dates_needed[venue_id].append((dt_utc.strftime("%Y-%m-%d"), dt_utc.hour, sg.get("gamePk")))

        partial.append({
            "date": date_str,
            "gamePk": sg.get("gamePk"),
            "is_home": is_home,
            "runs_for": own_runs,
            "runs_against": opp_runs,
            "venue_id": venue_id,
            "venue_name": venue_name,
            "day_night": day_night,
            "weather": None,  # filled in below
            "opponent_id": opponent_team.get("id"),
            "opponent_name": opponent_team.get("name"),
            "own_starter_id": own_pitcher.get("id"),
            "own_starter_name": own_pitcher.get("fullName"),
            "opposing_starter_id": opp_pitcher.get("id"),
            "opposing_starter_name": opp_pitcher.get("fullName"),
        })

    # batched weather: one call per venue covering its whole needed date range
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
            print(f"      team {team_id} {season}: weather fetched for {len(venue_dates_needed)} venue(s)")

    for rec in partial:
        rec["weather"] = weather_by_game_pk.get(rec["gamePk"])

    # sort chronologically, then derive rest days / day-after-night from
    # each game's adjacent predecessor within this season
    partial.sort(key=lambda r: r["date"] or "")
    for i, rec in enumerate(partial):
        if i == 0:
            rec["rest_days"] = None
            rec["day_game_after_night"] = False
            continue
        prev = partial[i - 1]
        rest = _days_between(prev["date"], rec["date"])
        rec["rest_days"] = rest
        # rest_days == 1 covers the standard "night game, then next calendar
        # day's day game" case; rest_days == 0 covers a same-day doubleheader
        # (first game at night, second in the day) -- both are the "very
        # little recovery time" scenario this flag is meant to capture.
        rec["day_game_after_night"] = bool(
            prev.get("day_night") == "night" and rec.get("day_night") == "day"
            and rest is not None and rest <= 1
        )

    return partial


def get_team_history(team_id, seasons, use_cache=True, fetch_weather=True, progress=False, team_label=None):
    """
    Returns a team's game history across the given seasons (an iterable of
    ints), each game enriched as above. Mirrors career.get_career_games's
    caching behavior exactly: completed seasons are cached to disk, the
    current in-progress season is always re-fetched fresh since it's still
    accumulating games.
    """
    current_year = datetime.now().year
    label = team_label or f"team {team_id}"
    all_games = []
    for season in seasons:
        is_current_season = (season == current_year)
        cached = None if is_current_season else (_load_cache(team_id, season) if use_cache else None)
        if cached is not None:
            if progress:
                print(f"      {label} {season}: loaded from cache ({len(cached)} games)")
            season_games = cached
        else:
            try:
                season_games = enrich_team_season(team_id, season, fetch_weather=fetch_weather, progress=progress)
            except Exception as e:
                if progress:
                    print(f"      {label} {season}: skipped ({e})")
                season_games = []
            if season_games and not is_current_season and use_cache:
                _save_cache(team_id, season, season_games)
        all_games.extend(season_games)
    return all_games


def attach_first_inning_data(games, team_id, use_cache=True, rate_limit_sec=0.05, progress=False):
    """
    OPT-IN enrichment for the NRFI predictor: fetches inning-1 runs for
    every game in `games` (a team's history list, as returned by
    get_team_history -- each entry already carries 'gamePk' and 'is_home')
    and attaches first_inning_runs_for / first_inning_runs_against
    directly onto each dict (mutated in place; the same list is also
    returned, for chaining). "for"/"against" are resolved the same
    is_home-relative way enrich_team_season already resolves runs_for/
    runs_against for the full game.

    COST: mlb_api.get_inning_linescore has NO BATCHED EQUIVALENT (see its
    own docstring) -- this is ONE EXTRA API CALL PER GAME, the same "real
    added cost, opt-in only" profile as backtest.py's fetch_lineups. For a
    full-league, multi-season NRFI training corpus that's thousands of
    calls; for a live "today's slate" prediction it's bounded by however
    many recent games this one team's history covers. Cached to disk per
    team+season in a SEPARATE namespace from get_team_history's own cache
    (they can never collide), so a repeated corpus build doesn't re-fetch
    a completed season's worth of already-seen games. Same
    completed-seasons-never-change assumption as every other cache here;
    the current in-progress season is always re-fetched fresh.

    Games this couldn't be resolved for (missing gamePk, fetch failure,
    postponed/suspended before the 1st, or simply no season-less date to
    group by) are left with both fields as None -- handled by imputation
    downstream like any other gap, not treated as "definitely scoreless."
    """
    current_year = datetime.now().year
    by_season = defaultdict(list)
    for g in games:
        season = None
        if g.get("date"):
            try:
                season = int(g["date"][:4])
            except ValueError:
                season = None
        by_season[season].append(g)

    for season, season_games in by_season.items():
        if season is None:
            for g in season_games:
                g["first_inning_runs_for"] = None
                g["first_inning_runs_against"] = None
            continue

        is_current_season = (season == current_year)
        cached = None if is_current_season else (_load_first_innings_cache(team_id, season) if use_cache else None)

        if cached is not None:
            if progress:
                print(f"      team {team_id} {season}: first-inning data loaded from cache ({len(cached)} games)")
            by_game_pk = cached
        else:
            by_game_pk = {}
            for g in season_games:
                gp = g.get("gamePk")
                if gp is None:
                    continue
                try:
                    linescore = mlb_api.get_inning_linescore(gp)
                    runs = mlb_api.first_inning_runs(linescore)
                except Exception:
                    runs = None
                if runs is not None:
                    by_game_pk[str(gp)] = {"home_runs": runs[0], "away_runs": runs[1]}
                time.sleep(rate_limit_sec)
            if by_game_pk and not is_current_season and use_cache:
                _save_first_innings_cache(team_id, season, by_game_pk)
            if progress:
                print(f"      team {team_id} {season}: first-inning data fetched "
                      f"for {len(by_game_pk)}/{len(season_games)} game(s)")

        for g in season_games:
            gp = g.get("gamePk")
            entry = by_game_pk.get(str(gp)) if gp is not None else None
            if entry is None:
                g["first_inning_runs_for"] = None
                g["first_inning_runs_against"] = None
                continue
            home_runs, away_runs = entry["home_runs"], entry["away_runs"]
            own, opp = (home_runs, away_runs) if g.get("is_home") else (away_runs, home_runs)
            g["first_inning_runs_for"] = own
            g["first_inning_runs_against"] = opp

    return games


def first_inning_rates(games, as_of_date=None):
    """
    Covers 'Team first inning scoring rate' and its defensive mirror
    (first-inning runs-ALLOWED rate) for the NRFI predictor. Requires
    games already enriched by attach_first_inning_data -- games missing
    that enrichment (never attached, or this specific game's fetch failed/
    degraded to None) are excluded from the rate entirely rather than
    counted as scoreless, so a partial enrichment gap can't silently bias
    the rate toward "no runs."

    Point-in-time via the same _filter_before every other aggregation in
    this module uses -- pass as_of_date to only see games strictly before
    the game you're building a feature for.

    Returns {"games": n, "scored_pct": ..., "allowed_pct": ...}; both
    percentages None if there's no usable enriched data yet.
    """
    prior = _filter_before(games, as_of_date)
    usable = [g for g in prior if g.get("first_inning_runs_for") is not None
              and g.get("first_inning_runs_against") is not None]
    n = len(usable)
    if n == 0:
        return {"games": 0, "scored_pct": None, "allowed_pct": None}
    scored = sum(1 for g in usable if g["first_inning_runs_for"] > 0)
    allowed = sum(1 for g in usable if g["first_inning_runs_against"] > 0)
    return {
        "games": n,
        "scored_pct": round(scored / n, 3),
        "allowed_pct": round(allowed / n, 3),
    }


# ---------------------------------------------------------------------------
# Aggregation over game history (point-in-time correct via as_of_date)
# ---------------------------------------------------------------------------

def _filter_before(games, as_of_date):
    """Games strictly before as_of_date (a 'YYYY-MM-DD' string). This is
    the point-in-time guard: pass the date of the game you're building
    features FOR, and you'll only ever see data that would genuinely have
    been available beforehand -- required for honest backtesting."""
    if as_of_date is None:
        return list(games)
    return [g for g in games if g.get("date") and g["date"] < as_of_date]


def _runs_stats(games):
    """
    Runs-based rate stats for a set of games -- the team-level analogue of
    analysis.py's compute_hitting_rate_stats/compute_pitching_rate_stats,
    but built from final scores rather than counting stats (team_stats only
    exposes season aggregates, not per-game granularity, so recent-form and
    situational splits have to come from our own collected game history
    instead). Covers BOTH the offense and defense feature categories at
    once -- runs_for_avg is the offense number, runs_against_avg is the
    defense number, for the same set of games.
    """
    n = len(games)
    if n == 0:
        return {"games": 0, "runs_for_avg": None, "runs_against_avg": None, "run_diff_avg": None,
                "win_pct": None, "pythag_win_pct": None, "confidence": "low"}
    runs_for = sum(g["runs_for"] for g in games)
    runs_against = sum(g["runs_against"] for g in games)
    wins = sum(1 for g in games if g["runs_for"] > g["runs_against"])
    return {
        "games": n,
        "runs_for_avg": round(runs_for / n, 2),
        "runs_against_avg": round(runs_against / n, 2),
        "run_diff_avg": round((runs_for - runs_against) / n, 2),
        "win_pct": round(wins / n, 3),
        "pythag_win_pct": analysis.pythagorean_win_pct(runs_for, runs_against),
        "confidence": "low" if n < MIN_SAMPLE_FOR_CONFIDENCE else "normal",
    }


def recent_form(games, as_of_date=None, last_n=15):
    """Last N games' runs-based stats, as of a given date. Covers: 'Recent
    team performance' (win%, run differential, Pythagorean) AND the
    recent-form half of 'Team offensive/defensive statistics'."""
    prior = _filter_before(games, as_of_date)
    prior.sort(key=lambda g: g["date"] or "")
    return _runs_stats(prior[-last_n:])


def season_form(games, season, as_of_date=None):
    """This season's runs-based stats to date -- the game-history-based,
    point-in-time-correct counterpart to season_rate_stats() below (which
    gives OPS/ERA instead of runs, but can't be date-filtered)."""
    prior = _filter_before(games, as_of_date)
    this_season = [g for g in prior if g.get("date", "").startswith(str(season))]
    return _runs_stats(this_season)


def home_road_splits(games, as_of_date=None):
    """Covers 'Home/away splits' -- team-specific home and road performance,
    not a single generic home-field-advantage constant."""
    prior = _filter_before(games, as_of_date)
    home = [g for g in prior if g["is_home"]]
    road = [g for g in prior if not g["is_home"]]
    return {"home": _runs_stats(home), "road": _runs_stats(road)}


def rest_info(games, as_of_date):
    """
    Covers 'Rest days' for a game NOT yet in the history (e.g. today's
    slate): finds the most recent completed game strictly before as_of_date
    and reports days of rest since then, plus whether the prior game was a
    night game (for the day-game-after-night-game flag).

    For a HISTORICAL game already in the collected history, rest_days and
    day_game_after_night are already computed per-game by enrich_team_season
    (comparing each game to its immediate predecessor) -- this function is
    specifically for computing the same thing for a game that hasn't
    happened yet.
    """
    prior = _filter_before(games, as_of_date)
    if not prior:
        return {"rest_days": None, "day_game_after_night": None}
    prior.sort(key=lambda g: g["date"] or "")
    last = prior[-1]
    rest_days = _days_between(last["date"], as_of_date)
    return {"rest_days": rest_days, "last_game_was_night": last.get("day_night") == "night"}


def compute_park_factors(all_team_histories, as_of_date=None):
    """
    Covers 'Ballpark factors' (run factor): average total runs per game at
    each venue, relative to the league average, computed from OUR OWN
    collected team-history data rather than an external park-factors
    dataset. >1.0 = hitter-friendly, <1.0 = pitcher-friendly.

    all_team_histories: {team_id: [game dict, ...], ...}. Every completed
    game appears TWICE in this structure (once in each participating team's
    own history). That's fine for this computation specifically: total runs
    for a given game is identical from both teams' perspectives, so the
    per-venue average is unaffected by the double-count -- each game just
    contributes to it twice instead of once, same result either way.

    as_of_date: same point-in-time convention as _filter_before elsewhere
    in this module -- only games strictly before this date contribute.
    None (default) uses every collected game, which is the correct choice
    for a live "today" prediction (every game we've fetched already
    happened, so there's nothing to leak). For HISTORICAL training rows,
    the caller MUST pass a cutoff: backtest.py computes this once per
    season (as_of_date=f"{season}-01-01", so a season's park factors are
    built only from strictly earlier seasons already in the corpus)
    rather than once globally across every season being trained on --
    the previous behavior, which let an early game's park factor reflect
    runs data from seasons that, at the time that game was actually
    played, hadn't happened yet. A season with no earlier data collected
    (the corpus's own first season) comes back as an empty dict here, so
    every venue falls back to the caller's league-neutral default (1.0),
    same graceful-imputation convention as every other feature here.

    Small samples are shrunk toward 1.0 (league-neutral) proportionally to
    how few games we've seen at that venue, rather than trusted at face
    value -- same confidence-scaling philosophy matchup.py already uses for
    player-level splits, applied here with a higher bar (3x the usual
    MIN_SAMPLE_FOR_CONFIDENCE) since a park factor is meant to be a stable
    long-run property, not a hot-streak number.
    """
    venue_totals = defaultdict(list)
    for games in all_team_histories.values():
        for g in _filter_before(games, as_of_date):
            if g.get("venue_id") is not None and g.get("runs_for") is not None and g.get("runs_against") is not None:
                venue_totals[g["venue_id"]].append(g["runs_for"] + g["runs_against"])

    all_totals = [t for totals in venue_totals.values() for t in totals]
    if not all_totals:
        return {}
    league_avg = sum(all_totals) / len(all_totals)
    if not league_avg:
        return {}

    threshold = MIN_SAMPLE_FOR_CONFIDENCE * 3
    factors = {}
    for venue_id, totals in venue_totals.items():
        n = len(totals)
        venue_avg = sum(totals) / n
        raw_factor = venue_avg / league_avg
        weight = min(n / threshold, 1.0)
        shrunk_factor = 1.0 + (raw_factor - 1.0) * weight
        factors[venue_id] = {"factor": round(shrunk_factor, 3), "raw_factor": round(raw_factor, 3), "games": n}
    return factors


# ---------------------------------------------------------------------------
# Season-aggregate pass-throughs (see module docstring for the
# no-date-cutoff caveat that applies to all of these)
# ---------------------------------------------------------------------------

def season_rate_stats(team_id, season, group="hitting"):
    """Covers the season-OPS half of 'Team offensive statistics' (group=
    'hitting') and season ERA/WHIP context for pitching (group='pitching').
    Raw MLB values (often strings, e.g. '.745') -- read as-is here; casting
    to float is a model-layer concern, not a collection-layer one."""
    return mlb_api.get_team_stats(team_id, season, group=group)


def fielding_profile(team_id, season):
    """Covers 'Team defensive statistics' -- fielding%/errors, the honest
    free equivalent of advanced defensive metrics (DRS/UZR/OAA), which
    aren't available via this free API."""
    return mlb_api.get_team_stats(team_id, season, group="fielding")


def handedness_splits(team_id, season, group="hitting"):
    """Covers the vs-LHP/vs-RHP part of 'Team offensive statistics'. See
    mlb_api.get_team_hand_splits for the season-only caveat and the
    runtime sitCode-discovery approach (no hardcoded magic code string)."""
    return mlb_api.get_team_hand_splits(team_id, season, group=group)


def injury_count(team_id, date=None):
    """Covers 'Injuries' -- a blunt IL-count signal. See
    mlb_api.count_players_on_il for exactly what this does and doesn't
    capture (no per-player quality weighting, no return-date awareness)."""
    return mlb_api.count_players_on_il(team_id, date=date)


# ---------------------------------------------------------------------------
# Bullpen strength (pure arithmetic -- no fetching, so it doesn't tie this
# module to career.py; the caller supplies both stat dicts, which it
# already has from team.py and career.py+analysis.py respectively)
# ---------------------------------------------------------------------------

def bullpen_era_proxy(team_pitching_totals, starter_totals):
    """
    Covers 'Bullpen strength'. The MLB Stats API has no clean bullpen-only
    split at the team level, so this computes 'team staff minus this
    starter' ERA as a free, honest proxy: subtract the specific starter's
    own ER/IP from the team's season pitching totals and recompute ERA on
    the remainder. For a single game, "everyone but today's starter" is
    effectively the bullpen.

    team_pitching_totals: raw dict from season_rate_stats(group='pitching')
    starter_totals: dict from analysis.compute_pitching_rate_stats() for
                     this starter's OWN starts (already point-in-time
                     filtered by the caller, via career.py's game log)

    Returns None if there isn't enough non-starter innings to compute a
    meaningful rate (e.g. very early season) rather than a misleading
    number from a tiny/negative denominator.
    """
    try:
        team_er = float(team_pitching_totals.get("earnedRuns", 0) or 0)
        team_ip = analysis.parse_innings_pitched(team_pitching_totals.get("inningsPitched", "0.0"))
    except (TypeError, ValueError):
        return None
    if not team_ip:
        return None

    starter_er = starter_totals.get("ER", 0) or 0
    starter_ip = starter_totals.get("IP", 0) or 0

    bullpen_ip = team_ip - starter_ip
    bullpen_er = team_er - starter_er
    if bullpen_ip <= 0:
        return None
    return round(bullpen_er * 9 / bullpen_ip, 2)


def bullpen_recent_workload(games, as_of_date, starter_ip_by_game_pk, last_n=5):
    """
    Covers the 'recent bullpen workload (fatigue proxy)' feature: for each
    of the team's last N games before as_of_date, bullpen innings that day
    ~= total game innings pitched by the team minus that day's own
    starter's IP. Summed across the window, this is a real fatigue signal --
    directly closes the "bullpen fatigue" gap the original README flagged
    as an unaddressed limitation.

    starter_ip_by_game_pk: {gamePk: innings_pitched_float}, supplied by the
    caller (who already has each game's own starter's box-score IP from
    career.py) -- kept as a plain-dict input so this function has no
    fetching or career.py dependency of its own, same pattern as
    bullpen_era_proxy above.

    A game's own total innings pitched by the TEAM is approximated as 9
    innings per completed regulation game (extra innings/shortened games
    introduce some noise here, which is an acceptable simplification for a
    fatigue proxy -- exact per-game team innings would need boxscore data).
    """
    prior = _filter_before(games, as_of_date)
    prior.sort(key=lambda g: g["date"] or "")
    window = prior[-last_n:]
    if not window:
        return None

    total_bullpen_ip = 0.0
    counted = 0
    for g in window:
        starter_ip = starter_ip_by_game_pk.get(g.get("gamePk"))
        if starter_ip is None:
            continue
        total_bullpen_ip += max(9.0 - starter_ip, 0.0)
        counted += 1

    if counted == 0:
        return None
    return round(total_bullpen_ip, 1)
