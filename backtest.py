"""
backtest.py
-----------
The orchestration layer: builds a real historical training corpus from
team.py + career.py + mlb_api.py, assembles it into model.py's
GameContext/TrainingRow shape, and drives training + evaluation.

This is where two things model.py's docstring explicitly delegates to "the
caller" actually get implemented:

1. Starter thin-sample fallback -- model.py's TeamGameFeatures.starter_era
   docstring says "already fallback-adjusted by the caller if thin sample."
   That's done here (_resolve_starter_rate): below MIN_STARTER_IP_FOR_OWN_STATS
   innings of the starter's own point-in-time history, fall back to the
   team's prior-season pitching as a proxy rather than trust a tiny sample
   (a scoreless first career start would otherwise read as a 0.00 ERA ace).

2. Bullpen strength, team-scoped and same-season. team.bullpen_era_proxy()
   needs team pitching totals and a starter's totals from the SAME scope
   (same team, same season) to be arithmetically coherent -- subtracting a
   starter's totals from a mismatched team/season would produce a nonsense
   number (or even negative bullpen innings). That requires knowing which
   team a pitcher's starts were WITH per game, which career.py didn't carry
   before this file needed it -- see career.py's team_id/game_pk fields
   (small additive change made alongside this file, tested for parity).

Both of these use the "always the prior COMPLETED season" rule established
in model.py's docstring: fixed historical fact, leak-free whether the game
being featurized is today's or ten years ago, one rule for both.
"""

import sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import mlb_api
import weather_api
import career
import team
import analysis
import model
import lineup

MIN_STARTER_IP_FOR_OWN_STATS = 15.0  # below this, fall back to team prior-season pitching as a proxy
BULLPEN_WORKLOAD_WINDOW = 5           # games
DEFAULT_MAX_WORKERS = 6               # matches this project's original --workers default


def _emit(progress, callback, message):
    """
    Reports a coarse-grained progress message either via callback (gui.py
    wires this to update an in-app log, since a desktop app has no visible
    terminal for print() to reach) or via print (plain CLI/script use), or
    does nothing if neither is set. Only the TOP-LEVEL orchestration
    functions in this file use this -- team.py's/career.py's own internal
    progress=True prints are intentionally left as-is and always suppressed
    here (progress=False passed down) rather than threaded through a
    callback too, since relaying every low-level "team X season Y: loaded
    from cache" line individually would be a firehose, not a useful log.
    """
    if callback:
        callback(message)
    elif progress:
        print(message)

# Per-process caches. These are all constant per (team, season) or per
# player, so without caching, a multi-season corpus would refetch the same
# team_stats/roster/handedness call for every single game that team played
# -- the same "batch it, don't refetch it" principle the whole project has
# used from mlb_api.py onward, just one more layer up.
_season_stat_cache = {}      # (team_id, season, group) -> team.season_rate_stats result
_fielding_cache = {}          # (team_id, season) -> team.fielding_profile result
_hand_split_cache = {}        # (team_id, season) -> team.handedness_splits result
_pitcher_hand_cache = {}      # starter_id -> 'L' / 'R' / None
_injury_count_cache = {}      # (team_id, iso_year_week) -> count. Coarser than the others on
                               # purpose: roster status genuinely changes within a season (unlike
                               # season-aggregate stats, which are exactly constant), so this isn't
                               # "the same value every time" -- it's a deliberate precision/speed
                               # tradeoff, bucketed by week rather than exact date.


def clear_caches():
    """Resets all per-process caches above. Useful between independent
    backtest runs in the same session (e.g. different season ranges) so
    stale entries from a prior run can't leak in."""
    _season_stat_cache.clear()
    _fielding_cache.clear()
    _hand_split_cache.clear()
    _pitcher_hand_cache.clear()
    _injury_count_cache.clear()


def _to_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _get_season_stat_cached(team_id, season, group):
    key = (team_id, season, group)
    if key not in _season_stat_cache:
        try:
            _season_stat_cache[key] = team.season_rate_stats(team_id, season, group=group)
        except Exception:
            _season_stat_cache[key] = {}
    return _season_stat_cache[key]


def _get_fielding_cached(team_id, season):
    key = (team_id, season)
    if key not in _fielding_cache:
        try:
            _fielding_cache[key] = team.fielding_profile(team_id, season)
        except Exception:
            _fielding_cache[key] = {}
    return _fielding_cache[key]


def _get_hand_split_cached(team_id, season):
    key = (team_id, season)
    if key not in _hand_split_cache:
        try:
            _hand_split_cache[key] = team.handedness_splits(team_id, season, group="hitting")
        except Exception:
            _hand_split_cache[key] = {"vs_lhp": None, "vs_rhp": None}
    return _hand_split_cache[key]


def _get_pitcher_hand_cached(pitcher_id):
    if pitcher_id is None:
        return None
    if pitcher_id not in _pitcher_hand_cache:
        try:
            _pitcher_hand_cache[pitcher_id] = mlb_api.get_player_hand(pitcher_id)
        except Exception:
            _pitcher_hand_cache[pitcher_id] = None
    return _pitcher_hand_cache[pitcher_id]


def _get_injury_count_cached(team_id, as_of_date):
    """
    Same team+roster-status lookup as mlb_api.count_players_on_il, but
    cached per (team, ISO week) instead of fetched fresh for every single
    game. Without this, a full-league multi-season backtest calls this
    ~14,500 times (2 per game, uncached) versus ~90-180 calls for
    everything else in this pipeline that IS cached per team+season --
    by far the largest single driver of a slow training run, larger than
    the missing concurrency this file also fixes. See
    build_team_game_features's fetch_injuries parameter for how to turn
    this off entirely during training instead (the default).
    """
    try:
        year, week, _ = datetime.strptime(as_of_date, "%Y-%m-%d").isocalendar()
    except (TypeError, ValueError):
        return None
    key = (team_id, year, week)
    if key not in _injury_count_cache:
        try:
            _injury_count_cache[key] = mlb_api.count_players_on_il(team_id, date=as_of_date)
        except Exception:
            _injury_count_cache[key] = None
    return _injury_count_cache[key]


def _resolve_hand_split_ops(team_id, prior_season, opposing_starter_id):
    """This team's prior-season OPS specifically against the hand of the
    pitcher they're actually facing today."""
    hand = _get_pitcher_hand_cached(opposing_starter_id)
    if hand not in ("L", "R"):
        return None
    splits = _get_hand_split_cached(team_id, prior_season)
    side = splits.get("vs_lhp" if hand == "L" else "vs_rhp") or {}
    return _to_float(side.get("ops"))


def _resolve_starter_rate(starter_id, as_of_date, starter_cache, team_prior_pitching):
    """
    Returns (era, whip, k_pct, bb_pct, ip_per_start). Uses the starter's own
    point-in-time career stats if there's enough of a sample; otherwise
    falls back to the team's prior-season overall pitching as a proxy.
    K%/BB%/IP-per-start have no team-level equivalent to fall back to, so
    they're simply None in the fallback case -- left for model.py's
    imputer to handle, same as any other gap.
    """
    games = starter_cache.get(starter_id) or []
    prior = [g for g in games if g.get("date") and g["date"] < as_of_date]
    stats = analysis.compute_pitching_rate_stats([g["stat"] for g in prior])

    if stats["IP"] >= MIN_STARTER_IP_FOR_OWN_STATS and stats["games"]:
        ip_per_start = round(stats["IP"] / stats["games"], 1)
        return stats["ERA"], stats["WHIP"], stats["K_PCT"], stats["BB_PCT"], ip_per_start

    fallback_era = _to_float((team_prior_pitching or {}).get("era"))
    fallback_whip = _to_float((team_prior_pitching or {}).get("whip"))
    return fallback_era, fallback_whip, None, None, None


def _resolve_bullpen_era_proxy(team_id, prior_season, starter_id, starter_cache, team_prior_pitching):
    """
    'Team staff minus starter' ERA, correctly scoped: the starter's totals
    used in the subtraction are filtered to games he started WITH THIS TEAM
    in THIS SAME prior season -- not his whole career, which could span
    other teams/seasons entirely and produce a nonsense subtraction. If he
    wasn't on this team last season (trade, rookie, international signee),
    this scoped filter comes back empty and team.bullpen_era_proxy degrades
    gracefully to the team's own unadjusted prior-season ERA -- a reasonable
    proxy when we can't isolate his specific contribution.
    """
    if not team_prior_pitching:
        return None
    games = starter_cache.get(starter_id) or []
    scoped = [
        g for g in games
        if g.get("team_id") == team_id and g.get("date", "").startswith(str(prior_season))
    ]
    starter_totals = analysis.compute_pitching_rate_stats([g["stat"] for g in scoped])
    return team.bullpen_era_proxy(team_prior_pitching, starter_totals)


def _resolve_bullpen_workload(team_history, as_of_date, starter_cache):
    """
    For the team's last BULLPEN_WORKLOAD_WINDOW games before as_of_date,
    looks up each game's OWN starter's innings pitched IN THAT SPECIFIC
    GAME (not his overall rate stats) by matching game_pk against that
    starter's cached career log. A different pitcher may have started each
    of those games, so this can touch several different starters' caches,
    not just today's probable starter.
    """
    prior = [g for g in team_history if g.get("date") and g["date"] < as_of_date]
    prior.sort(key=lambda g: g["date"])
    recent_games = prior[-BULLPEN_WORKLOAD_WINDOW:]
    if not recent_games:
        return None

    starter_ip_by_game_pk = {}
    for g in recent_games:
        sid, gp = g.get("own_starter_id"), g.get("gamePk")
        if sid is None or gp is None:
            continue
        for career_game in starter_cache.get(sid) or []:
            if career_game.get("game_pk") == gp:
                starter_ip_by_game_pk[gp] = analysis.parse_innings_pitched(
                    career_game["stat"].get("inningsPitched", "0.0")
                )
                break

    return team.bullpen_recent_workload(team_history, as_of_date, starter_ip_by_game_pk,
                                         last_n=BULLPEN_WORKLOAD_WINDOW)


def collect_starter_ids(team_histories):
    """All unique probable-starter IDs (own side only) across every team's
    collected history -- each gets fetched from career.py exactly once,
    however many times they actually started."""
    ids = set()
    for games in team_histories.values():
        for g in games:
            sid = g.get("own_starter_id")
            if sid is not None:
                ids.add(sid)
    return ids


def build_starter_cache(starter_ids, progress=False, progress_callback=None, max_workers=DEFAULT_MAX_WORKERS):
    """
    Fetches each unique starter's full career pitching log ONCE via
    career.py (unchanged, reused as-is). fetch_weather=False: we only need
    ERA/WHIP/K%/BB%/team_id/game_pk here, not this pitcher's own
    venue/weather splits, so skipping weather saves a large number of calls
    across a corpus with potentially hundreds of unique starters.

    Runs concurrently across starters (each one's career fetch is fully
    independent -- no shared state, and each writes its own uniquely-named
    disk cache file, so no locking is needed). This is usually the single
    biggest speed lever in this whole pipeline: a full-league, multi-season
    corpus can easily involve 150-250+ unique starters, each potentially
    needing a decade-spanning career pulled season by season.
    """
    ids = sorted(starter_ids)
    cache = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_sid = {
            executor.submit(career.get_career_games, sid, player_type="pitching",
                             fetch_weather=False, progress=False): sid
            for sid in ids
        }
        for future in as_completed(future_to_sid):
            sid = future_to_sid[future]
            completed += 1
            try:
                cache[sid] = future.result()
            except Exception as e:
                _emit(progress, progress_callback, f"      skipped starter {sid}: {e}")
                cache[sid] = []
            if completed % 10 == 0 or completed == len(ids):
                _emit(progress, progress_callback, f"  [{completed}/{len(ids)}] starter careers fetched")
    return cache


def build_team_histories(team_ids, seasons, use_cache=True, fetch_weather=True, progress=False,
                          progress_callback=None, max_workers=DEFAULT_MAX_WORKERS):
    """
    Runs concurrently across teams -- same reasoning as build_starter_cache
    above: each team's history fetch is fully independent, so there's
    nothing to lock.
    """
    team_ids = list(team_ids)
    histories = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_tid = {
            executor.submit(team.get_team_history, tid, seasons, use_cache=use_cache,
                             fetch_weather=fetch_weather, progress=False, team_label=str(tid)): tid
            for tid in team_ids
        }
        for future in as_completed(future_to_tid):
            tid = future_to_tid[future]
            completed += 1
            try:
                histories[tid] = future.result()
            except Exception as e:
                _emit(progress, progress_callback, f"      skipped team {tid}: {e}")
                histories[tid] = []
            _emit(progress, progress_callback, f"[{completed}/{len(team_ids)}] team {tid} done")
    return histories


def build_team_game_features(team_id, opposing_starter_id, team_history, as_of_date, season,
                               is_home_side, starter_id, starter_cache, fetch_injuries=True):
    """
    Public and reused by predict.py: nothing here is specific to historical
    games. as_of_date/season are plain parameters (today's date and current
    season work exactly the same as a historical game's), so the identical
    function builds a training row's features (backtest.py) and a live
    prediction's features (predict.py) -- one implementation, not two that
    could quietly drift apart. rest_days/is_day_after_night are NOT set
    here (see caller): a historical game already has them computed
    per-game by team.py's enrichment; a live "today" game doesn't have a
    game record yet to read them from, so the caller resolves them
    differently in each case and sets them on the returned object after.

    fetch_injuries defaults to True here (so predict.py's live behavior is
    unchanged) but backtest.py's own callers default it to False for
    training -- see _get_injury_count_cached's docstring for the real cost
    difference between "once per live prediction run" and "thousands of
    times across a historical corpus."
    """
    prior_season = season - 1

    recent = team.recent_form(team_history, as_of_date=as_of_date)
    season_form = team.season_form(team_history, season, as_of_date=as_of_date)
    splits = team.home_road_splits(team_history, as_of_date=as_of_date)
    situational = splits["home"] if is_home_side else splits["road"]

    prior_hitting = _get_season_stat_cached(team_id, prior_season, "hitting")
    prior_pitching = _get_season_stat_cached(team_id, prior_season, "pitching")
    prior_fielding = _get_fielding_cached(team_id, prior_season)

    starter_era, starter_whip, starter_k_pct, starter_bb_pct, starter_ip_per_start = _resolve_starter_rate(
        starter_id, as_of_date, starter_cache, prior_pitching
    )

    return model.TeamGameFeatures(
        recent_runs_for=recent.get("runs_for_avg"),
        recent_runs_against=recent.get("runs_against_avg"),
        season_runs_for=season_form.get("runs_for_avg"),
        season_runs_against=season_form.get("runs_against_avg"),
        home_or_road_runs_for=situational.get("runs_for_avg"),
        home_or_road_runs_against=situational.get("runs_against_avg"),
        pythag_win_pct=recent.get("pythag_win_pct"),
        prior_season_ops=_to_float(prior_hitting.get("ops")),
        prior_season_fielding_pct=_to_float(prior_fielding.get("fielding")),
        hand_split_ops=_resolve_hand_split_ops(team_id, prior_season, opposing_starter_id),
        starter_era=starter_era,
        starter_whip=starter_whip,
        starter_k_pct=starter_k_pct,
        starter_bb_pct=starter_bb_pct,
        starter_ip_per_start=starter_ip_per_start,
        bullpen_era_proxy=_resolve_bullpen_era_proxy(team_id, prior_season, starter_id, starter_cache, prior_pitching),
        bullpen_recent_workload=_resolve_bullpen_workload(team_history, as_of_date, starter_cache),
        rest_days=None,  # set by the caller from the game record directly -- see _build_training_row
        is_day_after_night=False,  # ditto
        injury_count=_get_injury_count_cached(team_id, as_of_date) if fetch_injuries else None,
    )


def _build_training_row(home_tid, away_tid, home_rec, away_rec, team_histories, starter_cache,
                         park_factors_by_season, fetch_lineups=False, fetch_injuries=False):
    game_date = home_rec["date"]
    season = int(game_date[:4])

    home_features = build_team_game_features(
        team_id=home_tid, opposing_starter_id=away_rec.get("own_starter_id"),
        team_history=team_histories[home_tid], as_of_date=game_date, season=season,
        is_home_side=True, starter_id=home_rec.get("own_starter_id"), starter_cache=starter_cache,
        fetch_injuries=fetch_injuries,
    )
    home_features.rest_days = home_rec.get("rest_days")
    home_features.is_day_after_night = bool(home_rec.get("day_game_after_night"))

    away_features = build_team_game_features(
        team_id=away_tid, opposing_starter_id=home_rec.get("own_starter_id"),
        team_history=team_histories[away_tid], as_of_date=game_date, season=season,
        is_home_side=False, starter_id=away_rec.get("own_starter_id"), starter_cache=starter_cache,
        fetch_injuries=fetch_injuries,
    )
    away_features.rest_days = away_rec.get("rest_days")
    away_features.is_day_after_night = bool(away_rec.get("day_game_after_night"))

    if fetch_lineups:
        # ONE boxscore fetch per game (not per side) -- lineup.py's docstring covers the real
        # per-game cost this adds; only reached when the caller explicitly opted in.
        try:
            boxscore = mlb_api.get_boxscore_lineup(home_rec.get("gamePk"))
        except Exception:
            boxscore = {"home": [], "away": []}
        if boxscore.get("home"):
            home_features.lineup_ops_deviation = lineup.lineup_strength_deviation(
                boxscore["home"], game_date, home_features.prior_season_ops
            )
        if boxscore.get("away"):
            away_features.lineup_ops_deviation = lineup.lineup_strength_deviation(
                boxscore["away"], game_date, away_features.prior_season_ops
            )

    weather = home_rec.get("weather") or {}
    # Point-in-time: this game's park factor comes from THIS SEASON's bucket, which
    # build_training_corpus computed using only strictly earlier seasons in the corpus
    # (see team.compute_park_factors's as_of_date parameter) -- never from this season
    # or a later one. A season with no earlier data (the corpus's own first season) has
    # an empty bucket, so every venue falls back to the same league-neutral 1.0 default
    # as before.
    season_park_factors = park_factors_by_season.get(season) or {}
    venue_factor = (season_park_factors.get(home_rec.get("venue_id")) or {}).get("factor", 1.0)

    context = model.GameContext(
        home=home_features, away=away_features,
        park_factor=venue_factor,
        temp_c=weather.get("temperature_c"),
        wind_kmh=weather.get("wind_speed_kmh"),
        humidity_pct=weather.get("humidity_pct"),
        is_rain=(weather.get("condition") == "rain"),
        is_night=(home_rec.get("day_night") == "night"),
        date=game_date, game_pk=home_rec.get("gamePk"),
        home_team_id=home_tid, away_team_id=away_tid,
    )

    return model.TrainingRow(
        context=context,
        home_win=1 if home_rec["runs_for"] > home_rec["runs_against"] else 0,
        run_diff=home_rec["runs_for"] - home_rec["runs_against"],
    )


def build_training_corpus(seasons, team_ids=None, use_cache=True, fetch_weather=True, fetch_lineups=False,
                           fetch_injuries=False, max_workers=DEFAULT_MAX_WORKERS,
                           progress=False, progress_callback=None):
    """
    Builds the full list of model.TrainingRow objects for the given seasons.
    team_ids=None means the whole league; pass an explicit list to narrow
    scope for testing (same philosophy as the original --teams CLI flag).

    fetch_lineups=True adds ONE extra API call PER GAME (mlb_api.
    get_boxscore_lineup, no batched equivalent exists) to populate the
    lineup_ops_deviation feature from real historical starting lineups
    instead of leaving it None/imputed. Real added cost -- for a
    full-league, multi-season run this can mean thousands of extra calls.
    Off by default for exactly that reason; see lineup.py's module
    docstring for the live-cheap/historical-expensive asymmetry this
    reflects.

    fetch_injuries=True adds TWO extra, UNCACHED API calls PER GAME (home
    + away injury_count) -- for a full-league, 3-season run that's roughly
    14,500 calls, versus ~360 for every OTHER team-level feature combined
    (which are cached per team+season, not per game). Off by default for
    exactly that reason -- injury_count was already the lowest-confidence
    feature in this project's own design ("a blunt instrument... low
    confidence relative to everything else"), so leaving it
    None/imputed during training trades a feature that was never expected
    to carry much weight for the single largest speed win available. When
    enabled, it's cached per team per ISO week rather than per exact date,
    the same tradeoff at a smaller scale.

    Park factors (context.park_factor on every row) are point-in-time by
    season -- see the comment just above the team.compute_park_factors
    call in this function's body. This matters for evaluation honesty the
    same way as_of_date filtering on every other feature does: skipping it
    would let an earlier row's park factor be built partly from run-scoring
    data at seasons that, as of that row's own game date, hadn't been
    played yet.

    max_workers: team-history and starter-career fetches (both fully
    independent per team/player) run concurrently via a thread pool --
    higher is faster but puts more load on the free public APIs; lower if
    you see connection errors. Matches this project's original --workers
    default of 6.
    """
    seasons = list(seasons)
    team_ids = list(team_ids) if team_ids is not None else [tid for tid, _ in mlb_api.get_all_team_ids()]

    _emit(progress, progress_callback,
          f"Building team histories: {len(team_ids)} teams x seasons {seasons} ({max_workers} concurrent)")
    team_histories = build_team_histories(team_ids, seasons, use_cache=use_cache, fetch_weather=fetch_weather,
                                           progress=progress, progress_callback=progress_callback,
                                           max_workers=max_workers)

    starter_ids = collect_starter_ids(team_histories)
    _emit(progress, progress_callback,
          f"\nFetching career stats for {len(starter_ids)} unique starters ({max_workers} concurrent)...")
    starter_cache = build_starter_cache(starter_ids, progress=progress, progress_callback=progress_callback,
                                         max_workers=max_workers)

    # Point-in-time park factors: computed ONCE PER SEASON present in this corpus, each
    # using only games from strictly earlier seasons in team_histories (as_of_date=
    # f"{season}-01-01" excludes every game from `season` itself, since regular-season
    # games never start before spring of their own year). Without this, a single global
    # team.compute_park_factors(team_histories) call -- the previous behavior -- let an
    # early-corpus game's park factor reflect runs data from seasons that, at the time
    # that game was actually played, hadn't happened yet. Cheap: this runs once per
    # season (a handful of calls), not once per row (thousands) -- same "compute once,
    # look up per row" pattern as _season_stat_cache and friends above.
    _emit(progress, progress_callback,
          "\nComputing point-in-time park factors (one pass per season, each using only "
          "strictly earlier seasons already collected in this corpus)...")
    seasons_present = sorted({
        int(g["date"][:4]) for games in team_histories.values() for g in games if g.get("date")
    })
    park_factors_by_season = {
        season: team.compute_park_factors(team_histories, as_of_date=f"{season}-01-01")
        for season in seasons_present
    }

    if fetch_lineups:
        _emit(progress, progress_callback,
              "\nfetch_lineups=True: fetching one boxscore per game for real lineup data -- "
              "adds real time, by design (see build_training_corpus's docstring)")
    if fetch_injuries:
        _emit(progress, progress_callback,
              "\nfetch_injuries=True: fetching real injury counts (week-cached, still ~2 calls/game/team) -- "
              "the single largest added cost available in this pipeline; off is the default for a reason")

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

            try:
                rows.append(_build_training_row(tid, away_tid, home_rec, away_rec,
                                                  team_histories, starter_cache, park_factors_by_season,
                                                  fetch_lineups=fetch_lineups, fetch_injuries=fetch_injuries))
            except Exception as e:
                skipped += 1
                _emit(progress, progress_callback, f"    skipped game {pk}: {e}")

    _emit(progress, progress_callback,
          f"\nBuilt {len(rows)} training rows ({skipped} games skipped: missing opponent data or errors).")
    return rows


def run_backtest(seasons, team_ids=None, test_size=0.2, random_state=None, use_cache=True,
                  fetch_weather=True, fetch_lineups=False, fetch_injuries=False,
                  max_workers=DEFAULT_MAX_WORKERS, progress=False, progress_callback=None, save_path=None):
    """
    End-to-end: build the historical corpus, train on a random split, report
    held-out evaluation, and save the trained model so a later "today's
    slate" prediction run doesn't need to retrain from scratch.

    fetch_lineups / fetch_injuries: see build_training_corpus's docstring --
    both off by default, real added cost when enabled. max_workers: see
    build_team_histories's docstring -- concurrent team/starter fetching,
    the default matches this project's original --workers value of 6.
    """
    rows = build_training_corpus(seasons, team_ids=team_ids, use_cache=use_cache, fetch_weather=fetch_weather,
                                  fetch_lineups=fetch_lineups, fetch_injuries=fetch_injuries,
                                  max_workers=max_workers, progress=progress, progress_callback=progress_callback)

    held_out_pct = int(test_size * 100)
    _emit(progress, progress_callback, f"\nTraining on {len(rows)} games ({held_out_pct}% randomly held out)...")
    trained, result = model.train_models(rows, test_size=test_size, random_state=random_state)

    _emit(progress, progress_callback, f"\nHeld-out test results ({result.n_test} games, never seen during training):")
    _emit(progress, progress_callback, f"  Moneyline accuracy: {result.accuracy}")
    _emit(progress, progress_callback,
          f"  Brier score: {result.brier_score}   Log loss: {result.log_loss}   AUC: {result.roc_auc}")
    _emit(progress, progress_callback, f"  Run-diff MAE: {result.mae_run_diff}   RMSE: {result.rmse_run_diff}")
    _emit(progress, progress_callback, f"  Run-line cover rate: {result.run_line_cover_rate}")
    _emit(progress, progress_callback, f"  Classifier/regressor agreement: {result.model_agreement_rate}")

    path = model.save_model(trained, save_path)
    _emit(progress, progress_callback, f"\nModel saved to {path}")

    return trained, result, rows


if __name__ == "__main__":
    # Simple command-line usage, same style as predict.py:
    #   python backtest.py                          -> whole league, last 3 seasons
    #   python backtest.py 5                         -> whole league, last 5 seasons
    #   python backtest.py 3 "Yankees,Red Sox"       -> narrow to specific teams, last 3 seasons
    #
    # NOTE on the Teams argument: this only produces training rows for games BETWEEN the
    # listed teams (see build_training_corpus's dedup logic) -- narrow to division-mates who
    # play each other often, not two arbitrary teams, or you'll get very few rows.
    seasons_back = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    current_year = datetime.now().year
    seasons = list(range(current_year - seasons_back + 1, current_year + 1))

    team_ids = None
    if len(sys.argv) > 2:
        team_ids = []
        for name in sys.argv[2].split(","):
            name = name.strip()
            if not name:
                continue
            tid, resolved_name = mlb_api.get_team_id(name)
            team_ids.append(tid)
            print(f"Resolved '{name}' -> {resolved_name} (id {tid})")

    print(f"\nTraining on seasons {seasons}"
          f"{' for ' + str(len(team_ids)) + ' team(s)' if team_ids else ' (whole league)'}...\n")
    run_backtest(seasons, team_ids=team_ids, progress=True)
