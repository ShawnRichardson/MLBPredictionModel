"""
main.py
-------
Scans today's ENTIRE MLB slate and ranks the best hitter and pitcher bets
based on how each player's full career performance has historically looked
under today's *specific* combination of venue, weather, day/night, opponent,
and (for hitters) opposing starting pitcher.

No player name required -- it evaluates every probable/likely starter
across every game today and ranks them.

Usage:
    python main.py                              # today's full slate, top 15 each side
    python main.py --date 2026-07-20             # a specific date
    python main.py --top 25                      # show more results
    python main.py --teams "Yankees,Dodgers"      # narrow the slate (much faster)
    python main.py --no-weather                  # skip weather lookups
    python main.py --no-cache                    # force a fresh career refetch
    python main.py --player "Aaron Judge"         # deep-dive a single player instead

NOTE on lineups: MLB typically posts confirmed starting lineups only a few
hours before first pitch. Earlier in the day, this tool falls back to each
team's active roster (position players only) as batter candidates -- so an
early-morning run may include bench players who don't actually start.
Re-run closer to game time for confirmed lineups.

NOTE on runtime: this fetches a FULL CAREER game log (every season since
debut) for every player evaluated, enriched with venue/weather context per
game. That's a lot of API calls the first time you analyze a given slate --
completed past seasons are cached to disk afterward, so subsequent runs
(e.g. running this daily) are much faster for players you've already seen.
Use --teams to narrow scope while testing.

ARCHITECTURE: analyze_today() does the data gathering + scoring and
returns plain (hitter_results, pitcher_results, display_date) data -- it
has no printing side effects of its own beyond progress narration (via
progress/progress_callback, same _emit convention as backtest.py/
predict.py, imported from backtest.py rather than reimplemented here).
print_report() is a separate, CLI-only formatting layer that turns that
returned data into the console report below; gui.py's "Player Props" tab
calls analyze_today() directly and formats the same data for its own
tables/detail panel instead (see gui.py's format_hitter_prop_row/
format_pitcher_prop_row/format_prop_detail_text) -- one source of truth
for the underlying data, two different presentations.
"""

import argparse
import sys
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import mlb_api
import weather_api
import career
import matchup
import analysis
from backtest import _emit  # same coarse-grained progress convention as backtest.py/predict.py

# Career fetches are I/O-bound (network calls), so running several players'
# fetches concurrently gives a large speedup without hammering the free
# public APIs too hard. 6 is a reasonable default -- raise it if you have
# your own rate-limit headroom, lower it if you see connection errors.
PARALLEL_WORKERS = 6


def _evaluate_player(task, fetch_weather, use_cache):
    """
    Runs in a worker thread: fetches one player's full career and scores it
    against the shared matchup context in `task`. Returns a result dict, or
    None if no career data could be found.
    """
    try:
        career_games = career.get_career_games(
            task["player_id"], player_type=task["kind"], fetch_weather=fetch_weather,
            use_cache=use_cache, progress=False, player_label=task["player_name"],
        )
    except Exception:
        return None
    if not career_games:
        return None

    profile = matchup.compute_matchup_profile(
        career_games, task["kind"],
        venue_id=task["venue_id"], weather_condition=task["weather_condition_today"],
        day_night=task["day_night_today"], opponent=task["opponent_name"],
        opposing_pitcher=task["opposing_pitcher"],
    )
    score = matchup.edge_score(profile, task["kind"])

    result = {
        "player": task["player_name"], "score": score, "profile": profile,
        "game": task["matchup_label"], "venue": task["venue_name"],
        "weather": task["weather_condition_today"],
        "career_games": profile["career_baseline"]["games"],
    }
    if task["kind"] == "hitting":
        result["opposing_pitcher"] = task["opposing_pitcher_display"]
    else:
        result["opponent"] = task["opponent_name"]
    return result


def get_batting_candidates(game, side, max_batters=9, progress_callback=None):
    """
    Returns [(player_id, full_name), ...] for the batting side ('home' or 'away').
    Prefers MLB's confirmed lineup; falls back to active roster (non-pitchers)
    if the lineup hasn't been posted yet.

    The messages below always fire -- unlike career.py's/team.py's low-level
    internal prints (deliberately suppressible via their own progress=False),
    this function has no off-switch of its own, because these are genuinely
    actionable (print_report explicitly tells the user to check the log for
    exactly these messages), not per-item noise. Routed through
    progress_callback when one is given (gui.py's Player Props tab), falling
    back to plain print() for CLI use -- same _emit convention as everywhere
    else progress is reported.
    """
    lineups = game.get("lineups", {})
    key = "homePlayers" if side == "home" else "awayPlayers"
    posted = lineups.get(key, [])
    if posted:
        return [(p["id"], p.get("fullName", p.get("name", "Unknown"))) for p in posted[:max_batters]]

    team_name = game["teams"][side]["team"].get("name", side)
    team_id = game["teams"][side]["team"]["id"]
    _emit(True, progress_callback, f"    no confirmed lineup yet for {team_name} -- falling back to active roster")
    try:
        roster = mlb_api.get_active_roster(team_id)
    except Exception as e:
        _emit(True, progress_callback, f"    roster fetch FAILED for {team_name}: {e}")
        return []

    if not roster:
        _emit(True, progress_callback, f"    roster fetch for {team_name} returned no players")
        return []

    candidates = [
        (p["person"]["id"], p["person"]["fullName"])
        for p in roster
        if p.get("position", {}).get("abbreviation") != "P"
    ]
    if not candidates:
        _emit(True, progress_callback, f"    {team_name} roster had {len(roster)} players but none were "
                                        f"non-pitchers -- check position data format")
    return candidates[:max_batters]


def analyze_today(date_str=None, fetch_weather=True, use_cache=True,
                   max_batters_per_team=9, top_n=15, team_filter=None, single_player=None,
                   progress=False, progress_callback=None):
    """
    Gathers today's slate, evaluates every batting/pitching candidate
    concurrently, and returns (hitter_results, pitcher_results,
    display_date) -- each results list sorted best-edge-first and already
    truncated to top_n.

    This function has no printing side effects beyond progress narration
    (progress=True prints directly; progress_callback routes through a
    caller-supplied function instead, same _emit convention as
    backtest.py/predict.py) -- it deliberately does NOT call
    print_report(). See this module's docstring for why: this is the
    reusable "gather + score" layer both this file's own __main__ block
    and gui.py's Player Props tab call directly.
    """
    games = mlb_api.get_todays_schedule(date_str)
    display_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if not games:
        _emit(progress, progress_callback, f"No games scheduled for {display_date}.")
        return [], [], display_date

    if team_filter:
        wanted = [t.strip().lower() for t in team_filter.split(",")]
        games = [
            g for g in games
            if any(w in g["teams"]["home"]["team"]["name"].lower() for w in wanted)
            or any(w in g["teams"]["away"]["team"]["name"].lower() for w in wanted)
        ]
        _emit(progress, progress_callback, f"Filtered to {len(games)} game(s) matching team filter: {team_filter}")

    if not games:
        _emit(progress, progress_callback, "No games left after team filter.")
        return [], [], display_date

    tasks = []  # each: dict with everything needed to fetch + score one player

    for gi, game in enumerate(games):
        home_team = game["teams"]["home"]["team"]
        away_team = game["teams"]["away"]["team"]
        matchup_label = f"{away_team.get('name')} @ {home_team.get('name')}"
        _emit(progress, progress_callback, f"\n[{gi+1}/{len(games)}] Gathering context for {matchup_label} ...")

        venue = game.get("venue", {})
        venue_id = venue.get("id")
        venue_name = venue.get("name")

        game_datetime_str = game.get("gameDate")
        dt_utc = mlb_api.parse_game_datetime(game_datetime_str) if game_datetime_str else None

        lat = lon = None
        if venue_id:
            try:
                lat, lon, _ = mlb_api.get_venue_coordinates(venue_id)
            except Exception:
                pass

        weather_today = None
        weather_skip_reason = None
        if not fetch_weather:
            weather_skip_reason = "weather disabled (--no-weather)"
        elif not venue_id:
            weather_skip_reason = "venue unknown for this game"
        elif mlb_api.is_dome_venue(venue_id):
            weather_skip_reason = "domed/retractable-roof venue"
        elif not (lat and lon):
            weather_skip_reason = "could not resolve venue coordinates"
        elif not dt_utc:
            weather_skip_reason = "could not parse game time"
        else:
            try:
                weather_today = weather_api.get_weather_forecast(
                    lat, lon, dt_utc.strftime("%Y-%m-%d"), dt_utc.hour
                )
                if weather_today is None:
                    weather_skip_reason = "forecast API returned no data for this date/hour"
            except Exception as e:
                weather_skip_reason = f"forecast lookup failed ({e})"

        if weather_skip_reason:
            _emit(progress, progress_callback, f"    weather: unavailable -- {weather_skip_reason}")

        weather_condition_today = weather_today["condition"] if weather_today else None
        day_night_today = analysis.day_or_night(dt_utc, lon)

        home_pitcher = game["teams"]["home"].get("probablePitcher")
        away_pitcher = game["teams"]["away"].get("probablePitcher")

        shared_context = dict(
            venue_id=venue_id, venue_name=venue_name,
            weather_condition_today=weather_condition_today, day_night_today=day_night_today,
            matchup_label=matchup_label,
        )

        batting_matchups = [
            ("home", away_team, away_pitcher),
            ("away", home_team, home_pitcher),
        ]

        for batting_side, opposing_team, opposing_pitcher_info in batting_matchups:
            opposing_pitcher_name = opposing_pitcher_info.get("fullName") if opposing_pitcher_info else None
            opposing_pitcher_display = opposing_pitcher_name or "TBD (not yet announced)"
            candidates = get_batting_candidates(game, batting_side, max_batters=max_batters_per_team,
                                                 progress_callback=progress_callback)

            if single_player:
                candidates = [c for c in candidates if single_player.lower() in c[1].lower()]

            for player_id, player_name in candidates:
                tasks.append(dict(
                    shared_context, kind="hitting", player_id=player_id, player_name=player_name,
                    opponent_name=opposing_team.get("name"), opposing_pitcher=opposing_pitcher_name,
                    opposing_pitcher_display=opposing_pitcher_display,
                ))

        for side, pitcher_info, opp_team in [("home", home_pitcher, away_team), ("away", away_pitcher, home_team)]:
            if not pitcher_info:
                continue
            player_id = pitcher_info.get("id")
            player_name = pitcher_info.get("fullName")
            if single_player and single_player.lower() not in player_name.lower():
                continue
            tasks.append(dict(
                shared_context, kind="pitching", player_id=player_id, player_name=player_name,
                opponent_name=opp_team.get("name"), opposing_pitcher=None,
                opposing_pitcher_display=None,
            ))

    _emit(progress, progress_callback,
          f"\nEvaluating {len(tasks)} players across {len(games)} game(s), "
          f"{PARALLEL_WORKERS} at a time (each fetches a full career -- this is the slow part)...")

    hitter_results = []
    pitcher_results = []

    with ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as executor:
        future_to_task = {executor.submit(_evaluate_player, t, fetch_weather, use_cache): t for t in tasks}
        done_count = 0
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            done_count += 1
            try:
                result = future.result()
            except Exception as e:
                _emit(progress, progress_callback,
                      f"  [{done_count}/{len(tasks)}] {task['player_name']} ({task['kind']}): FAILED ({e})")
                continue

            if result is None:
                _emit(progress, progress_callback,
                      f"  [{done_count}/{len(tasks)}] {task['player_name']} ({task['kind']}): no career data found")
                continue

            # Batched, not per-player (same "don't firehose the log" pattern as
            # backtest.build_starter_cache) -- the full per-player detail (edge score,
            # career games, etc.) is visible in the results themselves once this
            # returns, so the log only needs a periodic heartbeat here, not a
            # duplicate line for every single player.
            if done_count % 10 == 0 or done_count == len(tasks):
                _emit(progress, progress_callback, f"  [{done_count}/{len(tasks)}] players evaluated")

            if task["kind"] == "hitting":
                hitter_results.append(result)
            else:
                pitcher_results.append(result)

    hitter_results.sort(key=lambda r: r["score"], reverse=True)
    pitcher_results.sort(key=lambda r: r["score"], reverse=True)

    _emit(progress, progress_callback,
          f"\nDone: {len(hitter_results)} hitter(s), {len(pitcher_results)} pitcher(s) evaluated.")

    return hitter_results[:top_n], pitcher_results[:top_n], display_date


def print_report(hitters, pitchers, display_date):
    print("\n" + "=" * 90)
    print(f"TOP HITTER EDGES -- {display_date}")
    print("(career OPS in games matching today's venue/weather/day-night/opponent/pitcher, vs. career baseline)")
    print("=" * 90)
    if not hitters:
        print("No hitters were evaluated. Check the log above for 'roster fetch FAILED' or")
        print("'no confirmed lineup yet' messages -- this is a data-availability issue, not a")
        print("sign that no hitters looked good.")
    for r in hitters:
        base = r["profile"]["career_baseline"]
        print(f"{r['player']:<24} edge={r['score']:>7}  career_OPS={base['OPS']:<6} "
              f"({base['games']} career games)  |  {r['game']}")
        print(f"    vs {r['opposing_pitcher']}  @ {r['venue']}  weather={r['weather']}")
        for dim in ("opposing_pitcher", "opponent_team", "venue", "weather", "day_night"):
            if dim in r["profile"]:
                s = r["profile"][dim]
                if s["games"] == 0:
                    print(f"      {dim:<16} no prior history in this player's career")
                    continue
                tag = "" if s["confidence"] == "normal" else " [low sample]"
                print(f"      {dim:<16} n={s['games']:<3} OPS={s['OPS']:<6}{tag}")

    print("\n" + "=" * 90)
    print(f"TOP PITCHER EDGES -- {display_date}")
    print("(career ERA in games matching today's venue/weather/day-night/opponent, vs. career baseline)")
    print("=" * 90)
    for r in pitchers:
        base = r["profile"]["career_baseline"]
        print(f"{r['player']:<24} edge={r['score']:>7}  career_ERA={base['ERA']:<6} "
              f"({base['games']} career starts)  |  {r['game']}")
        print(f"    vs {r['opponent']}  @ {r['venue']}  weather={r['weather']}")
        for dim in ("opponent_team", "venue", "weather", "day_night"):
            if dim in r["profile"]:
                s = r["profile"][dim]
                if s["games"] == 0:
                    print(f"      {dim:<16} no prior history in this player's career")
                    continue
                tag = "" if s["confidence"] == "normal" else " [low sample]"
                print(f"      {dim:<16} n={s['games']:<3} ERA={s['ERA']:<6}{tag}")

    print("\nEdge score = weighted deviation from career baseline across matched dimensions,")
    print("confidence-scaled by sample size. Positive = today's context has historically")
    print("favored this player; negative = it has historically hurt them. Not a prediction --")
    print("weigh alongside odds, injuries, bullpen usage, and lineup news before betting.")


def main():
    global PARALLEL_WORKERS
    parser = argparse.ArgumentParser(description="Full-slate MLB matchup edge finder")
    parser.add_argument("--date", default=None, help="YYYY-MM-DD, defaults to today (UTC)")
    parser.add_argument("--top", type=int, default=15, help="How many top hitters/pitchers to show")
    parser.add_argument("--max-batters", type=int, default=9, help="Batters evaluated per team per game")
    parser.add_argument("--teams", default=None, help="Comma-separated team name filter, e.g. 'Yankees,Dodgers'")
    parser.add_argument("--no-weather", action="store_true", help="Skip weather lookups (faster)")
    parser.add_argument("--no-cache", action="store_true", help="Force refetch of career data instead of using disk cache")
    parser.add_argument("--player", default=None, help="Deep-dive a single player's name instead of the full slate")
    parser.add_argument("--workers", type=int, default=None,
                         help=f"Parallel career-fetch workers (default: {PARALLEL_WORKERS})")
    args = parser.parse_args()

    if args.workers:
        PARALLEL_WORKERS = args.workers

    try:
        hitters, pitchers, display_date = analyze_today(
            date_str=args.date,
            fetch_weather=not args.no_weather,
            use_cache=not args.no_cache,
            max_batters_per_team=args.max_batters,
            top_n=args.top,
            team_filter=args.teams,
            single_player=args.player,
            progress=True,
        )
        print_report(hitters, pitchers, display_date)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
