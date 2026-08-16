"""
lineup.py
---------
Individual-batter lineup strength: given a confirmed (live) or historical
(box score) starting lineup, computes the aggregate hitting quality of the
batters who ACTUALLY played/are confirmed to play, and compares it to the
team's own established baseline OPS -- capturing whether today's specific
lineup is stronger or weaker than what the team typically runs out, rather
than assuming the team-aggregate stats (which reflect a "typical" lineup)
apply unchanged when a couple of regulars are resting or a callup is in.

TWO VERY DIFFERENT COST PROFILES -- read before wiring this in anywhere:
  - LIVE (predict.py): mlb_api.get_confirmed_lineup() reads lineup data
    already part of the SAME schedule call predict.py makes -- the only
    added cost is fetching each confirmed batter's own career (about 9 per
    team, same pattern as fetching a probable starter). Cheap, always on.
  - HISTORICAL (backtest.py, OPT-IN ONLY): a past game's ACTUAL lineup
    needs mlb_api.get_boxscore_lineup(), a PER-GAME fetch with no batched
    equivalent (unlike schedules/team stats, there's no "every team's
    lineups for a season in one call"). For a full-league, multi-season
    backtest that's thousands of extra calls. backtest.py's
    fetch_lineups parameter defaults to False for exactly this reason.
    Leaving it off means this feature is None/imputed for training rows
    (same "real for live prediction, not yet learned by the model"
    situation as odds_api.py's market_implied_home_prob) -- turning it on
    gives the model real signal to learn from, at real added runtime.
"""

import analysis
import career

MIN_LINEUP_SIZE_TO_TRUST = 7  # below this many identified batters, treat as "no usable lineup data"


def lineup_ops(player_ids, as_of_date, use_cache=True):
    """
    Equal-weighted average OPS across the given batters' own point-in-time
    career hitting stats (career.py, reused unchanged, player_type=
    'hitting'), filtered to games strictly before as_of_date.

    Equal weighting is a simplification, noted rather than hidden: a
    plate-appearance-weighted average would be more precise (a leadoff
    hitter's OPS should probably count for more than a backup catcher
    batting 9th), but per-batter PA isn't something this project collects
    at the individual-game level. Fine for a first version; a documented
    place to improve later.

    Returns None if fewer than MIN_LINEUP_SIZE_TO_TRUST batters have
    enough of their own history to compute a real OPS from (e.g. very
    early in a rookie-heavy lineup's collective careers).
    """
    obs = []
    for pid in player_ids:
        try:
            games = career.get_career_games(pid, player_type="hitting", fetch_weather=False,
                                             use_cache=use_cache, progress=False)
        except Exception:
            continue
        prior = [g for g in games if g.get("date") and g["date"] < as_of_date]
        if not prior:
            continue
        stats = analysis.compute_hitting_rate_stats([g["stat"] for g in prior])
        if stats["AB"] > 0:
            obs.append(stats["OPS"])

    if len(obs) < MIN_LINEUP_SIZE_TO_TRUST:
        return None
    return round(sum(obs) / len(obs), 3)


def lineup_strength_deviation(player_ids, as_of_date, team_baseline_ops, use_cache=True):
    """
    (confirmed/actual lineup's aggregate OPS) - (team's own baseline OPS,
    e.g. prior_season_ops). Positive: today's specific lineup is hitting
    better than the team's typical/expected level. Negative: weaker
    (regulars resting, a slump concentrated among today's starters,
    etc.). None if either side of the comparison isn't available --
    same graceful-imputation convention as every other feature here.
    """
    if team_baseline_ops is None:
        return None
    lop = lineup_ops(player_ids, as_of_date, use_cache=use_cache)
    if lop is None:
        return None
    return round(lop - team_baseline_ops, 3)


MIN_TOP_ORDER_BATTERS_TO_TRUST = 2  # below this many identified top-of-order batters (out of
                                     # the requested n), treat as "no usable data" -- scaled down
                                     # from MIN_LINEUP_SIZE_TO_TRUST since n itself is only 3 to
                                     # begin with, not a full 9-man lineup


def top_order_rate_stats(player_ids_in_order, as_of_date, n=3, use_cache=True):
    """
    Combined hitting rate stats (OBP, OPS, and the rest of
    analysis.compute_hitting_rate_stats' output) for the first `n` batters
    in player_ids_in_order, as of a point-in-time date -- built for the
    NRFI predictor's "top of the order" features (a team's 1st-inning
    scoring chances ride disproportionately on however many of the top 3
    spots bat in that half-inning).

    UNLIKE lineup_ops above (an equal-weighted AVERAGE of each batter's
    own OPS), this POOLS the batters' individual game-level counting
    stats together first and computes ONE aggregate rate from the pooled
    total -- genuinely plate-appearance-weighted, not equal-weighted.
    That's the more correct methodology for "these 3 hitters' combined
    on-base/production," and reusing analysis.compute_hitting_rate_stats
    directly on the pooled game list gets it for free rather than
    needing a separate weighted-average formula.

    player_ids_in_order: expected already sorted batting-order-first.
    mlb_api.get_boxscore_lineup's return is sorted this way; mlb_api.
    get_confirmed_lineup's return is assumed to already reflect the
    posted order, per that function's own documented uncertainty about
    its exact hydration shape -- if that assumption is ever wrong, this
    just quietly uses whichever 3 players happen to be first in the
    list, degrading to a less-precise-but-still-real subset rather than
    erroring.

    Returns None if fewer than MIN_TOP_ORDER_BATTERS_TO_TRUST of the
    requested n batters have any prior history to pool.
    """
    top_ids = player_ids_in_order[:n]
    pooled_games = []
    found = 0
    for pid in top_ids:
        try:
            games = career.get_career_games(pid, player_type="hitting", fetch_weather=False,
                                             use_cache=use_cache, progress=False)
        except Exception:
            continue
        prior = [g for g in games if g.get("date") and g["date"] < as_of_date]
        if not prior:
            continue
        found += 1
        pooled_games.extend(g["stat"] for g in prior)

    if found < MIN_TOP_ORDER_BATTERS_TO_TRUST:
        return None
    stats = analysis.compute_hitting_rate_stats(pooled_games)
    stats["batters_found"] = found
    return stats
