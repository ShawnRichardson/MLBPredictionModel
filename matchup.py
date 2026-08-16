"""
matchup.py
----------
Given a player's full career game log (from career.py) and today's specific
matchup context (venue, weather condition, day/night, opponent team,
opposing pitcher), this filters career history down to games that match
each of those conditions and scores whether today's context favors or
hurts the player relative to their own career baseline.
"""

import analysis

MIN_SAMPLE_FOR_CONFIDENCE = 8

# A dimension needs at least this many matching career games to count toward
# the edge score at all. Below this, a single extreme outlier start (e.g. one
# scoreless game at a park) can dominate the confidence-weighted average even
# at low weight -- so instead of just down-weighting tiny samples, we exclude
# them from scoring entirely. They still SHOW in the report (labeled
# [low sample]) so you can see the data point, it just can't move the score.
MIN_GAMES_TO_SCORE = 3

# Relative importance of each dimension when combining into one edge score.
# Opposing-pitcher and opponent-team history are weighted highest since
# they're the most specific and most predictive; weather/day-night are
# real but noisier signals with typically smaller samples.
DIMENSION_WEIGHTS = {
    "opposing_pitcher": 1.5,
    "opponent_team": 1.0,
    "venue": 0.8,
    "weather": 0.8,
    "day_night": 0.5,
}


def _filter(games, venue_id=None, weather_condition=None, day_night=None,
            opponent=None, opposing_pitcher=None):
    out = []
    for g in games:
        if venue_id is not None and g.get("venue_id") != venue_id:
            continue
        if weather_condition is not None:
            gw = g["weather"]["condition"] if g.get("weather") else None
            if gw != weather_condition:
                continue
        if day_night is not None and g.get("day_night") != day_night:
            continue
        if opponent is not None and g.get("opponent") != opponent:
            continue
        if opposing_pitcher is not None and g.get("opposing_pitcher") != opposing_pitcher:
            continue
        out.append(g)
    return out


def compute_matchup_profile(career_games, player_type, venue_id=None, weather_condition=None,
                             day_night=None, opponent=None, opposing_pitcher=None):
    """
    Returns the player's career baseline plus their historical rate stats
    specifically in games matching each of today's conditions (venue,
    weather, day/night, this opponent, this opposing pitcher).
    """
    stat_fn = analysis.compute_hitting_rate_stats if player_type == "hitting" else analysis.compute_pitching_rate_stats
    baseline = stat_fn([g["stat"] for g in career_games])
    baseline["confidence"] = "normal" if baseline["games"] >= MIN_SAMPLE_FOR_CONFIDENCE else "low"

    profile = {"career_baseline": baseline}

    dims = {
        "venue": dict(venue_id=venue_id),
        "weather": dict(weather_condition=weather_condition),
        "day_night": dict(day_night=day_night),
        "opponent_team": dict(opponent=opponent),
        "opposing_pitcher": dict(opposing_pitcher=opposing_pitcher),
    }

    for name, cond in dims.items():
        value = list(cond.values())[0]
        if value is None:
            continue
        matched = _filter(career_games, **cond)
        stats = stat_fn([g["stat"] for g in matched])
        stats["confidence"] = "normal" if stats["games"] >= MIN_SAMPLE_FOR_CONFIDENCE else "low"
        stats["matched_value"] = value
        profile[name] = stats

    return profile


def edge_score(profile, player_type):
    """
    Combines the per-dimension deviations from career baseline into a single
    score. Positive = today's specific context (venue/weather/opponent/
    pitcher) has historically favored this player; negative = it has hurt them.
    Each dimension is weighted by (a) how specific/predictive that dimension
    tends to be, and (b) a confidence multiplier based on sample size, so a
    2-game sample can't swing the score as much as a 40-game one.
    """
    metric = "OPS" if player_type == "hitting" else "ERA"
    baseline_val = profile["career_baseline"].get(metric)
    if not baseline_val:
        return 0.0

    score = 0.0
    for dim, weight in DIMENSION_WEIGHTS.items():
        stats = profile.get(dim)
        if not stats or stats["games"] < MIN_GAMES_TO_SCORE:
            continue
        confidence_mult = min(stats["games"] / MIN_SAMPLE_FOR_CONFIDENCE, 1.0)
        diff = stats[metric] - baseline_val
        if player_type == "pitching":
            diff = -diff  # a lower ERA than baseline is a positive edge
        score += diff * weight * confidence_mult

    return round(score, 3)


def overall_sample_size(profile):
    """Total games across all matched dimensions -- a rough confidence indicator for display."""
    return sum(
        profile[d]["games"] for d in DIMENSION_WEIGHTS if d in profile
    )
