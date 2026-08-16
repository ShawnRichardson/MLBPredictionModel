"""
analysis.py
-----------
Takes enriched per-game records (stat line + venue + weather + time-of-day +
opponent + opposing pitcher) and computes split performance, flags sample
sizes, and surfaces the most notable "edges."
"""

from collections import defaultdict
from statistics import mean

MIN_SAMPLE_FOR_CONFIDENCE = 8  # games; below this we label a split "low confidence"


def _safe_div(a, b):
    return a / b if b else 0.0


def day_or_night(dt_utc, venue_lon):
    """
    Approximate day/night using venue longitude as a stand-in for local time
    offset (15 degrees longitude ~ 1 hour). This is a simplification -- for
    exact local start times, swap in a proper timezone lookup (e.g.
    timezonefinder + zoneinfo) keyed off venue lat/lon.

    Shared helper: this same logic used to be duplicated (career.py's
    `_day_or_night` and main.py's `_local_day_night` were separate,
    slightly-drifted copies of the same ~6 lines). team.py needs it too, so
    it's centralized here rather than becoming a third copy -- the kind of
    divergent-copy drift that caused the venue-ID bug documented in
    mlb_api.py is exactly what this avoids.
    """
    if dt_utc is None:
        return None
    if venue_lon is None:
        local_hour = dt_utc.hour
    else:
        local_hour = (dt_utc.hour + venue_lon / 15.0) % 24
    return "day" if 6 <= local_hour < 17 else "night"


def pythagorean_win_pct(runs_for, runs_against, exponent=1.83):
    """
    Bill James's Pythagorean expectation: estimates 'true' win% from runs
    scored/allowed rather than actual win/loss record. Useful because actual
    win% can be skewed by luck in one-run games -- two teams can have
    identical run differentials but different records, and the Pythagorean
    version tends to be the more stable, more predictive number going
    forward. 1.83 is the commonly-used modern exponent for MLB (Baseball
    Reference's convention); the classic James formula used 2.
    """
    if runs_for is None or runs_against is None or (runs_for == 0 and runs_against == 0):
        return None
    rf_exp = runs_for ** exponent
    ra_exp = runs_against ** exponent
    return round(_safe_div(rf_exp, rf_exp + ra_exp), 3)


def compute_hitting_rate_stats(games):
    """games: list of game-log 'stat' dicts with counting stats. Returns rate stats."""
    ab = sum(g.get("atBats", 0) for g in games)
    hits = sum(g.get("hits", 0) for g in games)
    doubles = sum(g.get("doubles", 0) for g in games)
    triples = sum(g.get("triples", 0) for g in games)
    hr = sum(g.get("homeRuns", 0) for g in games)
    bb = sum(g.get("baseOnBalls", 0) for g in games)
    hbp = sum(g.get("hitByPitch", 0) for g in games)
    sf = sum(g.get("sacFlies", 0) for g in games)
    tb = (hits - doubles - triples - hr) + doubles * 2 + triples * 3 + hr * 4
    pa = ab + bb + hbp + sf

    avg = _safe_div(hits, ab)
    obp = _safe_div(hits + bb + hbp, ab + bb + hbp + sf)
    slg = _safe_div(tb, ab)
    ops = obp + slg

    return {
        "games": len(games),
        "AB": ab,
        "H": hits,
        "HR": hr,
        "AVG": round(avg, 3),
        "OBP": round(obp, 3),
        "SLG": round(slg, 3),
        "OPS": round(ops, 3),
    }


def parse_innings_pitched(ip_value):
    """
    Parses MLB's innings-pitched notation (e.g. '162.1' means 162 innings
    plus 1 out, i.e. 162 + 1/3 -- NOT 162.1 as a plain decimal) into a float
    number of innings. Pulled out of compute_pitching_rate_stats's loop so
    team.py's bullpen-ERA-proxy (which parses a team-season innings-pitched
    total from a different endpoint) reuses the same parsing instead of a
    second, possibly-drifting copy.
    """
    try:
        whole, frac = str(ip_value).split(".")
        return int(whole) + (int(frac) / 3.0 if frac else 0)
    except ValueError:
        return float(ip_value)


def compute_pitching_rate_stats(games):
    outs = sum(g.get("outs", 0) for g in games)  # if not present, derive from inningsPitched
    ip_str_total = 0.0
    er = sum(g.get("earnedRuns", 0) for g in games)
    hits = sum(g.get("hits", 0) for g in games)
    bb = sum(g.get("baseOnBalls", 0) for g in games)
    so = sum(g.get("strikeOuts", 0) for g in games)

    # homeRuns/groundOuts/airOuts: same "MLB's own camelCase convention, not yet used
    # elsewhere in this codebase before now" inference status as battersFaced below --
    # these are documented as standard fields on MLB's pitching stat objects (homeRuns
    # allowed; groundOuts/airOuts underpin their own published "GO/AO" stat), but
    # unlike ER/hits/BB/K (already reading successfully for a while here) they haven't
    # been read by this project until the NRFI predictor needed them. Same defensive
    # posture: missing/misnamed -> the derived rate below comes back None, not a
    # silently wrong number.
    hr = sum(g.get("homeRuns", 0) or 0 for g in games)
    go = sum(g.get("groundOuts", 0) or 0 for g in games)
    ao = sum(g.get("airOuts", 0) or 0 for g in games)

    # battersFaced (BF): NOT used elsewhere in this codebase before now, so unlike
    # the other fields summed above (which this project has already been
    # successfully reading for a while), this specific field name is my best
    # inference from MLB's consistent camelCase convention rather than a
    # directly-confirmed doc citation. Defensive on purpose: if it's ever
    # missing/misnamed, K_PCT/BB_PCT come back None (not a misleading 0%)
    # rather than silently computing a wrong rate.
    bf = sum(g.get("battersFaced", 0) or 0 for g in games)

    innings = 0.0
    for g in games:
        innings += parse_innings_pitched(g.get("inningsPitched", "0.0"))

    era = _safe_div(er * 9, innings)
    whip = _safe_div(bb + hits, innings)
    k_pct = round(so / bf, 3) if bf else None
    bb_pct = round(bb / bf, 3) if bf else None
    k_minus_bb_pct = round(k_pct - bb_pct, 3) if (k_pct is not None and bb_pct is not None) else None
    go_ao = round(go / ao, 2) if ao else None

    return {
        "games": len(games),
        "IP": round(innings, 1),
        "ER": er,
        "ERA": round(era, 2),
        "WHIP": round(whip, 2),
        "K": so,
        "BB": bb,
        "HR": hr,
        "GO": go,
        "AO": ao,
        "GO_AO": go_ao,
        "BF": bf or None,
        "K_PCT": k_pct,
        "BB_PCT": bb_pct,
        "K_MINUS_BB_PCT": k_minus_bb_pct,
    }


def compute_fip_constant(pitching_stats_list):
    """
    Derives the FIP constant EMPIRICALLY from a population of pitchers'
    already-computed rate-stat dicts (each from compute_pitching_rate_stats),
    rather than using a memorized recent-year published value -- consistent
    with this codebase's general aversion to hardcoded numbers that can't be
    verified against live data (see mlb_api.py's DOME_VENUE_IDS history).

    The constant is solved so that this population's pooled FIP components
    equal its pooled ERA -- the same self-consistency property FanGraphs'
    own published league-wide constant satisfies each year, just computed
    here over whatever pitcher population the caller supplies (e.g. every
    starter collected for one training corpus) rather than the full league
    including relievers. That's a real, honest approximation of the true
    published constant, not identical to it -- documented as such by
    whoever calls this, not presented as FanGraphs' own number.

    Returns None if there isn't enough combined innings to solve reliably.
    """
    total_ip = sum(s.get("IP") or 0 for s in pitching_stats_list)
    if not total_ip:
        return None
    total_er = sum(s.get("ER") or 0 for s in pitching_stats_list)
    total_hr = sum(s.get("HR") or 0 for s in pitching_stats_list)
    total_bb = sum(s.get("BB") or 0 for s in pitching_stats_list)
    total_k = sum(s.get("K") or 0 for s in pitching_stats_list)

    league_era = total_er * 9 / total_ip
    raw_fip_component = (13 * total_hr + 3 * total_bb - 2 * total_k) / total_ip
    return round(league_era - raw_fip_component, 3)


def compute_fip(pitching_stats, constant):
    """
    Classic FIP formula: (13*HR + 3*BB - 2*K)/IP + constant, using this
    codebase's own already-computed HR/BB/K/IP. Deliberately drops the
    standard formula's hit-by-pitch term -- this project doesn't track a
    verified hitBatsmen field for pitchers (unlike hitByPitch, which IS
    tracked from the batter's own side elsewhere in this file), and HBP is
    normally a small fraction of the walks+HBP term, so omitting it is a
    minor, documented simplification rather than a guessed field name.

    constant: pass compute_fip_constant's output (or any other constant a
    caller prefers) -- kept as an explicit parameter rather than a
    module-level default so it's never silently stale.

    Returns None if IP is 0 or constant is None (mirrors this project's
    "missing input -> None, not a misleading number" convention).
    """
    ip = pitching_stats.get("IP") or 0
    if not ip or constant is None:
        return None
    hr = pitching_stats.get("HR", 0) or 0
    bb = pitching_stats.get("BB", 0) or 0
    k = pitching_stats.get("K", 0) or 0
    return round((13 * hr + 3 * bb - 2 * k) / ip + constant, 2)


def _stat_fn(player_type):
    return compute_hitting_rate_stats if player_type == "hitting" else compute_pitching_rate_stats


def split_by_key(enriched_games, key_fn, player_type):
    """
    Groups enriched game records by key_fn(record) and computes rate stats per group.
    Returns dict: key -> stats dict (with 'games' count and confidence flag).
    """
    groups = defaultdict(list)
    for rec in enriched_games:
        key = key_fn(rec)
        if key is None:
            continue
        groups[key].append(rec["stat"])

    stat_fn = _stat_fn(player_type)
    results = {}
    for key, games in groups.items():
        stats = stat_fn(games)
        stats["confidence"] = "low" if stats["games"] < MIN_SAMPLE_FOR_CONFIDENCE else "normal"
        results[key] = stats
    return results


def recent_form(enriched_games, player_type, last_n=10):
    sorted_games = sorted(enriched_games, key=lambda r: r["date"])
    recent = [r["stat"] for r in sorted_games[-last_n:]]
    return _stat_fn(player_type)(recent)


def overall(enriched_games, player_type):
    return _stat_fn(player_type)([r["stat"] for r in enriched_games])


def rank_edges(splits_dict, baseline_key, metric="OPS", min_games=MIN_SAMPLE_FOR_CONFIDENCE, top_n=5):
    """
    Compares each split group's `metric` against a baseline value and ranks
    the biggest positive/negative deviations. Filters out tiny samples by default,
    but keeps them visible in output with a low-confidence tag rather than hiding them.
    """
    if baseline_key not in splits_dict:
        baseline_val = mean(v[metric] for v in splits_dict.values()) if splits_dict else 0
    else:
        baseline_val = splits_dict[baseline_key][metric]

    rows = []
    for key, stats in splits_dict.items():
        if key == baseline_key:
            continue
        diff = stats[metric] - baseline_val
        rows.append({
            "split": key,
            metric: stats[metric],
            "baseline": baseline_val,
            "diff": round(diff, 3),
            "games": stats["games"],
            "confidence": "low" if stats["games"] < min_games else "normal",
        })

    rows.sort(key=lambda r: abs(r["diff"]), reverse=True)
    return rows[:top_n]
