"""
mlb_api.py
----------
Thin wrapper around the free, public MLB Stats API (statsapi.mlb.com).
No API key required. This is the same data source that powers MLB.com's
own stats pages, so it's reliable and comprehensive.

Docs (unofficial but well-documented by the community):
https://github.com/toddrob99/MLB-StatsAPI/wiki
"""

import requests
from datetime import datetime, timezone

BASE_URL = "https://statsapi.mlb.com/api/v1"
BASE_URL_V1_1 = "https://statsapi.mlb.com/api/v1.1"

# FALLBACK ONLY -- is_dome_venue() checks the live roofType from the MLB API
# first (via get_venue_info) and only falls back to this hardcoded list if
# that lookup fails. Kept as a safety net for old/inactive venues that may be
# missing fieldInfo, not as the primary source of truth.
DOME_VENUE_IDS = {
    12,   # Tropicana Field (Rays) -- note: Rays are playing 2026 home games at the open-air
          # George M. Steinbrenner Field while Tropicana's roof is repaired; per-game venue
          # lookups will correctly reflect that and NOT match this ID, so weather still works.
    14,   # Rogers Centre (Blue Jays) - retractable
    2392, # Daikin Park, formerly Minute Maid Park (Astros) - retractable
    15,   # Chase Field (Diamondbacks) - retractable
    32,   # American Family Field (Brewers) - retractable
    5325, # Globe Life Field (Rangers) - retractable, usually closed
    680,  # T-Mobile Park (Mariners) - retractable
    4169, # loanDepot park (Marlins) - retractable, usually closed
}
# Verified against a live fetch of https://statsapi.mlb.com/api/v1/teams?sportId=1 on 2026-07-17.
# The previous version of this list was written from memory and every ID was wrong -- e.g.
# 2681 (Citizens Bank Park, an OPEN-AIR park) was mislabeled as Chase Field, and 5
# (Progressive Field, also open-air) was mislabeled as T-Mobile Park. If MLB renovates/renames
# a venue, re-verify against the live API rather than editing this list from memory.


def _get(url, params=None):
    resp = requests.get(url, params=params or {}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def find_player_id(full_name, season=None):
    """Look up a player's MLB person ID by name."""
    data = _get(f"{BASE_URL}/people/search", {"names": full_name})
    people = data.get("people", [])
    if not people:
        # fallback to a slower but more permissive search
        data = _get(f"{BASE_URL}/sports/1/players", {"season": season or datetime.now().year})
        people = [p for p in data.get("people", []) if full_name.lower() in p.get("fullName", "").lower()]
    if not people:
        raise ValueError(f"No player found matching '{full_name}'")
    if len(people) > 1:
        # prefer active players
        active = [p for p in people if p.get("active")]
        if active:
            people = active
    return people[0]["id"], people[0].get("fullName", full_name)


def get_player_info(player_id):
    data = _get(f"{BASE_URL}/people/{player_id}")
    return data["people"][0]


def get_player_hand(player_id):
    """
    Returns 'L' or 'R' for a pitcher's throwing hand, or None if unavailable.
    Field confirmed via documentation: /people/{id} includes a 'pitchHand'
    object shaped like {'code': 'L'/'R', 'description': 'Left'/'Right'}
    (same pattern as the sibling 'batSide' field).
    """
    try:
        info = get_player_info(player_id)
    except Exception:
        return None
    return (info.get("pitchHand") or {}).get("code")


def get_team_id(team_name):
    data = _get(f"{BASE_URL}/teams", {"sportId": 1})
    for t in data.get("teams", []):
        if team_name.lower() in t.get("name", "").lower() or team_name.lower() == t.get("teamCode", "").lower():
            return t["id"], t["name"]
    raise ValueError(f"No team found matching '{team_name}'")


def get_game_log(player_id, season, group="hitting"):
    """
    Returns per-game stat lines for a player in a given season.
    group: 'hitting' or 'pitching'
    """
    data = _get(
        f"{BASE_URL}/people/{player_id}/stats",
        {"stats": "gameLog", "group": group, "season": season},
    )
    splits = []
    for stat_group in data.get("stats", []):
        splits.extend(stat_group.get("splits", []))
    return splits


def get_game_feed(game_pk):
    """Full game feed: includes venue, weather block (if reported), boxscore, probable pitchers."""
    return _get(f"{BASE_URL_V1_1}/game/{game_pk}/feed/live")


def get_schedule_game(game_pk):
    """Lighter-weight schedule-level info for a single game (venue, date/time, teams)."""
    data = _get(f"{BASE_URL}/schedule", {"gamePk": game_pk, "hydrate": "venue,weather,probablePitcher"})
    dates = data.get("dates", [])
    if not dates or not dates[0].get("games"):
        return None
    return dates[0]["games"][0]


def get_team_season_schedule(team_id, season):
    """
    Returns EVERY game (regular season) for one team in one season, in a
    SINGLE API call -- hydrated with venue, probable pitchers, AND linescore
    (final score for completed games). This is what makes both career
    enrichment and team-history enrichment tractable: instead of one
    schedule lookup per individual game, we fetch a team's whole season once
    and look games up from an in-memory dict.

    linescore was added here (on top of the original venue+probablePitcher
    hydration) so this same call can serve team.py's need for final scores,
    without a second API call per team-season. Existing callers that only
    read venue/probablePitcher fields are unaffected -- this just adds more
    data to each game dict, it doesn't change what's already there.
    """
    data = _get(
        f"{BASE_URL}/schedule",
        {
            "sportId": 1,
            "teamId": team_id,
            "season": season,
            "gameType": "R",
            "hydrate": "venue,probablePitcher,linescore",
        },
    )
    games = []
    for d in data.get("dates", []):
        games.extend(d.get("games", []))
    return games


def game_is_final(game):
    """True if a schedule game dict represents a completed game."""
    return game.get("status", {}).get("abstractGameState") == "Final"


def extract_final_score(game):
    """
    Returns (home_runs, away_runs) for a completed game, or None if the
    game isn't Final or the linescore is missing/incomplete (e.g.
    postponed/suspended games that never resumed).
    """
    if not game_is_final(game):
        return None
    linescore = game.get("linescore", {})
    teams = linescore.get("teams", {})
    home_runs = teams.get("home", {}).get("runs")
    away_runs = teams.get("away", {}).get("runs")
    if home_runs is None or away_runs is None:
        return None
    return home_runs, away_runs


def get_inning_linescore(game_pk):
    """
    Per-inning runs/hits for one game: {"innings": [{"num": 1, "home_runs":
    0, "away_runs": 1, "home_hits": 0, "away_hits": 2}, ...]}, or None if
    the fetch fails or the game has no linescore yet.

    Built for the NRFI predictor -- the schedule endpoint's own linescore
    hydration (what extract_final_score reads) is a FINAL-SCORE SUMMARY
    only (linescore.teams.{side}.runs); it does not carry a per-inning
    breakdown. That lives on this separate, dedicated endpoint
    (GET /game/{gamePk}/linescore), confirmed via the community-maintained
    API reference this project's docs link already points to (see this
    file's module docstring) -- same "verify the shape, don't assume it"
    standard as every other endpoint here.

    This is a PER-GAME fetch with NO BATCHED EQUIVALENT, same cost
    profile as get_boxscore_lineup -- see team.py's attach_first_inning_data
    (opt-in, off by default) before calling this across many historical
    games.
    """
    try:
        data = _get(f"{BASE_URL}/game/{game_pk}/linescore")
    except Exception:
        return None

    raw_innings = data.get("innings") or []
    if not raw_innings:
        return None

    innings = []
    for inn in raw_innings:
        home = inn.get("home", {}) or {}
        away = inn.get("away", {}) or {}
        innings.append({
            "num": inn.get("num"),
            "home_runs": home.get("runs"),
            "away_runs": away.get("runs"),
            "home_hits": home.get("hits"),
            "away_hits": away.get("hits"),
        })
    return {"innings": innings}


def first_inning_runs(linescore):
    """
    (home_1st_runs, away_1st_runs) from get_inning_linescore's output, or
    None if inning 1 isn't present or its run counts aren't populated yet
    (e.g. fetched mid-at-bat during the 1st itself -- shouldn't happen for
    completed historical games, but defensive regardless).
    """
    if not linescore:
        return None
    for inn in linescore.get("innings", []):
        if inn.get("num") == 1:
            hr, ar = inn.get("home_runs"), inn.get("away_runs")
            if hr is None or ar is None:
                return None
            return hr, ar
    return None


def get_todays_schedule(date_str=None):
    """
    Returns today's (or a given date's) full slate of games, hydrated with
    venue, probable pitchers, and confirmed lineups (lineups are only
    populated by MLB a few hours before first pitch -- earlier in the day
    this will come back empty and callers should fall back to active rosters).

    Hydrate includes both 'lineups' and 'lineup' (plural and singular) --
    different tools built against this API disagree on which is correct,
    and I couldn't find a single authoritative source confirming one over
    the other. Unrecognized hydrate keys are typically just ignored rather
    than causing an error, so including both is low-risk; see
    get_confirmed_lineup()'s docstring for more on this uncertainty.
    """
    date_str = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    data = _get(
        f"{BASE_URL}/schedule",
        {
            "sportId": 1,
            "date": date_str,
            "hydrate": "venue,probablePitcher,lineups,lineup,linescore",
        },
    )
    games = []
    for d in data.get("dates", []):
        games.extend(d.get("games", []))
    return games


def get_player_debut_year(player_id):
    """Returns the year of a player's MLB debut, used to bound career game-log fetches."""
    info = get_player_info(player_id)
    debut = info.get("mlbDebutDate")
    if debut:
        return int(debut[:4])
    return datetime.now().year


def get_confirmed_lineup(game, side):
    """
    Extracts confirmed starting-lineup player IDs for one side ('home' or
    'away') from a schedule game dict (get_todays_schedule already
    hydrates lineup data). Returns [] if lineups aren't posted yet (normal
    several hours before first pitch) or the expected structure isn't
    found -- callers should treat an empty list as "no lineup data yet,"
    not an error.

    LOWEST VERIFICATION CONFIDENCE IN THIS PROJECT: unlike every other new
    endpoint touched here, I could not find a direct, complete JSON
    example of this hydration's actual shape -- only a real, maintained
    scraper's use of 'homePlayers'/'awayPlayers' key names, which this is
    built around. If this comes back empty even close to first pitch on
    your first live run, this function is the first place to check --
    print(game.get('lineups')) on a raw schedule game and compare against
    what's assumed here.
    """
    lineups = game.get("lineups") or {}
    key = "homePlayers" if side == "home" else "awayPlayers"
    players = lineups.get(key) or []
    ids = []
    for p in players:
        if not isinstance(p, dict):
            continue
        pid = p.get("id") or (p.get("person") or {}).get("id")
        if pid:
            ids.append(pid)
    return ids


def get_boxscore_lineup(game_pk):
    """
    Historical starting lineup for a COMPLETED game: {'home': [player_ids],
    'away': [player_ids]}, restricted to players whose battingOrder ends
    in '00' -- MLB's own convention marking an ORIGINAL starter in that
    batting-order slot, as opposed to a later substitute (e.g. '100' =
    leadoff starter, '901' = a pinch-hitter who later batted 9th).

    SECOND-LOWEST VERIFICATION CONFIDENCE IN THIS PROJECT (after
    get_confirmed_lineup above): built against a real, published parser's
    confirmed field list (battingOrder; liveData.boxscore.teams.{side}.
    players, each with a nested 'person' object) rather than a directly
    fetched live example. Uses a 'fields' filter on the same feed/live
    endpoint get_game_feed wraps, to trim the response to just the
    boxscore instead of pulling the full play-by-play payload -- if the
    filter itself doesn't behave as expected, the parsing below should
    still work against whatever the full, unfiltered response contains,
    just at a heavier payload cost than intended.

    This is a PER-GAME fetch with no batched equivalent -- see
    backtest.py's fetch_lineups flag (opt-in, off by default) before
    calling this across many historical games.

    Returned lists are sorted by batting-order slot (leadoff first) --
    result['home'][:3] is "the top 3 batters in order", not an arbitrary
    subset. Added for the NRFI predictor's top-of-the-order features;
    harmless to existing callers, which only ever average the whole list.
    """
    fields = "liveData,boxscore,teams,players,person,id,fullName,battingOrder"
    try:
        data = _get(f"{BASE_URL_V1_1}/game/{game_pk}/feed/live", {"fields": fields})
    except Exception:
        return {"home": [], "away": []}

    result = {"home": [], "away": []}
    boxscore_teams = ((data.get("liveData", {}) or {}).get("boxscore", {}) or {}).get("teams", {}) or {}
    for side in ("home", "away"):
        players = (boxscore_teams.get(side, {}) or {}).get("players", {}) or {}
        slotted = []  # (slot_number, player_id), so the return can be sorted into batting order
        for p in players.values():
            batting_order = p.get("battingOrder")
            if not batting_order or not str(batting_order).endswith("00"):
                continue
            pid = (p.get("person") or {}).get("id") or p.get("id")
            if not pid:
                continue
            try:
                slot = int(str(batting_order)) // 100  # '100'->1 (leadoff) ... '900'->9
            except ValueError:
                slot = 99  # unparseable order code; keep the player, sort them last
            slotted.append((slot, pid))
        # Sorted by batting-order slot -- existing callers (backtest.py's fetch_lineups
        # path) just average the whole list regardless of order, so this is backward
        # compatible; NEW callers (the NRFI predictor's top-3-hitters feature) can now
        # meaningfully take result[side][:3] as "the leadoff, 2-hole, and 3-hole hitters"
        # instead of an arbitrarily-ordered list.
        slotted.sort(key=lambda t: t[0])
        result[side] = [pid for _, pid in slotted]
    return result


def get_active_roster(team_id):
    """Full active-roster fallback for when confirmed lineups aren't posted yet."""
    data = _get(f"{BASE_URL}/teams/{team_id}/roster/active")
    return data.get("roster", [])


def get_all_team_ids(season=None):
    """
    Returns [(team_id, team_name), ...] for every active MLB team. Used to
    build the full-league training corpus for the backtest.
    """
    data = _get(f"{BASE_URL}/teams", {"sportId": 1, "activeStatus": "Y", "season": season or datetime.now().year})
    return [(t["id"], t.get("name")) for t in data.get("teams", [])]


def get_team_stats(team_id, season, group="hitting", stats="season"):
    """
    Season-aggregate team stats (NOT per-game -- one summary object for the
    whole team-season). group: 'hitting', 'pitching', or 'fielding'.

    Unlike get_game_log's per-game counting stats (which analysis.py sums
    and turns into rate stats itself), this endpoint returns rate stats
    already computed by MLB (ops, era, whip, fielding%, etc.) directly, so
    callers can read them as-is.

    Same 'stats' resource shape as get_game_log (a list of stat-groups, each
    with a 'splits' list) -- a season query normally has exactly one split.
    Returns {} if nothing is found, so callers can .get() safely rather than
    handling a missing-team case specially.
    """
    data = _get(
        f"{BASE_URL}/teams/{team_id}/stats",
        {"season": season, "group": group, "stats": stats, "sportIds": 1},
    )
    for stat_group in data.get("stats", []):
        splits = stat_group.get("splits", [])
        if splits:
            return splits[0].get("stat", {})
    return {}


_SITUATION_CODES_CACHE = None


def _get_situation_codes():
    """
    Fetches the live list of valid sitCodes + human-readable descriptions
    from the meta endpoint, cached for the process. We look these up at
    runtime instead of hardcoding a guessed code string (e.g. 'vl'/'vr') --
    this project has already been burned twice by hardcoded values that
    were never verified against the live API (see DOME_VENUE_IDS history).
    A description-text match is more robust to an exact code we can't
    directly confirm from documentation alone.
    """
    global _SITUATION_CODES_CACHE
    if _SITUATION_CODES_CACHE is None:
        try:
            data = _get(f"{BASE_URL}/situationCodes")
            _SITUATION_CODES_CACHE = data.get("situationCodes", data.get("codes", []))
        except Exception:
            _SITUATION_CODES_CACHE = []
    return _SITUATION_CODES_CACHE


def _find_handedness_sitcode(hand):
    """hand: 'L' or 'R'. Returns the matching sitCode string, or None if we
    can't confidently identify one from the live description text."""
    want = "left" if hand == "L" else "right"
    for entry in _get_situation_codes():
        desc = (entry.get("description") or "").lower()
        code = entry.get("code") or entry.get("id")
        if want in desc and "pitch" in desc and code:
            return code
    return None


def get_team_hand_splits(team_id, season, group="hitting"):
    """
    Team hitting performance vs. left-handed and right-handed starting
    pitching, for one season. Returns {'vs_lhp': {...} or None, 'vs_rhp':
    {...} or None} -- either side can come back None if the live sitCode
    lookup didn't find a confident match (in which case this feature simply
    isn't available rather than silently wrong; callers should treat a None
    side as "not collected," not "zero games").

    NOTE: this is a SEASON-long aggregate with no as-of-date cutoff -- the
    situational-splits endpoint doesn't support a date-range parameter the
    way schedule/game-log endpoints do. That means, unlike every other stat
    in this codebase, this one can't be point-in-time-filtered to before a
    specific historical game without pulling per-game boxscore data (which
    we're deliberately not doing, to keep this batched). Fine for a "today's
    prediction" use case (season-to-date is exactly what we want); for
    historical backtest rows, this feature will need to either use the
    PRIOR completed season's split, or be left out for early-season games --
    a decision for backtest.py when that layer gets built, not this one.
    """
    result = {"vs_lhp": None, "vs_rhp": None}
    for hand, key in (("L", "vs_lhp"), ("R", "vs_rhp")):
        sitcode = _find_handedness_sitcode(hand)
        if not sitcode:
            continue
        try:
            data = _get(
                f"{BASE_URL}/teams/{team_id}/stats",
                {"season": season, "group": group, "stats": "statSplits", "sitCodes": sitcode, "sportIds": 1},
            )
        except Exception:
            continue
        for stat_group in data.get("stats", []):
            splits = stat_group.get("splits", [])
            if splits:
                result[key] = splits[0].get("stat", {})
                break
    return result


def get_40man_roster(team_id, date=None):
    """Full 40-man roster, each entry including a 'status' sub-object."""
    params = {}
    if date:
        params["date"] = date
    data = _get(f"{BASE_URL}/teams/{team_id}/roster/40Man", params)
    return data.get("roster", [])


def count_players_on_il(team_id, date=None):
    """
    Rough injury signal: how many players on the 40-man roster currently
    show an injured-list status. We match on the human-readable status
    DESCRIPTION text ('injured' substring) rather than a hardcoded status
    code list (e.g. 'D10'/'IL15') -- same reasoning as the sitCode lookup
    above: a text match on MLB's own description is more robust than a
    guessed code we can't verify live from here.

    This is a blunt instrument by design (see feature-design notes) -- it
    doesn't know which player, their quality, or return timeline. Returns
    None (not 0) if the roster fetch fails, so callers can distinguish
    "confirmed zero players on IL" from "couldn't check."
    """
    try:
        roster = get_40man_roster(team_id, date=date)
    except Exception:
        return None
    count = 0
    for entry in roster:
        status_desc = (entry.get("status", {}) or {}).get("description", "") or ""
        if "injured" in status_desc.lower():
            count += 1
    return count


_VENUE_INFO_CACHE = {}


def get_venue_info(venue_id):
    """
    Fetches a venue's coordinates AND field info (including roof type) in one
    call. IMPORTANT: the bare /venues/{id} endpoint returns neither of these
    by default -- you must explicitly ask for them with hydrate=location,fieldInfo,
    or 'location' comes back without 'defaultCoordinates' and 'fieldInfo' is
    omitted entirely. (This was the cause of every "could not resolve venue
    coordinates" warning -- lat/lon were always None because they were never
    actually being requested.)

    Cached per process/venue_id, since this only needs to be looked up once
    per unique venue per run (a handful of times per slate or career), not
    once per game.
    """
    if venue_id in _VENUE_INFO_CACHE:
        return _VENUE_INFO_CACHE[venue_id]

    data = _get(f"{BASE_URL}/venues/{venue_id}", {"hydrate": "location,fieldInfo"})
    venues = data.get("venues", [])
    if not venues:
        info = {"name": None, "lat": None, "lon": None, "roof_type": None}
        _VENUE_INFO_CACHE[venue_id] = info
        return info

    venue = venues[0]
    location = venue.get("location", {})
    coords = location.get("defaultCoordinates", {})
    field_info = venue.get("fieldInfo", {})

    info = {
        "name": venue.get("name"),
        "lat": coords.get("latitude"),
        "lon": coords.get("longitude"),
        "roof_type": field_info.get("roofType"),
    }
    _VENUE_INFO_CACHE[venue_id] = info
    return info


def get_venue_coordinates(venue_id):
    """Kept for backward compatibility. Returns (lat, lon, name)."""
    info = get_venue_info(venue_id)
    return info["lat"], info["lon"], info["name"]


def is_dome_venue(venue_id):
    """
    True for domed / retractable-roof venues, where outdoor weather isn't a
    meaningful factor for weather-splits purposes.

    Checks the LIVE roofType from the MLB API first (via get_venue_info,
    which is cached, so this doesn't add extra calls beyond what
    get_venue_coordinates already made for the same venue). This can't go
    stale the way a hardcoded ID list can -- it was exactly this kind of
    staleness/copy-paste error that mislabeled venues before (see comment on
    DOME_VENUE_IDS above). Falls back to the static DOME_VENUE_IDS list only
    if the live lookup fails or roofType is missing (e.g. very old/inactive
    venues without full field info on record).
    """
    try:
        roof_type = get_venue_info(venue_id).get("roof_type")
    except Exception:
        roof_type = None

    if roof_type:
        rt = roof_type.strip().lower()
        return "dome" in rt or "retractable" in rt

    return venue_id in DOME_VENUE_IDS


def parse_game_datetime(game_date_str):
    """MLB API returns ISO8601 UTC timestamps like '2026-06-14T23:10:00Z'."""
    return datetime.strptime(game_date_str, "%Y-%m-%dT%H:%M:%SZ")
