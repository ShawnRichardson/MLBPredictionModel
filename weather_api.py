"""
weather_api.py
--------------
Pulls historical hourly weather for a given lat/lon/date using Open-Meteo's
free Historical Weather API (no key required).

Docs: https://open-meteo.com/en/docs/historical-weather-api
"""

import requests
from collections import defaultdict

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_FIELDS = "temperature_2m,precipitation,wind_speed_10m,wind_direction_10m,weathercode,relative_humidity_2m"


def _extract_hour(data, date_str, hour_utc):
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return None

    target = f"{date_str}T{hour_utc:02d}:00"
    idx = times.index(target) if target in times else min(
        range(len(times)), key=lambda i: abs(int(times[i][11:13]) - hour_utc)
    )

    return {
        "temperature_c": hourly["temperature_2m"][idx],
        "precipitation_mm": hourly["precipitation"][idx],
        "wind_speed_kmh": hourly["wind_speed_10m"][idx],
        "wind_direction_deg": hourly["wind_direction_10m"][idx],
        "humidity_pct": hourly.get("relative_humidity_2m", [None])[idx] if hourly.get("relative_humidity_2m") else None,
        "condition": _classify_condition(
            hourly["weathercode"][idx], hourly["precipitation"][idx], hourly["wind_speed_10m"][idx]
        ),
    }


def get_weather_for_game(lat, lon, date_str, hour_utc):
    """
    Historical weather lookup -- used when backfilling a player's career
    game log. date_str: 'YYYY-MM-DD'. hour_utc: 0-23, UTC hour of first pitch.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": date_str,
        "end_date": date_str,
        "hourly": HOURLY_FIELDS,
        "timezone": "UTC",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=15)
    resp.raise_for_status()
    return _extract_hour(resp.json(), date_str, hour_utc)


def get_weather_range(lat, lon, start_date, end_date):
    """
    Batched historical weather fetch: ONE API call covers an entire date
    range (e.g. a whole season at one venue) instead of one call per game.
    Returns {date_str: {hour_int: weather_dict}} so callers can look up any
    game's date+hour from a single fetched batch.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": HOURLY_FIELDS,
        "timezone": "UTC",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    result = defaultdict(dict)
    for i, t in enumerate(times):
        date_part, hour_part = t.split("T")
        hour_int = int(hour_part[:2])
        result[date_part][hour_int] = {
            "temperature_c": hourly["temperature_2m"][i],
            "precipitation_mm": hourly["precipitation"][i],
            "wind_speed_kmh": hourly["wind_speed_10m"][i],
            "wind_direction_deg": hourly["wind_direction_10m"][i],
            "humidity_pct": hourly["relative_humidity_2m"][i] if hourly.get("relative_humidity_2m") else None,
            "condition": _classify_condition(
                hourly["weathercode"][i], hourly["precipitation"][i], hourly["wind_speed_10m"][i]
            ),
        }
    return result


def get_weather_forecast(lat, lon, date_str, hour_utc):
    """
    Forecast lookup for today/upcoming games (Open-Meteo forecast endpoint
    covers today through ~16 days out). Same output shape as the historical
    function so today's conditions can be matched directly against a
    player's historical weather-condition splits.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": date_str,
        "end_date": date_str,
        "hourly": HOURLY_FIELDS,
        "timezone": "UTC",
    }
    resp = requests.get(FORECAST_URL, params=params, timeout=15)
    resp.raise_for_status()
    return _extract_hour(resp.json(), date_str, hour_utc)


def _classify_condition(weathercode, precip_mm, wind_kmh):
    """Bucket into simple categories useful for splits analysis."""
    # WMO weather codes: https://open-meteo.com/en/docs (see weathercode table)
    rain_codes = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
    if precip_mm and precip_mm > 0.2 or weathercode in rain_codes:
        return "rain"
    if wind_kmh is not None and wind_kmh >= 24:
        return "windy"
    if weathercode in {0, 1}:
        return "sunny_clear"
    if weathercode in {2, 3}:
        return "cloudy"
    return "other"
