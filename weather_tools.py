import requests

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _geocode(city: str) -> dict:
    r = requests.get(GEO_URL, params={"name": city, "count": 1}, timeout=10)
    r.raise_for_status()
    results = r.json().get("results")
    if not results:
        raise ValueError(f"City not found: {city}")
    return results[0]


def get_weather(city: str) -> dict:
    """Current weather for a city."""
    place = _geocode(city)
    r = requests.get(
        FORECAST_URL,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,wind_speed_10m",
            "timezone": "auto",
        },
        timeout=10,
    )
    r.raise_for_status()
    cur = r.json()["current"]
    return {
        "city": place["name"],
        "country": place.get("country"),
        "temperature_c": cur["temperature_2m"],
        "feels_like_c": cur["apparent_temperature"],
        "humidity_pct": cur["relative_humidity_2m"],
        "precipitation_mm": cur["precipitation"],
        "wind_kmh": cur["wind_speed_10m"],
    }


def get_forecast(city: str, days: int = 3) -> list[dict]:
    """Daily forecast for the next `days` days (1 to 7)."""
    days = max(1, min(days, 7))
    place = _geocode(city)
    r = requests.get(
        FORECAST_URL,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": days,
        },
        timeout=10,
    )
    r.raise_for_status()
    d = r.json()["daily"]
    return [
        {
            "date": d["time"][i],
            "max_c": d["temperature_2m_max"][i],
            "min_c": d["temperature_2m_min"][i],
            "rain_mm": d["precipitation_sum"][i],
            "rain_chance_pct": d["precipitation_probability_max"][i],
        }
        for i in range(len(d["time"]))
    ]


if __name__ == "__main__":
    print(get_weather("Mysuru"))
    for day in get_forecast("Mysuru", 3):
        print(day)