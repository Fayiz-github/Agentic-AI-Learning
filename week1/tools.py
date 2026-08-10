"""
tools.py — Tool schemas (JSON) + implementations for the ReAct agent.
Add a new tool by:
  1. Appending its schema to SCHEMAS
  2. Adding its function to DISPATCH
"""

import json
import math
import os
import urllib.request
import urllib.parse

# ── JSON schemas (sent to the model) ─────────────────────────────────────────
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a mathematical expression. "
                "Supports +, -, *, /, **, sqrt(), sin(), cos(), log(), abs(), round(). "
                "Returns the result or an error string."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A safe math expression, e.g. '2**10 + sqrt(9)'"
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Fetch current weather for a city using the Open-Meteo API "
                "(free, no key required). Returns temperature (°C) and wind speed (km/h)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Tokyo' or 'Berlin'"
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a local text file (max 4 KB) and return its contents. "
                "Path must be relative to the working directory. "
                "Returns the content or an error string."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path, e.g. 'sample.txt'"
                    }
                },
                "required": ["path"],
            },
        },
    },
]


# ── Implementations ───────────────────────────────────────────────────────────
def calculator(expression: str) -> str:
    """Safely evaluate a math expression using only math module functions."""
    safe_ns = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    safe_ns.update({"abs": abs, "round": round})
    try:
        result = eval(expression, {"__builtins__": {}}, safe_ns)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"ERROR: {exc}"


def get_weather(city: str) -> str:
    """Geocode the city then fetch current weather from Open-Meteo."""
    try:
        # Step 1 — geocoding
        geo_qs = urllib.parse.urlencode(
            {"name": city, "count": 1, "language": "en", "format": "json"}
        )
        with urllib.request.urlopen(
            f"https://geocoding-api.open-meteo.com/v1/search?{geo_qs}", timeout=8
        ) as r:
            results = json.loads(r.read()).get("results", [])
        if not results:
            return f"ERROR: City '{city}' not found."

        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        name, country = loc["name"], loc.get("country", "")

        # Step 2 — weather
        wx_qs = urllib.parse.urlencode({
            "latitude": lat, "longitude": lon,
            "current": "temperature_2m,wind_speed_10m",
            "forecast_days": 1,
        })
        with urllib.request.urlopen(
            f"https://api.open-meteo.com/v1/forecast?{wx_qs}", timeout=8
        ) as r:
            cur = json.loads(r.read())["current"]

        return (
            f"{name}, {country} — "
            f"temp: {cur['temperature_2m']}°C, "
            f"wind: {cur['wind_speed_10m']} km/h"
        )
    except Exception as exc:
        return f"ERROR: {exc}"


def read_file(path: str) -> str:
    """Read a local file, blocking path traversal attempts."""
    safe = os.path.normpath(path)
    if os.path.isabs(safe) or safe.startswith(".."):
        return "ERROR: Path traversal denied."
    try:
        with open(safe, encoding="utf-8") as f:
            content = f.read(4096)
        return content if content else "(empty file)"
    except FileNotFoundError:
        return f"ERROR: File not found — {path}"
    except Exception as exc:
        return f"ERROR: {exc}"


# ── Dispatch table ────────────────────────────────────────────────────────────
DISPATCH: dict = {
    "calculator": calculator,
    "get_weather": get_weather,
    "read_file": read_file,
}
