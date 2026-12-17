"""Cached downloads of nflverse data files."""

from datetime import datetime

import requests

from config import RAW_DIR

# nflverse publishes each dataset as files attached to a GitHub release
NFLVERSE_URL = "https://github.com/nflverse/nflverse-data/releases/download"

def download_url(url, filename, refresh=False):
    """Return the path to a cached file, downloading it if it isn't there"""
    path = RAW_DIR / filename
    if path.exists() and not refresh:
        return path

    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Could not download {url}: {e}") from e

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted write never leaves a partial cached file
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    print(f"  Downloaded {filename} ({len(response.content) / 1e6:.1f} MB)")
    return path

def download_file(release, filename, refresh=False):
    """Return the path to an nflverse file, downloading it if it isn't cached"""
    return download_url(f"{NFLVERSE_URL}/{release}/{filename}", filename, refresh)

def download_season_file(release, prefix, year):
    """Like download_file, but re-downloads a copy saved before that season was over"""
    filename = f"{prefix}_{year}.csv"
    path = RAW_DIR / filename
    season_over = datetime(year + 1, 3, 1).timestamp()
    stale = path.exists() and path.stat().st_mtime < season_over
    return download_file(release, filename, refresh=stale)
