from datetime import datetime
from typing import Union
import pandas as pd
from enum import Enum, auto


def _to_float(value: Union[int, float, str, None]) -> float:
    """Best-effort conversion to float with None/invalid treated as 0.0."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def compute_fantasy_score(
    points: Union[int, float, str, None],
    threePointersMade: Union[int, float, str, None],
    fieldGoalsAttempted: Union[int, float, str, None],
    fieldGoalsMade: Union[int, float, str, None],
    freeThrowsAttempted: Union[int, float, str, None],
    freeThrowsMade: Union[int, float, str, None],
    reboundsTotal: Union[int, float, str, None],
    assists: Union[int, float, str, None],
    steals: Union[int, float, str, None],
    blocks: Union[int, float, str, None],
    turnovers: Union[int, float, str, None],
) -> float:
    """
    Compute ESPN "new default system" fantasy points for a single game.
    Mapped to PlayerStatistics.csv column names:
      - Point (points)             = +1
      - 3PM (threePointersMade)    = +1
      - FGA (fieldGoalsAttempted)  = -1
      - FGM (fieldGoalsMade)       = +2
      - FTA (freeThrowsAttempted)  = -1
      - FTM (freeThrowsMade)       = +1
      - REB (reboundsTotal)        = +1
      - AST (assists)              = +2
      - STL (steals)               = +4
      - BLK (blocks)               = +4
      - TOV (turnovers)            = -2

    All inputs can be numeric or strings; invalid/missing values are treated as 0.0.
    """
    pts = _to_float(points)
    tpm = _to_float(threePointersMade)
    fga = _to_float(fieldGoalsAttempted)
    fgm = _to_float(fieldGoalsMade)
    fta = _to_float(freeThrowsAttempted)
    ftm = _to_float(freeThrowsMade)
    reb = _to_float(reboundsTotal)
    ast = _to_float(assists)
    stl = _to_float(steals)
    blk = _to_float(blocks)
    tov = _to_float(turnovers)

    score = (
        pts * 1.0
        + tpm * 1.0
        + fga * -1.0
        + fgm * 2.0
        + fta * -1.0
        + ftm * 1.0
        + reb * 1.0
        + ast * 2.0
        + stl * 4.0
        + blk * 4.0
        + tov * -2.0
    )
    return float(score)

def season_from_date_iso8601(date_str: str) -> int:
    """
    Map a game datetime string to the NBA season start year (4-digit year).
    Supported formats (as observed in PlayerStatistics.csv):
      - 'YYYY-MM-DDTHH:MM:SSZ' (ISO8601 with 'T' and trailing Z)
      - 'YYYY-MM-DD HH:MM:SS'  (space-separated, no timezone)
    Rule: NBA seasons are designated by the year they start. The regular season
    typically begins in October and runs into the following year (playoffs through June).
    Therefore:
      - If month >= October (10), the season starts in that calendar year.
      - Else (Jan–Sep), the season starts in the previous calendar year.
    Returns the 4-digit season start year, e.g., 2025 for the 2025–26 season.
    """
    s = str(date_str).strip()
    # Try robust ISO8601 parsing first (handles '...Z' and fractional seconds)
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        # Fallbacks for common space-separated formats
        parsed = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            raise
        dt = parsed
    season_start_year = dt.year if dt.month >= 10 else dt.year - 1
    return season_start_year


def filter_out_playoffs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of df with playoff games removed using only `gameType`.
    Keep only rows where normalized gameType is one of:
      - "" (empty string / missing)
      - "regular season"
      - "nba emirates cup"
      - "in-season"
      - "global games"
      - "nba cup"
    """
    if "gameType" not in df.columns:
        return df.copy()

    game_type = df["gameType"].fillna("").astype(str).str.strip().str.lower()

    allowed_types = {
        "",
        "regular season",
        "nba emirates cup",
        "in-season",
        "global games",
        "nba cup",
    }

    mask = game_type.isin(allowed_types)
    return df.loc[mask].copy()

class RosterTag(Enum):
    WAIVER = auto()
    OURS = auto()
    OTHERS = auto()
