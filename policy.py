from typing import Dict, List
from utils import RosterTag


def baseline_policy(state: Dict[str, RosterTag], fantasy_points_to_date: Dict[str, float]) -> List[str]:
    """
    Select the top-3 players by fantasy points among those not marked as OTHERS.
    Returns a list of personIds (as strings).
    """
    eligible = []
    for person_id, tag in state.items():
        if tag != RosterTag.OTHERS:
            score = fantasy_points_to_date.get(str(person_id), 0.0)
            eligible.append((str(person_id), float(score)))
    eligible.sort(key=lambda x: (-x[1], x[0]))
    return [pid for pid, _ in eligible[:3]]


def inactive_policy(state: Dict[str, RosterTag], fantasy_points_to_date: Dict[str, float] | None = None) -> List[str]:
    """
    Return a list of personIds currently marked as OURS in the state.
    The fantasy_points_to_date argument is unused and accepted only to match policy signatures.
    """
    return [str(pid) for pid, tag in state.items() if tag == RosterTag.OURS]


