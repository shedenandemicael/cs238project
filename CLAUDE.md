# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a CS238 (Decision Making Under Uncertainty) project that uses reinforcement learning to optimize fantasy basketball roster management through waiver wire decisions. The system simulates daily NBA roster decisions over a full season, learning optimal policies for adding/dropping free-agent players under uncertainty.

**Core Problem**: Given volatile player performance due to injuries, role changes, and playing time fluctuations, determine the optimal policy for daily waiver wire decisions to maximize cumulative fantasy points over a season.

## Data Pipeline Requirements

The project expects a `data/` directory (gitignored) with the following CSV files:

### Required Input Files (from Kaggle NBA dataset):
- `PlayerStatistics.csv` - Raw NBA box scores since 1947
- `Players.csv` - Player metadata with position flags (guard, forward, center)

### Generated Intermediate Files:
- `PlayerStatistics2000.csv` - Filtered to games from 2000 onward
- `PlayerStatistics2000_Guards.csv` - Guard-only statistics
- `PlayerStatistics2000_Forwards.csv` - Forward-only statistics
- `PlayerStatistics2000_Centers.csv` - Center-only statistics
- `PlayerFantasy2000.csv` - Aggregated season totals per player (personId, season, totalFantasyScore, numGames)

### Data Preparation Workflow:
```bash
# Step 1: Filter data from 2000+ and split by position
python clean_data.py

# Step 2: Calculate fantasy point aggregates by season
python average_fantasy_score.py
```

## Running Simulations

### Basic Usage:
```bash
# Run baseline vs inactive policy comparison for centers in 2024-25 season
python simulate.py --position center --season 2024 --num_runs 1

# Run with Monte Carlo averaging (10 runs)
python simulate.py --position guard --season 2023 --num_runs 10
```

### Command-line Arguments:
- `--position, -p`: Player position (`guard`, `forward`, `center`)
- `--season, -s`: NBA season start year (e.g., `2024` for 2024-25 season)
- `--num_runs, -n`: Number of simulation runs for Monte Carlo averaging (default: 1)

**Note**: NBA seasons are designated by their start year. The season typically begins in October and runs through the following June.

## Architecture

### Core Simulation Loop (`simulate.py`)

The simulation follows a daily decision-making cycle:

1. **State Initialization** (`initialize_state`):
   - Uses previous season fantasy totals to identify top 36 players
   - Randomly assigns 3 as your roster (OURS)
   - Remaining 33 become competitors' rosters (OTHERS)
   - All other players marked as WAIVER

2. **Daily Iteration** (iterate through unique game days):
   - Score current roster on today's games
   - Update season-to-date fantasy points for all players
   - Policy selects 3 players for next roster
   - State transition enforces competition (top 33 non-selected → OTHERS)

3. **State Representation**:
   - **Roster tags** (`RosterTag` enum): OURS, OTHERS, WAIVER
   - **Fantasy points to date**: Running totals by `personId` (string keys)
   - Keys are `personId` strings to avoid name collisions

### Fantasy Scoring System

Uses ESPN "new default system" implemented in `compute_fantasy_series()` and `compute_fantasy_score()`:

```
Points: +1          FGM: +2          Assists: +2      Steals: +4
3PM: +1             FGA: -1          Rebounds: +1     Blocks: +4
FTM: +1             FTA: -1          Turnovers: -2
```

### Policy Interface

All policies must match this signature:
```python
def policy_function(
    state: Dict[str, RosterTag],
    fantasy_points_to_date: Dict[str, float]
) -> List[str]:
    """Returns list of 3 personIds (strings) to roster."""
```

**Current Policies** (`policy.py`):
- `baseline_policy`: Greedy selection of top 3 available players by season-to-date fantasy points
- `inactive_policy`: Never changes initial roster (returns current OURS players)

### Competition Simulation

The `transition_state()` function models other fantasy managers:
- After policy selects 3 players → marked as OURS
- Top 33 remaining players (by fantasy points to date) → marked as OTHERS
- Simulates realistic waiver competition where top performers get claimed

### Key Design Decisions

1. **Deterministic tie-breaking**: When sorting players by score, uses `personId` as secondary sort key for reproducibility
2. **Playoff filtering**: `filter_out_playoffs()` keeps only regular season games (gameType in: "regular season", "nba cup", etc.)
3. **Robust date parsing**: Handles both ISO8601 (`YYYY-MM-DDTHH:MM:SSZ`) and space-separated formats
4. **Vectorized operations**: Uses pandas for efficient fantasy point calculations across all player-game rows

## File Responsibilities

- **`simulate.py`**: Main simulation engine, state management, scoring, plotting
- **`policy.py`**: Policy implementations (baseline, inactive, future RL agents)
- **`clean_data.py`**: Data preprocessing pipeline (filter by year, split by position)
- **`average_fantasy_score.py`**: Aggregate fantasy totals by player and season
- **`utils.py`**: Shared utilities (fantasy scoring, date parsing, playoff filtering, RosterTag enum)

## Adding New RL Agents

To implement a new policy (e.g., Q-learning):

1. Add policy function to `policy.py` matching the required signature
2. Import and use in `simulate.py` main loop (lines 278-298)
3. For learning agents, the policy function can maintain internal state between calls during a simulation run
4. Access both current roster state and cumulative fantasy performance for decision-making

**State features available for RL**:
- Current roster tags (OURS/OTHERS/WAIVER)
- Season-to-date fantasy points per player
- Can compute derived features: recent performance trends (last N days), games played, momentum indicators

## Common Workflow

1. Ensure data files are in `data/` directory
2. Run data preprocessing: `python clean_data.py && python average_fantasy_score.py`
3. Run baseline simulation: `python simulate.py -p center -s 2024 -n 10`
4. Implement new policy in `policy.py`
5. Update `simulate.py` to evaluate new policy against baseline
6. Use Monte Carlo averaging (`-n 100+`) for statistical validity

## Important Constants

- **Roster size**: 3 players
- **Competitor pool**: Top 33 non-rostered players
- **Total "owned" players**: 36 (3 yours + 33 competitors)
- **Season scope**: 2000-present (configurable via `--season`)
- **Game day iteration**: Daily granularity (unique dates from gameDate column)
