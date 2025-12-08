"""
Evaluation script for trained Q-learning agent.

This script evaluates a trained agent on held-out test seasons WITHOUT updating weights.
Critical for proper train/test methodology.
"""

import sys
import pandas as pd
import os
import argparse
import copy
from typing import List, Dict
import matplotlib.pyplot as plt
import numpy as np

from utils import RosterTag
from q_learning_policy import QLearningAgent
from simulate import (
    initialize_state,
    compute_fantasy_series,
    update_fantasy_points,
    score,
    transition_state,
    simulate,
)
from policy import baseline_policy, inactive_policy


def evaluate_agent_frozen(
    agent,
    initial_state: dict,
    box_score_df: pd.DataFrame,
) -> List[float]:
    """
    Evaluate agent on test set WITHOUT learning (frozen weights).

    This is different from training - we don't call agent.update().

    Args:
        agent: Trained QLearningAgent (weights frozen)
        initial_state: Initial roster state
        box_score_df: DataFrame with season's games

    Returns:
        List of cumulative scores (one per game day)
    """
    # Reset agent episode tracking (but don't reset weights!)
    agent.reset_episode()

    state = copy.deepcopy(initial_state)
    game_dt = pd.to_datetime(box_score_df["gameDateTimeEst"], errors="coerce", utc=True)
    unique_days = sorted([d for d in game_dt.dt.date.dropna().unique()])

    fantasy_points_to_date: Dict[str, float] = {str(pid): 0.0 for pid in state.keys()}
    cumulative_scores: List[float] = []
    total_score: float = 0.0

    for day in unique_days:
        day_df = box_score_df.loc[game_dt.dt.date == day]

        # Agent selects action (using learned policy)
        selected_players = agent.select_action(state, fantasy_points_to_date)

        # Compute reward
        daily_reward = score(state, day_df)
        total_score += daily_reward
        cumulative_scores.append(total_score)

        # Update fantasy points
        fantasy_points_to_date = update_fantasy_points(day_df, fantasy_points_to_date)

        # Transition to next state
        next_state = transition_state(selected_players, fantasy_points_to_date, state)

        # NO LEARNING UPDATE - this is evaluation only!
        # (In training, we would call agent.update() here)

        state = next_state

    return cumulative_scores


def evaluate_on_test_set(
    agent,
    position: str,
    test_seasons: List[int],
    fantasy_totals_df: pd.DataFrame,
):
    """
    Evaluate trained agent on multiple test seasons.

    Args:
        agent: Trained QLearningAgent (frozen weights)
        position: 'center', 'forward', or 'guard'
        test_seasons: List of season years to test on
        fantasy_totals_df: DataFrame with season totals for initialization

    Returns:
        Dictionary with results per season
    """
    results = {
        'q_learning': {},
        'baseline': {},
        'inactive': {},
    }

    for season in test_seasons:
        print(f"\n{'='*60}")
        print(f"Evaluating on Test Season: {season}")
        print(f"{'='*60}")

        # Load data
        csv_file = os.path.join("data", f"PlayerStats_{position.capitalize()}s_{season}.csv")

        try:
            box_score_df = pd.read_csv(csv_file)
        except FileNotFoundError:
            print(f"Warning: {csv_file} not found, skipping season {season}")
            continue

        # Load players metadata
        players_df = pd.read_csv(os.path.join("data", "Players.csv"))

        # Initialize state
        prev_season = season - 1
        fantasy_prev = fantasy_totals_df[
            fantasy_totals_df['season'] == prev_season
        ][['personId', 'totalFantasyScore']]

        initial_state = initialize_state(
            box_score_df,
            players_df,
            season,
            fantasy_prev,
        )

        # Evaluate Q-learning (frozen weights)
        print("\n[1/3] Evaluating Q-learning agent (frozen weights)...")
        q_scores = evaluate_agent_frozen(agent, initial_state, box_score_df)
        q_final = q_scores[-1] if q_scores else 0.0
        results['q_learning'][season] = q_final
        print(f"  Q-Learning Final Score: {q_final:.2f}")

        # Evaluate Baseline
        print("\n[2/3] Evaluating baseline policy...")
        baseline_scores = simulate(initial_state, box_score_df, baseline_policy)
        baseline_final = baseline_scores[-1] if baseline_scores else 0.0
        results['baseline'][season] = baseline_final
        print(f"  Baseline Final Score: {baseline_final:.2f}")

        # Evaluate Inactive
        print("\n[3/3] Evaluating inactive policy...")
        inactive_scores = simulate(initial_state, box_score_df, inactive_policy)
        inactive_final = inactive_scores[-1] if inactive_scores else 0.0
        results['inactive'][season] = inactive_final
        print(f"  Inactive Final Score: {inactive_final:.2f}")

        # Print comparison
        if baseline_final > 0:
            improvement = ((q_final - baseline_final) / baseline_final) * 100
            print(f"\n  Q-Learning vs Baseline: {improvement:+.1f}%")

    return results


def print_summary(results, test_seasons):
    """Print summary statistics."""
    print(f"\n{'='*60}")
    print("TEST SET EVALUATION SUMMARY")
    print(f"{'='*60}\n")

    # Per-season results
    print("Per-Season Results:")
    print(f"{'Season':<10} {'Q-Learning':<15} {'Baseline':<15} {'Difference':<15}")
    print("-" * 60)

    for season in test_seasons:
        if season in results['q_learning'] and season in results['baseline']:
            q_score = results['q_learning'][season]
            b_score = results['baseline'][season]
            diff = q_score - b_score
            print(f"{season:<10} {q_score:<15.2f} {b_score:<15.2f} {diff:+.2f}")

    # Overall statistics
    print(f"\n{'='*60}")
    q_scores = [results['q_learning'][s] for s in test_seasons if s in results['q_learning']]
    b_scores = [results['baseline'][s] for s in test_seasons if s in results['baseline']]

    if q_scores and b_scores:
        q_mean = np.mean(q_scores)
        b_mean = np.mean(b_scores)
        improvement = ((q_mean - b_mean) / b_mean) * 100

        print(f"Average Q-Learning Score: {q_mean:.2f}")
        print(f"Average Baseline Score:   {b_mean:.2f}")
        print(f"Average Improvement:      {improvement:+.1f}%")
        print(f"{'='*60}\n")

        # Statistical significance (simple t-test would go here)
        if len(q_scores) >= 2:
            q_std = np.std(q_scores, ddof=1)
            b_std = np.std(b_scores, ddof=1)
            print(f"Q-Learning Std Dev: {q_std:.2f}")
            print(f"Baseline Std Dev:   {b_std:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Q-learning agent on test set")
    parser.add_argument(
        "--position",
        "-p",
        required=True,
        choices=["guard", "forward", "center"],
        help="Player position",
    )
    parser.add_argument(
        "--test_seasons",
        "-t",
        type=str,
        required=True,
        help="Comma-separated test seasons (e.g., '2023,2024')",
    )
    parser.add_argument(
        "--agent_file",
        "-a",
        type=str,
        help="Path to saved agent weights (optional - for future use)",
    )

    args = parser.parse_args()

    # Parse test seasons
    test_seasons = [int(s.strip()) for s in args.test_seasons.split(',')]

    print(f"\n{'='*60}")
    print(f"Q-LEARNING TEST SET EVALUATION")
    print(f"{'='*60}")
    print(f"Position: {args.position}")
    print(f"Test seasons: {test_seasons}")
    print(f"{'='*60}\n")

    # Load fantasy totals
    fantasy_totals_path = os.path.join("data", "PlayerFantasy2000.csv")
    try:
        fantasy_all = pd.read_csv(fantasy_totals_path)
        fantasy_all['personId'] = fantasy_all['personId'].astype(str).str.strip()
        fantasy_all['season'] = pd.to_numeric(fantasy_all['season'], errors='coerce').fillna(-1).astype(int)
    except Exception as e:
        print(f"Error loading {fantasy_totals_path}: {e}")
        sys.exit(1)

    # For now, we need to pass the trained agent from the training script
    # In a full implementation, we'd save/load agent weights
    print("ERROR: This script needs to be called with a trained agent.")
    print("Please use the integrated train_and_evaluate.py script instead.")
    print("\nAlternatively, modify train_q_learning.py to save agent weights,")
    print("then load them here using pickle or torch.save().")
    sys.exit(1)


if __name__ == "__main__":
    main()
