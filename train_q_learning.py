"""
Training script for Q-learning agent.

This script trains the Q-learning agent over multiple seasons and compares
performance to the baseline greedy policy.
"""

import sys
import pandas as pd
import os
import argparse
import copy
from typing import List, Dict
import matplotlib.pyplot as plt

from utils import RosterTag
from q_learning_policy import initialize_q_learning_agent, compute_features
from simulate import (
    initialize_state,
    filter_by_season,
    compute_fantasy_series,
    update_fantasy_points,
    score,
    transition_state,
)


def compute_comparative_reward(
    previous_state: dict,
    new_state: dict,
    day_df: pd.DataFrame,
    transaction_cost_weight: float = 10.0,
) -> float:
    """
    Compute reward using fantasy football paper's approach:

    Reward = (new_roster_performance - old_roster_performance) + transaction_cost

    This gives direct feedback: "Did this swap decision improve performance?"

    Args:
        previous_state: Roster state BEFORE agent's action
        new_state: Roster state AFTER agent's action
        day_df: DataFrame with today's games
        transaction_cost_weight: Penalty per player swapped

    Returns:
        Comparative reward (positive if swap helped)
    """
    # How well did OLD roster perform today?
    old_roster_score = score(previous_state, day_df)

    # How well did NEW roster perform today?
    new_roster_score = score(new_state, day_df)

    # Count number of swaps made
    old_roster = {str(pid) for pid, tag in previous_state.items() if tag == RosterTag.OURS}
    new_roster = {str(pid) for pid, tag in new_state.items() if tag == RosterTag.OURS}
    num_swaps = len(old_roster - new_roster)  # Number of players dropped

    # Transaction cost (penalty for making changes)
    # This encourages stability unless swaps provide clear benefit
    transaction_cost = -transaction_cost_weight * num_swaps

    # Comparative reward: improvement + transaction cost
    improvement = new_roster_score - old_roster_score
    reward = improvement + transaction_cost

    return reward


def simulate_with_q_learning(
    agent,
    initial_state: dict,
    box_score_df: pd.DataFrame,
    use_comparative_rewards: bool = True,
) -> List[float]:
    """
    Run one episode (season) with Q-learning agent.

    This is similar to simulate() in simulate.py, but integrates Q-learning updates.

    Args:
        agent: QLearningAgent instance
        initial_state: Initial roster state
        box_score_df: DataFrame with season's games (already filtered)
        use_comparative_rewards: If True, use fantasy football style rewards

    Returns:
        List of cumulative scores (one per game day)
    """
    # Reset agent for new episode
    agent.reset_episode()

    # Set box score history for learned player selection
    if agent.use_learned_selection:
        agent.box_score_history = box_score_df.copy()

    state = copy.deepcopy(initial_state)
    game_dt = pd.to_datetime(box_score_df["gameDateTimeEst"], errors="coerce", utc=True)
    unique_days = sorted([d for d in game_dt.dt.date.dropna().unique()])

    fantasy_points_to_date: Dict[str, float] = {str(pid): 0.0 for pid in state.keys()}
    cumulative_scores: List[float] = []
    total_score: float = 0.0

    for day in unique_days:
        day_df = box_score_df.loc[game_dt.dt.date == day]

        # SAVE PREVIOUS STATE (for comparative reward)
        previous_state = copy.deepcopy(state)

        # Agent selects action (3 players for roster)
        selected_players = agent.select_action(state, fantasy_points_to_date)

        # Transition to next state (BEFORE computing reward)
        next_state = transition_state(selected_players, fantasy_points_to_date, state)

        # Compute reward
        if use_comparative_rewards:
            # NEW: Fantasy football style comparative reward
            # "Did the swap decision improve performance?"
            daily_reward = compute_comparative_reward(previous_state, next_state, day_df)
        else:
            # OLD: Just raw daily points (doesn't tell agent if swap helped)
            daily_reward = score(next_state, day_df)

        # Track cumulative score (for evaluation)
        actual_points = score(next_state, day_df)
        total_score += actual_points
        cumulative_scores.append(total_score)

        # Compute daily scores for each rostered player (for learned player selection)
        daily_scores_per_player = {}
        if agent.use_learned_selection:
            # Group by player and sum their fantasy points for this day
            day_df_with_fantasy = day_df.copy()
            from simulate import compute_fantasy_series
            day_df_with_fantasy['fantasyScore'] = compute_fantasy_series(day_df_with_fantasy)
            by_player = day_df_with_fantasy.groupby('personId')['fantasyScore'].sum().to_dict()
            daily_scores_per_player = {str(pid): score for pid, score in by_player.items()}

        # Update fantasy points
        fantasy_points_to_date = update_fantasy_points(day_df, fantasy_points_to_date)

        # Q-LEARNING UPDATE with comparative reward and daily scores
        agent.update(
            daily_reward,
            next_state,
            fantasy_points_to_date,
            daily_scores=daily_scores_per_player if agent.use_learned_selection else None
        )

        # Move to next state
        state = next_state

    return cumulative_scores


def train_agent(
    agent,
    position: str,
    train_seasons: List[int],
    fantasy_prev_totals_df: pd.DataFrame,
    use_comparative_rewards: bool = True,
):
    """
    Train agent over multiple seasons.

    Args:
        agent: QLearningAgent instance
        position: 'center', 'forward', or 'guard'
        train_seasons: List of season start years to train on
        fantasy_prev_totals_df: DataFrame with season totals for initialization
        use_comparative_rewards: If True, use fantasy football style rewards

    Returns:
        agent (trained), list of episode rewards
    """
    episode_rewards = []

    for i, season in enumerate(train_seasons):
        print(f"\n{'='*60}")
        print(f"Training Episode {i+1}/{len(train_seasons)}: Season {season}")
        print(f"{'='*60}")

        # Load data for this season
        csv_file = os.path.join("data", f"PlayerStats_{position.capitalize()}s_{season}.csv")

        try:
            box_score_df = pd.read_csv(csv_file)
        except FileNotFoundError:
            print(f"Warning: {csv_file} not found, skipping season {season}")
            continue

        # Load players metadata
        players_df = pd.read_csv(os.path.join("data", "Players.csv"))

        # Initialize state using previous season totals
        prev_season = season - 1
        fantasy_prev = fantasy_prev_totals_df[
            fantasy_prev_totals_df['season'] == prev_season
        ][['personId', 'totalFantasyScore']]

        initial_state = initialize_state(
            box_score_df,
            players_df,
            season,
            fantasy_prev,
        )

        # Run episode
        cumulative_scores = simulate_with_q_learning(
            agent,
            initial_state,
            box_score_df,
            use_comparative_rewards=use_comparative_rewards,
        )

        final_score = cumulative_scores[-1] if cumulative_scores else 0.0
        episode_rewards.append(final_score)

        # End episode (triggers learning rate decay)
        agent.end_episode()

        # Print diagnostics
        diag = agent.get_diagnostics()
        print(f"  Final Score: {final_score:.2f}")
        print(f"  Learning Rate: {diag['learning_rate']:.6f}")
        print(f"  Avg TD Error: {diag['avg_td_error']:.4f}")
        print(f"  Theta Norm: {diag['theta_norm']:.4f}")
        print(f"  Thompson Posteriors:")
        for k in range(4):
            mean = diag[f'action_{k}_mean']
            alpha = diag[f'action_{k}_alpha']
            beta = diag[f'action_{k}_beta']
            print(f"    k={k}: mean={mean:.3f}, α={alpha:.1f}, β={beta:.1f}")

    return agent, episode_rewards


def main():
    parser = argparse.ArgumentParser(description="Train Q-learning agent")
    parser.add_argument(
        "--position",
        "-p",
        required=True,
        choices=["guard", "forward", "center"],
        help="Player position",
    )
    parser.add_argument(
        "--train_start",
        type=int,
        default=2020,
        help="First season to train on (default: 2020)",
    )
    parser.add_argument(
        "--train_end",
        type=int,
        default=2023,
        help="Last season to train on (default: 2023)",
    )
    parser.add_argument(
        "--learning_rate",
        "-lr",
        type=float,
        default=0.01,
        help="Learning rate (default: 0.01)",
    )
    parser.add_argument(
        "--gamma",
        "-g",
        type=float,
        default=0.99,
        help="Discount factor (default: 0.99)",
    )
    parser.add_argument(
        "--lr_decay",
        "-d",
        type=float,
        default=1.0,
        help="Learning rate decay factor (default: 1.0 = no decay, e.g., 0.95)",
    )

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Q-LEARNING TRAINING")
    print(f"{'='*60}")
    print(f"Position: {args.position}")
    print(f"Training seasons: {args.train_start}-{args.train_end}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"LR decay: {args.lr_decay}")
    print(f"Discount factor: {args.gamma}")
    print(f"{'='*60}\n")

    # Load fantasy totals for state initialization
    fantasy_totals_path = os.path.join("data", "PlayerFantasy2000.csv")
    try:
        fantasy_all = pd.read_csv(fantasy_totals_path)
        fantasy_all['personId'] = fantasy_all['personId'].astype(str).str.strip()
        fantasy_all['season'] = pd.to_numeric(fantasy_all['season'], errors='coerce').fillna(-1).astype(int)
    except Exception as e:
        print(f"Error loading {fantasy_totals_path}: {e}")
        sys.exit(1)

    # Initialize agent
    agent = initialize_q_learning_agent(
        position=args.position,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        K_candidates=20,
        lr_decay=args.lr_decay,
    )

    # Train
    train_seasons = list(range(args.train_start, args.train_end + 1))
    agent, episode_rewards = train_agent(
        agent,
        args.position,
        train_seasons,
        fantasy_all,
    )

    # Plot learning curve
    plt.figure(figsize=(10, 6))
    plt.plot(train_seasons, episode_rewards, marker='o', linewidth=2)
    plt.xlabel("Season")
    plt.ylabel("Final Episode Score")
    plt.title(f"Q-Learning Training Progress - {args.position.capitalize()}s")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"q_learning_training_{args.position}.png")
    print(f"\nSaved learning curve to q_learning_training_{args.position}.png")

    # Print final learned weights
    print(f"\n{'='*60}")
    print(f"FINAL LEARNED WEIGHTS (θ)")
    print(f"{'='*60}")
    feature_names = [
        "roster_avg",
        "best_available",
        "swap_gap",
        "num_elite_available",
        "games_remaining",
        "is_center",
        "is_forward",
        "is_guard",
        "action_k",
    ]
    theta = agent.Q_function.theta
    for name, weight in zip(feature_names, theta):
        print(f"  {name:20s}: {weight:+.4f}")

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"{'='*60}\n")

    # TODO: Save agent weights for later evaluation


if __name__ == "__main__":
    main()
