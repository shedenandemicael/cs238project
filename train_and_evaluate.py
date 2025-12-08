"""
Complete train/test pipeline with proper methodology.

Train on 2014-2021, evaluate on 2023-2024 test set.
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
from q_learning_policy import initialize_q_learning_agent
from simulate import (
    initialize_state,
    update_fantasy_points,
    score,
    transition_state,
    simulate,
)
from policy import baseline_policy, inactive_policy
from train_q_learning import simulate_with_q_learning, train_agent, compute_comparative_reward
from evaluate_q_learning import evaluate_agent_frozen


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate Q-learning with proper train/test split")
    parser.add_argument(
        "--position",
        "-p",
        required=True,
        choices=["guard", "forward", "center"],
        help="Player position",
    )
    parser.add_argument(
        "--learning_rate",
        "-lr",
        type=float,
        default=0.001,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--comparative_rewards",
        "-cr",
        action="store_true",
        help="Use comparative rewards (fantasy football style)",
    )
    parser.add_argument(
        "--transaction_cost",
        "-tc",
        type=float,
        default=10.0,
        help="Transaction cost weight for comparative rewards (default: 10.0)",
    )
    parser.add_argument(
        "--learned_selection",
        "-ls",
        action="store_true",
        help="Use learned player selection instead of greedy",
    )
    parser.add_argument(
        "--player_selector_lr",
        "-pslr",
        type=float,
        default=0.01,
        help="Learning rate for player value function (default: 0.01)",
    )
    parser.add_argument(
        "--train_start",
        type=int,
        default=2014,
        help="First training season (default: 2014)",
    )
    parser.add_argument(
        "--train_end",
        type=int,
        default=2021,
        help="Last training season (default: 2021)",
    )

    args = parser.parse_args()

    # PROPER DATA SPLIT
    train_seasons = list(range(args.train_start, args.train_end + 1))
    test_seasons = [2023, 2024]              # 2023-2024 (2 seasons)

    print(f"\n{'='*60}")
    print(f"PROPER TRAIN/TEST EVALUATION")
    print(f"{'='*60}")
    print(f"Position: {args.position}")
    print(f"Training seasons: {train_seasons[0]}-{train_seasons[-1]} ({len(train_seasons)} seasons)")
    print(f"Test seasons:     {test_seasons} ({len(test_seasons)} seasons)")
    print(f"Learning rate:    {args.learning_rate}")
    print(f"Comparative rewards: {args.comparative_rewards}")
    if args.comparative_rewards:
        print(f"Transaction cost:    {args.transaction_cost}")
    print(f"Learned player selection: {args.learned_selection}")
    if args.learned_selection:
        print(f"Player selector LR:  {args.player_selector_lr}")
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

    # =====================================
    # TRAINING PHASE
    # =====================================
    print("\n" + "="*60)
    print("PHASE 1: TRAINING")
    print("="*60)

    agent = initialize_q_learning_agent(
        position=args.position,
        learning_rate=args.learning_rate,
        gamma=0.99,
        K_candidates=20,
        use_learned_selection=args.learned_selection,
        player_selector_lr=args.player_selector_lr,
    )

    agent, train_episode_rewards = train_agent(
        agent,
        args.position,
        train_seasons,
        fantasy_all,
        use_comparative_rewards=args.comparative_rewards,
    )

    print(f"\nTraining complete!")
    print(f"Training set average score: {np.mean(train_episode_rewards):.2f}")

    # =====================================
    # TEST PHASE (FROZEN WEIGHTS)
    # =====================================
    print("\n" + "="*60)
    print("PHASE 2: TEST SET EVALUATION (FROZEN WEIGHTS)")
    print("="*60)

    test_results = {
        'q_learning': {},
        'baseline': {},
        'inactive': {},
    }

    for season in test_seasons:
        print(f"\n{'='*60}")
        print(f"Test Season: {season}")
        print(f"{'='*60}")

        # Load data
        csv_file = os.path.join("data", f"PlayerStats_{args.position.capitalize()}s_{season}.csv")

        try:
            box_score_df = pd.read_csv(csv_file)
        except FileNotFoundError:
            print(f"Warning: {csv_file} not found, skipping season {season}")
            continue

        players_df = pd.read_csv(os.path.join("data", "Players.csv"))

        # Initialize state
        prev_season = season - 1
        fantasy_prev = fantasy_all[
            fantasy_all['season'] == prev_season
        ][['personId', 'totalFantasyScore']]

        initial_state = initialize_state(
            box_score_df,
            players_df,
            season,
            fantasy_prev,
        )

        # Q-learning (FROZEN - no learning)
        print("[1/3] Q-learning (frozen weights)...")
        q_scores = evaluate_agent_frozen(agent, initial_state, box_score_df)
        q_final = q_scores[-1] if q_scores else 0.0
        test_results['q_learning'][season] = q_final

        # Baseline
        print("[2/3] Baseline...")
        baseline_scores = simulate(initial_state, box_score_df, baseline_policy)
        baseline_final = baseline_scores[-1] if baseline_scores else 0.0
        test_results['baseline'][season] = baseline_final

        # Inactive
        print("[3/3] Inactive...")
        inactive_scores = simulate(initial_state, box_score_df, inactive_policy)
        inactive_final = inactive_scores[-1] if inactive_scores else 0.0
        test_results['inactive'][season] = inactive_final

        # Print comparison
        improvement = ((q_final - baseline_final) / baseline_final * 100) if baseline_final > 0 else 0
        print(f"\nResults for {season}:")
        print(f"  Q-Learning: {q_final:.2f}")
        print(f"  Baseline:   {baseline_final:.2f}")
        print(f"  Inactive:   {inactive_final:.2f}")
        print(f"  Q vs Baseline: {improvement:+.1f}%")

    # =====================================
    # FINAL SUMMARY
    # =====================================
    print(f"\n{'='*60}")
    print("FINAL RESULTS SUMMARY")
    print(f"{'='*60}\n")

    print("="*60)
    print("TRAINING SET (2014-2021):")
    print("="*60)
    print(f"Average score: {np.mean(train_episode_rewards):.2f}")
    print(f"Std dev:       {np.std(train_episode_rewards):.2f}")

    print("\n" + "="*60)
    print("TEST SET (2023-2024) - HELD-OUT:")
    print("="*60)

    q_test_scores = [test_results['q_learning'][s] for s in test_seasons if s in test_results['q_learning']]
    b_test_scores = [test_results['baseline'][s] for s in test_seasons if s in test_results['baseline']]

    if q_test_scores and b_test_scores:
        q_mean = np.mean(q_test_scores)
        b_mean = np.mean(b_test_scores)
        improvement = ((q_mean - b_mean) / b_mean) * 100

        print(f"\nQ-Learning:")
        print(f"  Mean:   {q_mean:.2f}")
        print(f"  Scores: {q_test_scores}")

        print(f"\nBaseline:")
        print(f"  Mean:   {b_mean:.2f}")
        print(f"  Scores: {b_test_scores}")

        print(f"\nTest Set Improvement: {improvement:+.1f}%")

        if improvement > 0:
            print("\n✅ Q-Learning BEATS baseline on held-out test set!")
        elif improvement > -5:
            print("\n⚠️  Q-Learning is competitive with baseline (within 5%)")
        else:
            print("\n❌ Q-Learning underperforms baseline on test set")

    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Training progression
    ax1.plot(train_seasons, train_episode_rewards, marker='o', linewidth=2, label='Training Score')
    ax1.axhline(y=np.mean(train_episode_rewards), color='r', linestyle='--', alpha=0.5, label='Train Average')
    ax1.set_xlabel('Season')
    ax1.set_ylabel('Final Score')
    ax1.set_title(f'Training Progress ({args.position.capitalize()}s)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Test set comparison
    x_pos = np.arange(len(test_seasons))
    width = 0.25

    q_vals = [test_results['q_learning'].get(s, 0) for s in test_seasons]
    b_vals = [test_results['baseline'].get(s, 0) for s in test_seasons]
    i_vals = [test_results['inactive'].get(s, 0) for s in test_seasons]

    ax2.bar(x_pos - width, q_vals, width, label='Q-Learning', alpha=0.8)
    ax2.bar(x_pos, b_vals, width, label='Baseline', alpha=0.8)
    ax2.bar(x_pos + width, i_vals, width, label='Inactive', alpha=0.8)

    ax2.set_xlabel('Test Season')
    ax2.set_ylabel('Final Score')
    ax2.set_title(f'Test Set Performance ({args.position.capitalize()}s)')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(test_seasons)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    filename = f'train_test_evaluation_{args.position}.png'
    plt.savefig(filename)
    print(f"\n📊 Saved plot to {filename}")

    print(f"\n{'='*60}")
    print("Evaluation complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
