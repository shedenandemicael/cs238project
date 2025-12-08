"""
Learned player selection for Q-learning agent.

Instead of hardcoded greedy (pick by cumulative points), learn which
player features predict good performance.

Key insight: Player with 400 cumulative points but hot recent streak
may be better than player with 450 cumulative but slumping.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from simulate import compute_fantasy_series


def compute_player_features(
    player_id: str,
    fantasy_points_to_date: Dict[str, float],
    box_score_history: pd.DataFrame,
    games_remaining: int,
) -> np.ndarray:
    """
    Compute features for a single player to predict their value.

    Features capture what makes a player valuable beyond just cumulative points:
    - Momentum (recent performance)
    - Consistency (reliability)
    - Trend (improving vs declining)
    - Health/Opportunity (games played)

    Args:
        player_id: Player personId
        fantasy_points_to_date: Cumulative season totals
        box_score_history: All games played this season so far
        games_remaining: Games left in season

    Returns:
        Feature vector [7 features]
    """
    pid_str = str(player_id)

    # Feature 1: Cumulative points (baseline signal)
    cumulative_points = fantasy_points_to_date.get(pid_str, 0.0)

    # Get player's game history this season
    player_games = box_score_history[
        box_score_history['personId'].astype(str) == pid_str
    ].copy()

    if len(player_games) == 0:
        # Player hasn't played yet - return low-value features
        return np.array([
            cumulative_points / 1000.0,  # Just use cumulative
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])

    # Compute fantasy scores for each game
    player_games['fantasyScore'] = compute_fantasy_series(player_games)
    game_scores = player_games['fantasyScore'].values

    # Feature 2: Recent performance (last 5 games average)
    # MOMENTUM: Hot players often stay hot
    recent_window = min(5, len(game_scores))
    recent_avg = np.mean(game_scores[-recent_window:]) if recent_window > 0 else 0.0

    # Feature 3: Per-game average (efficiency)
    avg_per_game = np.mean(game_scores) if len(game_scores) > 0 else 0.0

    # Feature 4: Consistency (inverse of std dev)
    # RELIABILITY: Low variance = predictable performance
    if len(game_scores) > 1:
        std = np.std(game_scores)
        consistency = 50.0 / (std + 1.0)  # Normalize to ~0-10 range
    else:
        consistency = 0.0

    # Feature 5: Trend (recent vs overall)
    # BREAKOUT DETECTION: Is player improving?
    if len(game_scores) >= 6:
        midpoint = len(game_scores) // 2
        early_avg = np.mean(game_scores[:midpoint])
        late_avg = np.mean(game_scores[midpoint:])
        # Positive trend = improving, negative = declining
        trend = (late_avg - early_avg) / (early_avg + 1.0)
    else:
        trend = 0.0

    # Feature 6: Games played ratio
    # HEALTH: Players who play more games = healthy/starting role
    total_possible_games = len(box_score_history['gameDateTimeEst'].unique())
    games_played_ratio = len(game_scores) / max(total_possible_games, 1)

    # Feature 7: Projected season total
    # FORWARD-LOOKING: What will they end up with?
    if len(game_scores) > 0 and games_remaining > 0:
        projected_total = avg_per_game * (len(game_scores) + games_remaining)
    else:
        projected_total = cumulative_points

    # Normalize features to similar scales
    features = np.array([
        cumulative_points / 1000.0,     # 0: Total points so far (0-10 scale)
        recent_avg / 50.0,               # 1: Recent avg (0-5 scale)
        avg_per_game / 50.0,             # 2: Season avg (0-5 scale)
        consistency,                     # 3: Consistency (0-10 scale)
        trend,                           # 4: Trend (-1 to +1)
        games_played_ratio,              # 5: Health (0-1)
        projected_total / 1000.0,        # 6: Projected total (0-10 scale)
    ])

    return features


class LearnedPlayerSelector:
    """
    Learns to value players based on features, not just cumulative points.

    Uses linear model: V(player) = w^T * features(player)

    The weights are learned from observing which players actually score well.
    """

    def __init__(self, feature_dim: int = 7, learning_rate: float = 0.01):
        """
        Initialize learned player value function.

        Args:
            feature_dim: Number of player features
            learning_rate: Learning rate for weight updates
        """
        # Initialize weights to favor cumulative points initially
        # This ensures we start with reasonable behavior
        self.weights = np.zeros(feature_dim)
        self.weights[0] = 1.0  # Start with cumulative points as main signal

        self.learning_rate = learning_rate
        self.update_count = 0

        # Track for diagnostics
        self.prediction_errors = []

    def predict_value(self, player_features: np.ndarray) -> float:
        """
        Predict player value using learned weights.

        Args:
            player_features: Feature vector for a player

        Returns:
            Predicted value (higher = more desirable to roster)
        """
        return float(np.dot(self.weights, player_features))

    def select_top_players(
        self,
        candidate_players: List[str],
        fantasy_points_to_date: Dict[str, float],
        box_score_history: pd.DataFrame,
        games_remaining: int,
        k: int,
    ) -> List[str]:
        """
        Select top-k players using LEARNED value function.

        This is the key replacement for greedy selection!

        Args:
            candidate_players: List of player IDs to choose from
            fantasy_points_to_date: Cumulative points
            box_score_history: Historical game data
            games_remaining: Time left in season
            k: Number of players to select

        Returns:
            List of k player IDs with highest learned value
        """
        if len(candidate_players) == 0:
            return []

        # Compute learned value for each candidate
        player_values = []
        for pid in candidate_players:
            features = compute_player_features(
                pid, fantasy_points_to_date, box_score_history, games_remaining
            )
            value = self.predict_value(features)
            player_values.append((pid, value))

        # Sort by learned value (descending)
        player_values.sort(key=lambda x: x[1], reverse=True)

        # Return top-k
        return [pid for pid, _ in player_values[:k]]

    def update_from_daily_performance(
        self,
        rostered_players: List[str],
        daily_scores: Dict[str, float],
        fantasy_points_to_date: Dict[str, float],
        box_score_history: pd.DataFrame,
        games_remaining: int,
    ):
        """
        Update player value weights based on actual daily performance.

        Key idea: If we rostered a player and they scored well TODAY,
        reinforce the feature pattern that led us to select them.

        This is different from cumulative points - we learn what predicts
        FUTURE performance, not just past totals.

        Args:
            rostered_players: Players we had on roster today
            daily_scores: How many points each scored TODAY
            fantasy_points_to_date: Cumulative totals (for features)
            box_score_history: Historical data
            games_remaining: Time remaining
        """
        for pid in rostered_players:
            # Get player's features AT THE TIME we rostered them
            # (before today's game)
            features = compute_player_features(
                pid, fantasy_points_to_date, box_score_history, games_remaining
            )

            # What value did we predict for this player?
            predicted_value = self.predict_value(features)

            # What did they actually score TODAY?
            actual_daily_score = daily_scores.get(str(pid), 0.0)

            # Update weights to predict today's score better
            # This is supervised learning: features → daily score
            error = actual_daily_score - predicted_value
            gradient = error * features
            self.weights += self.learning_rate * gradient

            # Track for diagnostics
            self.prediction_errors.append(abs(error))
            self.update_count += 1

    def get_diagnostics(self) -> Dict:
        """Return current state for debugging."""
        feature_names = [
            "cumulative_points",
            "recent_avg",
            "avg_per_game",
            "consistency",
            "trend",
            "games_played_ratio",
            "projected_total",
        ]

        diagnostics = {
            "update_count": self.update_count,
            "weight_norm": float(np.linalg.norm(self.weights)),
        }

        # Add individual weights
        for name, weight in zip(feature_names, self.weights):
            diagnostics[f"weight_{name}"] = float(weight)

        # Add recent prediction error
        if len(self.prediction_errors) > 0:
            recent_errors = self.prediction_errors[-100:]
            diagnostics["avg_prediction_error"] = float(np.mean(recent_errors))

        return diagnostics


def compare_greedy_vs_learned(
    players: List[str],
    fantasy_points: Dict[str, float],
    box_score_history: pd.DataFrame,
    learned_selector: LearnedPlayerSelector,
    k: int = 3,
) -> Tuple[List[str], List[str]]:
    """
    Compare greedy selection vs learned selection for debugging.

    Args:
        players: Available players
        fantasy_points: Cumulative points
        box_score_history: Historical data
        learned_selector: Trained selector
        k: Number to select

    Returns:
        (greedy_picks, learned_picks)
    """
    # Greedy: Sort by cumulative points
    greedy_picks = sorted(
        players,
        key=lambda pid: fantasy_points.get(str(pid), 0.0),
        reverse=True
    )[:k]

    # Learned: Use learned value function
    learned_picks = learned_selector.select_top_players(
        players,
        fantasy_points,
        box_score_history,
        games_remaining=50,  # Dummy value for comparison
        k=k,
    )

    return greedy_picks, learned_picks
