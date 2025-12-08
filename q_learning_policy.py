"""
Q-Learning Policy for Fantasy Basketball Waiver Management

Implements:
- Q1 (Professor): Linear function approximation Q_θ(s,k) = θ^T φ(s,k)
- Q3 (Professor): Thompson sampling for exploration
- Q4 (Professor): Hierarchical action space (outer: k, inner: top-K players)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from collections import defaultdict, deque
from utils import RosterTag
from learned_player_selection import LearnedPlayerSelector, compute_player_features


def compute_features(
    state: Dict[str, RosterTag],
    fantasy_points: Dict[str, float],
    k: int,
    games_remaining: int,
    position: str,
) -> np.ndarray:
    """
    Compute feature vector φ(s,k) for linear Q-function.

    Professor guidance (Q1): "Invest in feature engineering... good features =
    rolling means, variance, momentum, interactions"

    We use 9 simple features that capture position-specific patterns from baseline:
    1. roster_avg: Current team quality
    2. best_available: Swap opportunity
    3. swap_gap: Immediate value of swapping
    4. num_elite_available: Scarcity (for centers)
    5. games_remaining: Time awareness (for guards)
    6-8. position one-hot: Enable position-specific learning
    9. action_k: Which action we're evaluating

    Args:
        state: Current roster state (personId -> RosterTag)
        fantasy_points: Season-to-date fantasy points per player
        k: Action being evaluated (0, 1, 2, or 3 swaps)
        games_remaining: Number of games left in season
        position: 'center', 'forward', or 'guard'

    Returns:
        np.ndarray of shape (9,) - feature vector
    """
    # Extract current roster and available players
    current_roster = [pid for pid, tag in state.items() if tag == RosterTag.OURS]
    available = [pid for pid, tag in state.items() if tag == RosterTag.WAIVER]

    # ==========================================
    # FEATURE 1: Current roster average quality
    # ==========================================
    roster_points = [fantasy_points.get(str(pid), 0.0) for pid in current_roster]
    roster_avg = np.mean(roster_points) if roster_points else 0.0

    # ==========================================
    # FEATURE 2: Best available player
    # ==========================================
    available_points = [fantasy_points.get(str(pid), 0.0) for pid in available]
    best_available = max(available_points) if available_points else 0.0

    # ==========================================
    # FEATURE 3: Swap value gap
    # ==========================================
    # How much better is best available vs worst on roster?
    worst_on_roster = min(roster_points) if roster_points else 0.0
    swap_gap = best_available - worst_on_roster

    # ==========================================
    # FEATURE 4: Number of elite players available
    # ==========================================
    # Scarcity signal - critical for centers (baseline: +66% gap)
    num_elite_available = sum(1 for p in available_points if p > roster_avg)

    # ==========================================
    # FEATURE 5: Time in season
    # ==========================================
    # Guards show late-season divergence in baseline
    time_normalized = games_remaining / 170.0  # Normalize to [0, 1]

    # ==========================================
    # FEATURES 6-8: Position one-hot encoding
    # ==========================================
    # Enables unified agent to learn position-specific strategies
    # (Pools data across positions for sample efficiency)
    is_center = 1.0 if position == 'center' else 0.0
    is_forward = 1.0 if position == 'forward' else 0.0
    is_guard = 1.0 if position == 'guard' else 0.0

    # ==========================================
    # FEATURE 9: Action being evaluated
    # ==========================================
    action_normalized = k / 3.0  # 0, 0.33, 0.67, 1.0

    # Combine into feature vector
    # Normalize to roughly [-1, 1] range for stable learning
    features = np.array([
        roster_avg / 1000.0,           # Feature 1
        best_available / 1000.0,       # Feature 2
        swap_gap / 1000.0,             # Feature 3
        num_elite_available / 10.0,    # Feature 4
        time_normalized,               # Feature 5
        is_center,                     # Feature 6
        is_forward,                    # Feature 7
        is_guard,                      # Feature 8
        action_normalized,             # Feature 9
    ])

    return features


class LinearQFunction:
    """
    Linear function approximation: Q_θ(s,k) = θ^T φ(s,k)

    Professor guidance (Q1): "Linear function approximation: best first choice
    with limited data. Compact, interpretable, easy to regularize/fit."

    We learn 9 weights (one per feature) via gradient descent on TD error.
    """

    def __init__(self, feature_dim: int = 9, learning_rate: float = 0.01, lr_decay: float = 1.0):
        """
        Initialize linear Q-function.

        Args:
            feature_dim: Number of features (default 9)
            learning_rate: Initial step size for gradient descent (α in textbook)
            lr_decay: Decay factor for learning rate (multiply after each episode)
        """
        # Initialize weights to small random values
        # (Small to avoid large initial Q-values)
        self.theta = np.random.randn(feature_dim) * 0.01
        self.learning_rate = learning_rate
        self.lr_decay = lr_decay
        self.initial_lr = learning_rate

        # Track statistics for monitoring
        self.n_updates = 0
        self.recent_td_errors = deque(maxlen=100)

    def decay_learning_rate(self):
        """Decay learning rate (call after each episode)."""
        self.learning_rate *= self.lr_decay

    def predict(self, features: np.ndarray) -> float:
        """
        Compute Q_θ(s,k) = θ^T φ(s,k)

        Args:
            features: Feature vector φ(s,k) of shape (9,)

        Returns:
            Estimated Q-value (scalar)
        """
        return np.dot(self.theta, features)

    def update(self, features: np.ndarray, td_target: float) -> float:
        """
        Gradient descent update on TD error.

        Textbook (Ch. 17):
        θ ← θ + α × [td_target - Q_θ(s,k)] × φ(s,k)

        Args:
            features: Feature vector φ(s,k)
            td_target: Target value (r + γ max_k' Q(s',k'))

        Returns:
            TD error (for monitoring convergence)
        """
        # Compute current prediction
        prediction = self.predict(features)

        # Compute TD error
        td_error = td_target - prediction

        # Gradient descent step
        # Gradient of (Q - target)² w.r.t. θ is: 2(Q - target) × φ
        # Simplified: update in direction of φ, scaled by error
        self.theta += self.learning_rate * td_error * features

        # Track for monitoring
        self.n_updates += 1
        self.recent_td_errors.append(abs(td_error))

        return td_error

    def get_diagnostics(self) -> Dict:
        """Return diagnostics for monitoring learning."""
        return {
            'n_updates': self.n_updates,
            'avg_td_error': np.mean(self.recent_td_errors) if self.recent_td_errors else 0.0,
            'theta_norm': np.linalg.norm(self.theta),
            'theta': self.theta.copy(),
        }


class ThompsonSampler:
    """
    Thompson sampling for exploration over discrete actions.

    Professor guidance (Q3): "Thompson sampling... no hand-tuning exploration
    parameters—useful under limited data."

    We maintain Beta(α, β) posteriors for each action k, where:
    - α = successes (times action gave above-average reward)
    - β = failures (times action gave below-average reward)

    At each decision, we sample from each posterior and pick the max sample.
    This is "directed exploration" - explores uncertain actions with upside.
    """

    def __init__(self, n_actions: int = 4):
        """
        Initialize Thompson sampler.

        Args:
            n_actions: Number of actions (default 4 for k∈{0,1,2,3})
        """
        # Beta priors: Beta(1, 1) = Uniform[0,1]
        # We use pseudo-counts for successes/failures
        self.alpha = defaultdict(lambda: 1.0)  # Successes
        self.beta = defaultdict(lambda: 1.0)   # Failures

        self.n_actions = n_actions
        self.episode_rewards = []  # Track for computing "above average"

    def sample_action(self) -> int:
        """
        Sample action using Thompson sampling.

        Returns:
            Action k ∈ {0, 1, 2, 3}
        """
        # Sample from each action's Beta posterior
        samples = {}
        for k in range(self.n_actions):
            # Draw from Beta(α[k], β[k])
            samples[k] = np.random.beta(self.alpha[k], self.beta[k])

        # Return action with highest sample (optimistic)
        return max(samples, key=samples.get)

    def update(self, action: int, reward: float):
        """
        Update Beta posterior based on reward.

        We define "success" as reward > recent average.
        This is a simple heuristic; could also use Q-value as baseline.

        Args:
            action: Action taken
            reward: Reward received
        """
        self.episode_rewards.append(reward)

        # Compute baseline (recent average)
        recent_window = min(50, len(self.episode_rewards))
        avg_reward = np.mean(self.episode_rewards[-recent_window:])

        # Update posterior
        if reward > avg_reward:
            self.alpha[action] += 1  # Success
        else:
            self.beta[action] += 1   # Failure

    def get_diagnostics(self) -> Dict:
        """Return posterior statistics."""
        posteriors = {}
        for k in range(self.n_actions):
            # Beta distribution mean = α / (α + β)
            mean = self.alpha[k] / (self.alpha[k] + self.beta[k])
            posteriors[f'action_{k}_mean'] = mean
            posteriors[f'action_{k}_alpha'] = self.alpha[k]
            posteriors[f'action_{k}_beta'] = self.beta[k]
        return posteriors


class QLearningAgent:
    """
    Complete Q-learning agent combining:
    - Q1: Linear function approximation
    - Q3: Thompson sampling exploration
    - Q4: Hierarchical action space

    The agent learns Q(s,k) for k ∈ {0,1,2,3} (how many players to swap).
    Player selection uses a greedy heuristic (professor's "inner chooser").
    """

    def __init__(
        self,
        position: str,
        feature_dim: int = 9,
        learning_rate: float = 0.01,
        gamma: float = 0.99,
        K_candidates: int = 20,
        lr_decay: float = 1.0,
        use_learned_selection: bool = False,
        player_selector_lr: float = 0.01,
    ):
        """
        Initialize Q-learning agent.

        Args:
            position: 'center', 'forward', or 'guard'
            feature_dim: Number of features
            learning_rate: Initial learning rate α for Q-function
            gamma: Discount factor
            K_candidates: Top-K players to consider for swaps (progressive widening)
            lr_decay: Learning rate decay factor (applied after each episode)
            use_learned_selection: If True, use learned player selector instead of greedy
            player_selector_lr: Learning rate for player value function
        """
        self.position = position
        self.gamma = gamma
        self.K_candidates = K_candidates
        self.use_learned_selection = use_learned_selection

        # Q1: Linear Q-function with decay
        self.Q_function = LinearQFunction(feature_dim, learning_rate, lr_decay)

        # Q3: Thompson sampler
        self.thompson = ThompsonSampler(n_actions=4)

        # NEW: Learned player selector (replaces greedy if enabled)
        self.player_selector = LearnedPlayerSelector(
            feature_dim=7,
            learning_rate=player_selector_lr
        ) if use_learned_selection else None

        # Episode state tracking
        self.games_remaining = 170
        self.total_reward = 0.0

        # Track box score history for learned selection
        self.box_score_history = None

        # For learning: track previous state to enable Q-learning update
        self.last_state = None
        self.last_features = None
        self.last_action = None
        self.last_selected_players = None  # Track for player selector updates

    def select_action(
        self,
        state: Dict[str, RosterTag],
        fantasy_points: Dict[str, float],
    ) -> List[str]:
        """
        Select 3 players for next roster using hierarchical selection.

        Level 1 (Learned): Thompson sampling over k ∈ {0,1,2,3}
        Level 2 (Heuristic): Greedy player selection from top-K

        Args:
            state: Current roster state
            fantasy_points: Season-to-date fantasy points

        Returns:
            List of 3 personIds to roster
        """
        # LEVEL 1: Thompson sampling for k (how many swaps)
        k = self.thompson.sample_action()

        # Compute features for this (state, k) pair
        features = compute_features(
            state, fantasy_points, k, self.games_remaining, self.position
        )

        # Store for later Q-learning update
        self.last_state = state
        self.last_features = features
        self.last_action = k

        # LEVEL 2: Select which players to swap
        if self.use_learned_selection:
            # Use LEARNED player selection (learns from outcomes)
            selected_players = self._select_players_learned(state, fantasy_points, k)
        else:
            # Use greedy heuristic (hardcoded)
            selected_players = self._select_players_greedy(state, fantasy_points, k)

        # Track for player selector updates
        self.last_selected_players = selected_players

        return selected_players

    def _select_players_greedy(
        self,
        state: Dict[str, RosterTag],
        fantasy_points: Dict[str, float],
        k: int,
    ) -> List[str]:
        """
        Greedy player selection (Professor's Q4: "inner chooser").

        Uses progressive widening: only consider top-K available players.

        Args:
            state: Current roster state
            fantasy_points: Season-to-date points
            k: Number of swaps to make

        Returns:
            List of 3 personIds (new roster)
        """
        current_roster = [pid for pid, tag in state.items() if tag == RosterTag.OURS]
        available = [pid for pid, tag in state.items() if tag == RosterTag.WAIVER]

        # Special case: k=0 means keep current roster
        if k == 0:
            return current_roster

        # Progressive widening (Q4): Only consider top-K available
        available_ranked = sorted(
            available,
            key=lambda pid: fantasy_points.get(str(pid), 0.0),
            reverse=True
        )
        top_k_available = available_ranked[:self.K_candidates]

        # Greedy selection:
        # 1. Drop k worst players from current roster
        roster_ranked = sorted(
            current_roster,
            key=lambda pid: fantasy_points.get(str(pid), 0.0)
        )
        to_drop = roster_ranked[:k]

        # 2. Add k best players from top-K available
        to_add = top_k_available[:k]

        # 3. New roster = (current - dropped) + added
        new_roster = [pid for pid in current_roster if pid not in to_drop] + to_add

        return new_roster

    def _select_players_learned(
        self,
        state: Dict[str, RosterTag],
        fantasy_points: Dict[str, float],
        k: int,
    ) -> List[str]:
        """
        LEARNED player selection (NEW!).

        Instead of greedy by cumulative points, use learned value function
        that considers momentum, consistency, trends, etc.

        Args:
            state: Current roster state
            fantasy_points: Season-to-date points
            k: Number of swaps to make

        Returns:
            List of 3 personIds (new roster)
        """
        current_roster = [pid for pid, tag in state.items() if tag == RosterTag.OURS]
        available = [pid for pid, tag in state.items() if tag == RosterTag.WAIVER]

        # Special case: k=0 means keep current roster
        if k == 0:
            return current_roster

        # Get all candidates (current roster + top-K available)
        # First filter available by greedy top-K (progressive widening)
        available_ranked = sorted(
            available,
            key=lambda pid: fantasy_points.get(str(pid), 0.0),
            reverse=True
        )
        top_k_available = available_ranked[:self.K_candidates]

        # Pool of candidates to consider
        all_candidates = current_roster + top_k_available

        # Use LEARNED selector to pick top-3 overall
        # This is the key difference: not hardcoded greedy!
        if self.box_score_history is None:
            # Fallback to greedy if no history available
            new_roster = sorted(
                all_candidates,
                key=lambda pid: fantasy_points.get(str(pid), 0.0),
                reverse=True
            )[:3]
        else:
            new_roster = self.player_selector.select_top_players(
                all_candidates,
                fantasy_points,
                self.box_score_history,
                self.games_remaining,
                k=3,  # Always select 3 for final roster
            )

        return new_roster

    def update(
        self,
        reward: float,
        next_state: Dict[str, RosterTag],
        next_fantasy_points: Dict[str, float],
        daily_scores: Dict[str, float] = None,
    ):
        """
        Q-learning update after observing reward and next state.

        Textbook (Ch. 17):
        Q(s,k) ← Q(s,k) + α[r + γ max_{k'} Q(s',k') - Q(s,k)]

        We use linear approximation:
        θ ← θ + α × [r + γ max_{k'} Q_θ(s',k') - Q_θ(s,k)] × φ(s,k)

        Args:
            reward: Reward received (daily fantasy points or comparative reward)
            next_state: State after action
            next_fantasy_points: Updated season-to-date points
            daily_scores: Points each player scored TODAY (for player selector learning)
        """
        if self.last_state is None:
            # First step of episode, nothing to update yet
            return

        # Decrement games remaining
        self.games_remaining -= 1

        # Update Thompson posterior
        self.thompson.update(self.last_action, reward)

        # NEW: Update learned player selector if enabled
        if self.use_learned_selection and daily_scores is not None:
            if self.last_selected_players and self.box_score_history is not None:
                self.player_selector.update_from_daily_performance(
                    self.last_selected_players,
                    daily_scores,
                    next_fantasy_points,  # Use UPDATED cumulative (for features)
                    self.box_score_history,
                    self.games_remaining,
                )

        # Compute max_{k'} Q(s', k') for TD target
        # We need to evaluate Q for all 4 possible next actions
        next_q_values = []
        for k_next in range(4):
            next_features = compute_features(
                next_state,
                next_fantasy_points,
                k_next,
                self.games_remaining,
                self.position,
            )
            next_q = self.Q_function.predict(next_features)
            next_q_values.append(next_q)

        max_next_q = max(next_q_values)

        # TD target: r + γ max_{k'} Q(s', k')
        td_target = reward + self.gamma * max_next_q

        # Update Q-function weights
        td_error = self.Q_function.update(self.last_features, td_target)

        # Track cumulative reward
        self.total_reward += reward

    def reset_episode(self, games_remaining: int = 170):
        """
        Reset agent for new episode (new season simulation).

        Args:
            games_remaining: Number of games in episode
        """
        self.games_remaining = games_remaining
        self.total_reward = 0.0
        self.last_state = None
        self.last_features = None
        self.last_action = None

    def end_episode(self):
        """
        Called at the end of an episode to decay learning rate.
        """
        self.Q_function.decay_learning_rate()

    def get_diagnostics(self) -> Dict:
        """
        Get diagnostics for monitoring learning progress.

        Returns:
            Dictionary with Q-function and Thompson sampler statistics
        """
        diag = {
            'total_reward': self.total_reward,
            'games_remaining': self.games_remaining,
            'learning_rate': self.Q_function.learning_rate,
        }
        diag.update(self.Q_function.get_diagnostics())
        diag.update(self.thompson.get_diagnostics())

        # Add player selector diagnostics if enabled
        if self.use_learned_selection and self.player_selector:
            selector_diag = self.player_selector.get_diagnostics()
            for key, val in selector_diag.items():
                diag[f'selector_{key}'] = val

        return diag


# Global agent instance (will be initialized when policy is first called)
_global_agent = None


def q_learning_policy(
    state: Dict[str, RosterTag],
    fantasy_points_to_date: Dict[str, float],
) -> List[str]:
    """
    Q-learning policy function matching the interface of baseline_policy.

    This is the entry point called by simulate.py.

    Args:
        state: Current roster state (personId -> RosterTag)
        fantasy_points_to_date: Season-to-date fantasy points

    Returns:
        List of 3 personIds to roster
    """
    global _global_agent

    # Initialize agent on first call
    # Note: This is a simplified interface. For training, we need to call
    # update() separately (see train_q_learning.py)
    if _global_agent is None:
        # Default to center position (will be set properly in training)
        _global_agent = QLearningAgent(position='center')

    return _global_agent.select_action(state, fantasy_points_to_date)


def initialize_q_learning_agent(
    position: str,
    learning_rate: float = 0.01,
    gamma: float = 0.99,
    K_candidates: int = 20,
    lr_decay: float = 1.0,
    use_learned_selection: bool = False,
    player_selector_lr: float = 0.01,
) -> QLearningAgent:
    """
    Initialize Q-learning agent for training.

    Args:
        position: 'center', 'forward', or 'guard'
        learning_rate: Initial learning rate for Q-function
        gamma: Discount factor
        K_candidates: Top-K players to consider
        lr_decay: Learning rate decay factor (default 1.0 = no decay)
        use_learned_selection: If True, use learned player selector
        player_selector_lr: Learning rate for player value function

    Returns:
        Initialized QLearningAgent
    """
    return QLearningAgent(
        position=position,
        learning_rate=learning_rate,
        gamma=gamma,
        K_candidates=K_candidates,
        lr_decay=lr_decay,
        use_learned_selection=use_learned_selection,
        player_selector_lr=player_selector_lr,
    )

