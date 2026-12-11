"""
Reinforcement Learning Agent for Dynamic Teaching Style Selection
Implements contextual bandit approach for selecting optimal teaching styles.
"""

import random
import math
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class StylePerformance:
    """Performance metrics for a teaching style."""
    style_name: str
    total_pulls: int = 0
    total_reward: float = 0.0
    average_reward: float = 0.0
    confidence_score: float = 0.5
    timestamps: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)


class ContextualBandit:
    """
    Context-aware teaching-style selector.

    The original implementation stored the learner context but did not
    actually use it when selecting a style.

    This version combines:
    1. Learner-profile compatibility
    2. Historical reward
    3. Exploration
    """

    def __init__(
        self,
        styles: List[str],
        decay_factor: float = 0.95
    ):
        self.styles = styles
        self.decay_factor = decay_factor

        self.performance: Dict[str, StylePerformance] = {
            style: StylePerformance(style_name=style)
            for style in styles
        }

        # Performance for specific learner profiles.
        #
        # Example:
        # {
        #   "Active-Sensing-Visual-Sequential": {
        #       "Lecture": 0.41
        #   }
        # }
        self.context_rewards: Dict[str, Dict[str, List[float]]] = {}

        self.context_history: List[Dict] = []

    @staticmethod
    def _profile_key(profile: str) -> str:
        """Normalize the learner profile into a stable key."""
        if not profile:
            return "Unknown"

        return profile.strip()

    def select_style(
        self,
        context: Dict = None,
        compatibility_scores: Optional[Dict[str, float]] = None,
        exploration_rate: float = 0.08
    ) -> str:
        """
        Select a teaching style using learner context.

        compatibility_scores contains the ILS-based compatibility
        for each teaching style.
        """

        context = context or {}

        profile = self._profile_key(
            context.get("profile", "Unknown")
        )

        # ---------------------------------------------------------
        # Calculate a score for every teaching style
        # ---------------------------------------------------------

        scored_styles = []

        for style in self.styles:

            # ILS/profile compatibility
            compatibility = 0.0

            if compatibility_scores:
                compatibility = compatibility_scores.get(
                    style,
                    0.0
                )

            # Global historical reward
            global_reward = self.performance[
                style
            ].average_reward

            # Profile-specific historical reward
            profile_reward = 0.0

            if profile in self.context_rewards:
                rewards = self.context_rewards[profile].get(
                    style,
                    []
                )

                if rewards:
                    profile_reward = sum(rewards) / len(rewards)

            # -------------------------------------------------
            # Cold-start logic
            # -------------------------------------------------
            #
            # When there is no historical data, compatibility
            # should dominate.
            #
            # Once the system has experience, learned reward
            # becomes increasingly important.
            # -------------------------------------------------

            total_pulls = sum(
                p.total_pulls
                for p in self.performance.values()
            )

            if total_pulls < 10:
                compatibility_weight = 0.75
                profile_reward_weight = 0.15
                global_reward_weight = 0.10
            else:
                compatibility_weight = 0.45
                profile_reward_weight = 0.35
                global_reward_weight = 0.20

            score = (
                compatibility * compatibility_weight
                + profile_reward * profile_reward_weight
                + global_reward * global_reward_weight
            )

            # Small random exploration.
            if random.random() < exploration_rate:
                score += random.uniform(0.0, 0.10)

            scored_styles.append(
                (style, score)
            )

        # ---------------------------------------------------------
        # Select highest-scoring style
        # ---------------------------------------------------------

        selected_style = max(
            scored_styles,
            key=lambda item: item[1]
        )[0]

        # Store context for transparency/debugging.
        self.context_history.append(
            {
                "selected_style": selected_style,
                "context": context,
                "scores": dict(scored_styles)
            }
        )

        return selected_style

    def update_reward(
        self,
        style: str,
        reward: float,
        context: Optional[Dict] = None,
        decay: bool = True
    ):
        """Update both global and learner-context performance."""

        if style not in self.performance:
            return

        perf = self.performance[style]

        perf.total_pulls += 1

        if decay and len(perf.rewards) > 0:
            perf.rewards = [
                r * self.decay_factor
                for r in perf.rewards
            ]

            perf.total_reward = sum(
                perf.rewards
            )

        perf.rewards.append(reward)
        perf.total_reward += reward

        perf.average_reward = (
            perf.total_reward /
            perf.total_pulls
        )

        # ---------------------------------------------------------
        # Confidence score
        # ---------------------------------------------------------

        total_pulls = sum(
            p.total_pulls
            for p in self.performance.values()
        )

        exploration_bonus = math.sqrt(
            2 * math.log(
                max(1, total_pulls)
            ) /
            max(1, perf.total_pulls)
        )

        perf.confidence_score = min(
            1.0,
            max(
                0.0,
                perf.average_reward
                + 0.25 * exploration_bonus
            )
        )

        # ---------------------------------------------------------
        # Store profile-specific reward
        # ---------------------------------------------------------

        if context:
            profile = self._profile_key(
                context.get("profile", "Unknown")
            )

            if profile not in self.context_rewards:
                self.context_rewards[profile] = {}

            if style not in self.context_rewards[profile]:
                self.context_rewards[profile][style] = []

            self.context_rewards[profile][style].append(
                reward
            )

    def get_style_statistics(self) -> Dict[str, Dict]:
        """Return global statistics for every style."""

        return {
            style: {
                "average_reward": perf.average_reward,
                "total_pulls": perf.total_pulls,
                "confidence_score": perf.confidence_score,
            }
            for style, perf in self.performance.items()
        }


class StyleSelector:
    """
    Selects teaching styles using:
    - ILS learner profile
    - teaching-style compatibility
    - historical performance
    - contextual bandit exploration
    """

    TEACHING_STYLES = [
        "Lecture",
        "Project Method",
    ]

    # -------------------------------------------------------------
    # ILS compatibility map
    #
    # These correspond to the teaching-style descriptions already
    # defined in learner_profiling.py.
    # -------------------------------------------------------------

    STYLE_PREFERENCES = {

        "Lecture": [
            "Reflective",
            "Verbal",
            "Sequential",
        ],

        "Project Method": [
            "Active",
            "Sensing",
            "Sequential",
        ],

    }

    def __init__(self):
        self.bandit = ContextualBandit(
            self.TEACHING_STYLES
        )

    # -------------------------------------------------------------
    # Extract the four ILS dimensions
    # -------------------------------------------------------------

    @staticmethod
    def _get_profile_preferences(
        profile: str
    ) -> List[str]:
        """
        Convert:

        Active-Sensing-Visual-Sequential

        into:

        ["Active", "Sensing", "Visual", "Sequential"]
        """

        if not profile:
            return []

        valid_preferences = {
            "Active",
            "Reflective",
            "Sensing",
            "Intuitive",
            "Visual",
            "Verbal",
            "Sequential",
            "Global",
        }

        parts = [
            part.strip()
            for part in profile.split("-")
        ]

        return [
            part
            for part in parts
            if part in valid_preferences
        ]

    # -------------------------------------------------------------
    # Calculate compatibility between learner and teaching style
    # -------------------------------------------------------------

    def get_compatibility_scores(
        self,
        profile: str
    ) -> Dict[str, float]:
        """
        Calculate ILS compatibility for every teaching style.

        Returns values between 0 and 1.
        """

        preferences = self._get_profile_preferences(
            profile
        )

        scores = {}

        for style in self.TEACHING_STYLES:

            preferred_dimensions = (
                self.STYLE_PREFERENCES.get(
                    style,
                    []
                )
            )

            if not preferred_dimensions:
                scores[style] = 0.0
                continue

            matches = sum(
                1
                for preference in preferences
                if preference in preferred_dimensions
            )

            scores[style] = (
                matches /
                len(preferred_dimensions)
            )

        return scores

    # -------------------------------------------------------------
    # Select style for learner
    # -------------------------------------------------------------

    def select_style_for_learner(
        self,
        profile: str,
        topic: str,
        quiz_score: Optional[float] = None,
        time_on_task: Optional[float] = None,
        re_reads: Optional[int] = None,
        current_style_index: Optional[int] = None
    ) -> str:

        context = {
            "profile": profile,
            "topic": topic,
            "quiz_score": (
                quiz_score
                if quiz_score is not None
                else 0.5
            ),
            "time_on_task": (
                time_on_task
                if time_on_task is not None
                else 0.5
            ),
            "re_reads": (
                re_reads
                if re_reads is not None
                else 0
            ),
        }

        # ---------------------------------------------------------
        # IMPORTANT:
        # Actually calculate ILS compatibility.
        # ---------------------------------------------------------

        compatibility_scores = (
            self.get_compatibility_scores(
                profile
            )
        )

        total_pulls = sum(
            p.total_pulls
            for p in self.bandit.performance.values()
        )

        if total_pulls < 10:
            exploration_rate = 0.05
        else:
            exploration_rate = 0.08

        selected_style = self.bandit.select_style(
            context=context,
            compatibility_scores=compatibility_scores,
            exploration_rate=exploration_rate
        )

        return selected_style

    # -------------------------------------------------------------
    # Record feedback
    # -------------------------------------------------------------

    def record_session_feedback(
        self,
        style: str,
        quiz_score: float,
        time_on_task: float,
        re_reads: int,
        satisfaction_rating: Optional[float] = None
    ):
        """
        Record learner feedback.

        Uses the most recent context associated with the selected
        style so the reward can also be associated with the learner
        profile.
        """

        reward = self._calculate_reward(
            quiz_score,
            time_on_task,
            re_reads,
            satisfaction_rating
        )

        # Find the most recent context for this style.
        context = None

        for history_item in reversed(
            self.bandit.context_history
        ):
            if history_item["selected_style"] == style:
                context = history_item["context"]
                break

        self.bandit.update_reward(
            style=style,
            reward=reward,
            context=context
        )

    # -------------------------------------------------------------
    # Reward calculation
    # -------------------------------------------------------------

    @staticmethod
    def _calculate_reward(
        quiz_score: float,
        time_on_task: float,
        re_reads: int,
        satisfaction_rating: Optional[float] = None
    ) -> float:

        quiz_component = quiz_score * 0.4

        if time_on_task < 10:

            time_component = (
                time_on_task / 10
            ) * 0.2

        elif time_on_task > 90:

            time_component = (
                (180 - time_on_task) / 90
            ) * 0.2

        else:

            time_component = 0.2

        re_reads_component = (
            max(
                0,
                1 - re_reads / 5
            ) * 0.2
        )

        if satisfaction_rating is not None:

            satisfaction_component = (
                (satisfaction_rating - 1)
                / 4
                * 0.2
            )

        else:

            satisfaction_component = 0.1

        total_reward = (
            quiz_component
            + time_component
            + re_reads_component
            + satisfaction_component
        )

        return min(
            1.0,
            max(0.0, total_reward)
        )

    # -------------------------------------------------------------
    # Recommendations
    # -------------------------------------------------------------

    def get_style_recommendations(
        self,
        profile: Optional[str] = None
    ) -> List[Dict]:

        stats = self.bandit.get_style_statistics()

        compatibility_scores = {}

        if profile:
            compatibility_scores = (
                self.get_compatibility_scores(
                    profile
                )
            )

        recommendations = []

        for style in self.TEACHING_STYLES:

            recommendations.append(
                {
                    "style": style,

                    "average_reward":
                        stats[style][
                            "average_reward"
                        ],

                    "confidence_score":
                        stats[style][
                            "confidence_score"
                        ],

                    "total_attempts":
                        stats[style][
                            "total_pulls"
                        ],

                    "profile_compatibility":
                        compatibility_scores.get(
                            style,
                            0.0
                        ),
                }
            )

        # If profile is available, sort according to
        # learner compatibility first.
        if profile:

            recommendations.sort(
                key=lambda x: (
                    x["profile_compatibility"],
                    x["confidence_score"]
                ),
                reverse=True
            )

        else:

            recommendations.sort(
                key=lambda x:
                    x["confidence_score"],
                reverse=True
            )

        return recommendations

    # -------------------------------------------------------------
    # Reset
    # -------------------------------------------------------------

    def reset_for_new_topic(self):
        """
        Reset bandit performance for a completely new topic.
        """

        self.bandit = ContextualBandit(
            self.TEACHING_STYLES
        )
