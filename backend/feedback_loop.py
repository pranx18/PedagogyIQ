"""
Feedback Loop & Continuous Adaptation Module
Processes learning feedback and adapts the system for personalization.
"""

from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime


@dataclass
class LearningFeedback:
    """Represents feedback from a learning session"""
    quiz_score: float  # 0-1
    time_on_task: float  # minutes
    re_reads: int  # number of times content was reread
    engagement_level: Optional[float] = None  # 1-5
    satisfaction_rating: Optional[float] = None  # 1-5
    style_effectiveness: Optional[float] = None  # 1-5
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()


class AdaptationEngine:
    """
    Processes feedback and adapts learning experience.
    Implements Bayesian belief update and multi-armed bandit optimization.
    """
    
    def __init__(self):
        """Initialize adaptation engine"""
        self.feedback_history = []
        self.style_effectiveness = {}  # style -> effectiveness score
        self.learner_mastery_estimates = {}  # concept -> estimated mastery
    
    def process_feedback(self, feedback: LearningFeedback, 
                        current_style: str,
                        topic: str) -> Dict:
        """
        Process learning feedback and generate adaptation recommendations.
        
        Args:
            feedback: LearningFeedback object
            current_style: Teaching style used
            topic: Topic covered
            
        Returns:
            Adaptation recommendations
        """
        # Store feedback
        self.feedback_history.append({
            "feedback": feedback,
            "style": current_style,
            "topic": topic,
        })
        
        # Update style effectiveness estimate
        self._update_style_effectiveness(current_style, feedback)
        
        # Analyze learning patterns
        patterns = self._analyze_learning_patterns(feedback)
        
        # Generate recommendations
        recommendations = self._generate_adaptations(feedback, current_style, patterns)
        
        return recommendations
    
    def _update_style_effectiveness(self, style: str, feedback: LearningFeedback):
        """Update effectiveness estimate for a teaching style"""
        if style not in self.style_effectiveness:
            self.style_effectiveness[style] = {
                "score_sum": 0,
                "count": 0,
                "average": 0.5,
            }
        
        stats = self.style_effectiveness[style]
        
        # Calculate style effectiveness score
        effectiveness = self._calculate_effectiveness_score(feedback)
        
        # Update running average (Bayesian-like update)
        stats["score_sum"] += effectiveness
        stats["count"] += 1
        stats["average"] = stats["score_sum"] / stats["count"]
    
    @staticmethod
    def _calculate_effectiveness_score(feedback: LearningFeedback) -> float:
        """
        Calculate overall effectiveness score from feedback.
        
        Factors:
        - Quiz score (40%): Higher is better
        - Time efficiency (20%): Moderate time is optimal
        - Re-reads (20%): Fewer is better (indicates better understanding)
        - Satisfaction (20%): Higher is better
        
        Returns:
            Score from 0-1
        """
        # Quiz component
        quiz_component = feedback.quiz_score * 0.4
        
        # Time efficiency component
        # Optimal: 30-60 minutes per session
        if feedback.time_on_task < 10:
            time_component = (feedback.time_on_task / 10) * 0.2
        elif feedback.time_on_task > 90:
            time_component = max(0, (180 - feedback.time_on_task) / 90) * 0.2
        else:
            time_component = 0.2
        
        # Re-reads component
        # Penalize excessive re-reads (more than 2-3)
        re_reads_component = max(0, 1 - feedback.re_reads / 5) * 0.2
        
        # Satisfaction component
        satisfaction_component = 0.0
        if feedback.satisfaction_rating:
            satisfaction_component = ((feedback.satisfaction_rating - 1) / 4) * 0.2
        else:
            satisfaction_component = 0.1  # Default neutral
        
        total = quiz_component + time_component + re_reads_component + satisfaction_component
        return min(1.0, max(0.0, total))
    
    def _analyze_learning_patterns(self, feedback: LearningFeedback) -> Dict:
        """Analyze learning patterns from feedback"""
        patterns = {
            "learning_efficiency": "good" if feedback.time_on_task < 60 else "slow",
            "understanding_depth": "deep" if feedback.re_reads <= 1 else "surface",
            "comprehension": "high" if feedback.quiz_score > 0.7 else "low" if feedback.quiz_score < 0.5 else "medium",
            "engagement": "high" if feedback.engagement_level and feedback.engagement_level >= 4 else "low",
        }
        return patterns
    
    def _generate_adaptations(self, feedback: LearningFeedback,
                             current_style: str,
                             patterns: Dict) -> Dict:
        """Generate adaptation recommendations"""
        adaptations = {
            "style_change_recommended": False,
            "next_style": current_style,
            "content_adjustments": [],
            "pacing_adjustment": "maintain",
            "difficulty_adjustment": "maintain",
        }
        
        # Analyze quiz score and recommend difficulty adjustment
        if feedback.quiz_score < 0.5:
            adaptations["difficulty_adjustment"] = "decrease"
            adaptations["content_adjustments"].append("Review prerequisites")
        elif feedback.quiz_score > 0.85:
            adaptations["difficulty_adjustment"] = "increase"
            adaptations["content_adjustments"].append("Introduce advanced topics")
        
        # Analyze time on task and recommend pacing
        if feedback.time_on_task < 15:
            adaptations["pacing_adjustment"] = "slower"
            adaptations["content_adjustments"].append("Increase lesson depth")
        elif feedback.time_on_task > 90:
            adaptations["pacing_adjustment"] = "faster"
            adaptations["content_adjustments"].append("Streamline content")
        
        # Check re-reads for comprehension issues
        if feedback.re_reads > 3:
            adaptations["style_change_recommended"] = True
            adaptations["next_style"] = self._recommend_alternative_style(current_style)
            adaptations["content_adjustments"].append("Try different teaching style")
        
        # Check satisfaction for engagement issues
        if feedback.satisfaction_rating and feedback.satisfaction_rating < 3:
            adaptations["style_change_recommended"] = True
            adaptations["next_style"] = self._recommend_alternative_style(current_style)
            adaptations["content_adjustments"].append("Switch to more engaging style")
        
        return adaptations
    
    def _recommend_alternative_style(self, current_style: str) -> str:
        """Recommend an alternative teaching style"""
        style_alternatives = {
            "Lecture": "Project Method",
            "Project Method": "Lecture",
        }
        
        return style_alternatives.get(current_style, "Lecture")
    
    def get_learner_profile_update(self) -> Dict:
        """
        Generate profile update based on accumulated feedback.
        
        Returns:
            Profile updates for learner preferences
        """
        if not self.feedback_history:
            return {}
        
        # Calculate average metrics
        total_quiz_score = sum(f["feedback"].quiz_score for f in self.feedback_history)
        avg_quiz_score = total_quiz_score / len(self.feedback_history)
        
        total_time = sum(f["feedback"].time_on_task for f in self.feedback_history)
        avg_time = total_time / len(self.feedback_history)
        
        # Find most effective style
        if self.style_effectiveness:
            best_style = max(
                self.style_effectiveness.items(),
                key=lambda x: x[1]["average"]
            )
            best_style_name = best_style[0]
            best_style_effectiveness = best_style[1]["average"]
        else:
            best_style_name = None
            best_style_effectiveness = 0.0
        
        return {
            "average_quiz_score": avg_quiz_score,
            "average_session_time": avg_time,
            "preferred_style": best_style_name,
            "style_effectiveness": best_style_effectiveness,
            "total_sessions": len(self.feedback_history),
            "adaptation_needed": avg_quiz_score < 0.6,
        }


class ContinuousImprovementEngine:
    """Tracks system performance and suggests improvements"""
    
    def __init__(self):
        """Initialize improvement engine"""
        self.session_metrics = []
    
    def track_session(self, session_id: str, metrics: Dict):
        """
        Track a learning session for analysis.
        
        Args:
            session_id: Unique session identifier
            metrics: Session metrics dict
        """
        self.session_metrics.append({
            "session_id": session_id,
            "metrics": metrics,
            "timestamp": datetime.utcnow(),
        })
    
    def get_system_health(self) -> Dict:
        """
        Analyze overall system performance.
        
        Returns:
            System health metrics
        """
        if not self.session_metrics:
            return {"status": "no_data"}
        
        recent_sessions = self.session_metrics[-10:]  # Last 10 sessions
        
        avg_score = sum(s["metrics"].get("quiz_score", 0) for s in recent_sessions) / len(recent_sessions)
        avg_time = sum(s["metrics"].get("time_on_task", 0) for s in recent_sessions) / len(recent_sessions)
        
        health_status = "good" if avg_score > 0.65 else "needs_improvement" if avg_score > 0.45 else "poor"
        
        return {
            "status": health_status,
            "average_score": avg_score,
            "average_session_time": avg_time,
            "total_sessions": len(self.session_metrics),
            "recent_trend": "improving" if avg_score > 0.5 else "declining",
        }
    
    def get_recommendations_for_improvement(self) -> Dict:
        """Get system recommendations for improvement"""
        health = self.get_system_health()
        
        recommendations = []
        
        if health["status"] == "poor":
            recommendations.append("Content difficulty is too high - recommend starting with easier concepts")
            recommendations.append("Consider revisiting learner profile to ensure proper style matching")
        elif health["status"] == "needs_improvement":
            recommendations.append("Quiz scores suggest need for more practice")
            recommendations.append("Consider providing more worked examples")
        
        if health["average_session_time"] > 90:
            recommendations.append("Sessions are running long - content might be too dense")
        elif health["average_session_time"] < 10:
            recommendations.append("Sessions are very short - content might be too shallow")
        
        return {
            "recommendations": recommendations,
            "priority_level": "high" if health["status"] == "poor" else "medium" if health["status"] == "needs_improvement" else "low",
        }
