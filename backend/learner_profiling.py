"""
Learner Profiling Module
Implements ILS (Index of Learning Styles) questionnaire and profile generation.
"""

from typing import List, Dict, Tuple
from enum import Enum


class Dimension(str, Enum):
    """ILS dimensions"""
    ACTIVE_REFLECTIVE = "AR"
    SENSING_INTUITIVE = "SI"
    VISUAL_VERBAL = "VV"
    SEQUENTIAL_GLOBAL = "SG"


class ILSProfile:
    """Represents a learner's ILS profile"""
    
    # Dimension ranges (0-11 scale on each side)
    DIMENSIONS = {
        "AR": ("Active", "Reflective", "Active / Reflective"),
        "SI": ("Sensing", "Intuitive", "Sensing / Intuitive"),
        "VV": ("Visual", "Verbal", "Visual / Verbal"),
        "SG": ("Sequential", "Global", "Sequential / Global"),
    }
    
    def __init__(self, ar: float, si: float, vv: float, sg: float):
        """
        Initialize ILS profile with dimension scores.
        
        Args:
            ar: Active-Reflective score (-11 to 11, negative=Active, positive=Reflective)
            si: Sensing-Intuitive score (-11 to 11, negative=Sensing, positive=Intuitive)
            vv: Visual-Verbal score (-11 to 11, negative=Visual, positive=Verbal)
            sg: Sequential-Global score (-11 to 11, negative=Sequential, positive=Global)
        """
        self.ar = ar
        self.si = si
        self.vv = vv
        self.sg = sg
    
    def get_profile_string(self) -> str:
        """Return profile as formatted string"""
        ar_label = "Active" if self.ar < 0 else "Reflective"
        si_label = "Sensing" if self.si < 0 else "Intuitive"
        vv_label = "Visual" if self.vv < 0 else "Verbal"
        sg_label = "Sequential" if self.sg < 0 else "Global"
        
        return f"{ar_label}-{si_label}-{vv_label}-{sg_label}"
    
    def get_normalized_scores(self) -> Dict[str, float]:
        """Return normalized scores (0-1 scale)"""
        return {
            "AR": (self.ar + 11) / 22,  # Convert from [-11, 11] to [0, 1]
            "SI": (self.si + 11) / 22,
            "VV": (self.vv + 11) / 22,
            "SG": (self.sg + 11) / 22,
        }
    
    def get_strength_descriptions(self) -> Dict[str, str]:
        """Get descriptive strength for each dimension"""
        descriptions = {}
        for dim_key, (pole1, pole2, full_name) in self.DIMENSIONS.items():
            if dim_key == "AR":
                score = self.ar
            elif dim_key == "SI":
                score = self.si
            elif dim_key == "VV":
                score = self.vv
            else:  # SG
                score = self.sg
            
            strength = abs(score)
            if strength < 3:
                strength_label = "Fairly Balanced"
            elif strength < 5:
                strength_label = "Moderate"
            else:
                strength_label = "Strong"
            
            descriptions[dim_key] = f"{strength_label} {full_name}"
        
        return descriptions


class ILSProfiler:
    """Calculates ILS profile from questionnaire responses"""
    
    # The 44 ILS questions mapped to dimensions
    ILS_QUESTIONS = [
        {"id": 1, "dimension": "AR"},
        {"id": 2, "dimension": "SI"},
        {"id": 3, "dimension": "VV"},
        {"id": 4, "dimension": "SG"},
        {"id": 5, "dimension": "AR"},
        {"id": 6, "dimension": "SI"},
        {"id": 7, "dimension": "VV"},
        {"id": 8, "dimension": "SG"},
        {"id": 9, "dimension": "AR"},
        {"id": 10, "dimension": "SI"},
        {"id": 11, "dimension": "VV"},
        {"id": 12, "dimension": "SG"},
        {"id": 13, "dimension": "AR"},
        {"id": 14, "dimension": "SI"},
        {"id": 15, "dimension": "VV"},
        {"id": 16, "dimension": "SG"},
        {"id": 17, "dimension": "AR"},
        {"id": 18, "dimension": "SI"},
        {"id": 19, "dimension": "VV"},
        {"id": 20, "dimension": "SG"},
        {"id": 21, "dimension": "AR"},
        {"id": 22, "dimension": "SI"},
        {"id": 23, "dimension": "VV"},
        {"id": 24, "dimension": "SG"},
        {"id": 25, "dimension": "AR"},
        {"id": 26, "dimension": "SI"},
        {"id": 27, "dimension": "VV"},
        {"id": 28, "dimension": "SG"},
        {"id": 29, "dimension": "AR"},
        {"id": 30, "dimension": "SI"},
        {"id": 31, "dimension": "VV"},
        {"id": 32, "dimension": "SG"},
        {"id": 33, "dimension": "AR"},
        {"id": 34, "dimension": "SI"},
        {"id": 35, "dimension": "VV"},
        {"id": 36, "dimension": "SG"},
        {"id": 37, "dimension": "AR"},
        {"id": 38, "dimension": "SI"},
        {"id": 39, "dimension": "VV"},
        {"id": 40, "dimension": "SG"},
        {"id": 41, "dimension": "AR"},
        {"id": 42, "dimension": "SI"},
        {"id": 43, "dimension": "VV"},
        {"id": 44, "dimension": "SG"},
    ]
    
    @staticmethod
    def calculate_profile(answers: List[int]) -> ILSProfile:
        """
        Calculate ILS profile from quiz answers.
        
        Args:
            answers: List of 44 binary answers (0=a, 1=b)
            
        Returns:
            ILSProfile object with calculated scores
        """
        if len(answers) != 44:
            raise ValueError(f"Expected 44 answers, got {len(answers)}")
        
        # Initialize counters for each dimension
        dim_counts = {"AR": 0, "SI": 0, "VV": 0, "SG": 0}
        
        # Count 'a' answers (negative pole) for each dimension
        for i, answer in enumerate(answers):
            if answer == 0:  # Answer 'a' selected
                dimension = ILSProfiler.ILS_QUESTIONS[i]["dimension"]
                dim_counts[dimension] += 1
        
        # Convert counts to scores (-11 to 11)
        # Each dimension has 11 questions
        # If all 'a' answers: -11 (extreme pole 1)
        # If all 'b' answers: +11 (extreme pole 2)
        ar_score = (dim_counts["AR"] - 5.5) * 2  # Convert to [-11, 11]
        si_score = (dim_counts["SI"] - 5.5) * 2
        vv_score = (dim_counts["VV"] - 5.5) * 2
        sg_score = (dim_counts["SG"] - 5.5) * 2
        
        return ILSProfile(ar_score, si_score, vv_score, sg_score)
    
    @staticmethod
    def interpret_profile(profile: ILSProfile) -> Dict[str, str]:
        """Get interpretations for each dimension"""
        interpretations = {
            "AR": (
                "Active: Tend to learn through experience and experimentation."
                if profile.ar < 0 else
                "Reflective: Prefer to think about things and learn through reflection."
            ),
            "SI": (
                "Sensing: Practical, focus on concrete details and facts."
                if profile.si < 0 else
                "Intuitive: Focus on possibilities, big picture, and theories."
            ),
            "VV": (
                "Visual: Prefer diagrams, graphs, maps, and visual representations."
                if profile.vv < 0 else
                "Verbal: Prefer written or spoken explanations."
            ),
            "SG": (
                "Sequential: Learn in linear steps, prefer orderly progression."
                if profile.sg < 0 else
                "Global: Learn by jumping around, understanding whole picture first."
            ),
        }
        return interpretations


class TeachingStyleMatcher:
    """Matches learner profiles to optimal teaching styles"""
    
    TEACHING_STYLES = [
        {
            "name": "Lecture",
            "best_for": ["Reflective", "Verbal", "Sequential"],
            "description": "Structured text explanation with clear headings and sub-points.",
            "reason": "Structured presentation suits reflective, sequential learners who prefer verbal information."
        },
        {
            "name": "Project Method",
            "best_for": ["Active", "Sensing", "Sequential"],
            "description": "End-to-end mini project with milestones.",
            "reason": "Hands-on project work with clear milestones suits active, sensing learners."
        },
    ]
    
    @staticmethod
    def recommend_styles(profile: ILSProfile, top_n: int = 3) -> List[Dict]:
        """
        Recommend teaching styles for a learner profile.
        
        Args:
            profile: ILSProfile object
            top_n: Number of recommendations to return
            
        Returns:
            List of recommended styles with scores
        """
        # Get learner's preferences
        preferences = [
            "Active" if profile.ar < 0 else "Reflective",
            "Sensing" if profile.si < 0 else "Intuitive",
            "Visual" if profile.vv < 0 else "Verbal",
            "Sequential" if profile.sg < 0 else "Global",
        ]
        
        # Score each teaching style
        scores = []
        for style in TeachingStyleMatcher.TEACHING_STYLES:
            matches = sum(1 for pref in style["best_for"] 
                         if pref in preferences or pref == "Balanced")
            score = matches / len([p for p in style["best_for"] if p != "Balanced"])
            scores.append({
                "name": style["name"],
                "description": style["description"],
                "reason": style["reason"],
                "score": score
            })
        
        # Sort by score and return top N
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_n]
