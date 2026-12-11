"""
Knowledge Graph Module
Manages concept relationships, prerequisites, and mastery tracking.
"""

from typing import Dict, List, Tuple, Optional
import networkx as nx


class KnowledgeGraph:
    """Represents domain knowledge as a directed acyclic graph (DAG)"""
    
    # Predefined concept graphs for common topics
    TOPIC_GRAPHS = {
        "Python Programming": [
            ("Variables", []),
            ("Functions", ["Variables"]),
            ("Conditionals", ["Variables"]),
            ("Loops", ["Conditionals"]),
            ("Lists", ["Variables"]),
            ("Dictionaries", ["Lists"]),
            ("Recursion", ["Functions", "Conditionals"]),
            ("File Handling", ["Functions"]),
            ("Classes", ["Functions", "Variables"]),
            ("Inheritance", ["Classes"]),
            ("Exception Handling", ["Functions"]),
            ("Decorators", ["Functions"]),
            ("Generators", ["Functions", "Loops"]),
            ("Lambda Functions", ["Functions"]),
            ("List Comprehension", ["Lists", "Loops"]),
        ],
        "Data Structures": [
            ("Arrays", []),
            ("Linked Lists", ["Arrays"]),
            ("Stacks", ["Arrays"]),
            ("Queues", ["Arrays"]),
            ("Binary Trees", ["Linked Lists"]),
            ("Binary Search Trees", ["Binary Trees"]),
            ("Heaps", ["Binary Trees"]),
            ("Graphs", ["Linked Lists"]),
            ("Hash Tables", ["Arrays"]),
            ("Tries", ["Trees"]),
        ],
        "Web Development": [
            ("HTML Basics", []),
            ("CSS Basics", ["HTML Basics"]),
            ("JavaScript Basics", []),
            ("DOM Manipulation", ["JavaScript Basics", "HTML Basics"]),
            ("Async/Await", ["JavaScript Basics"]),
            ("REST API", ["JavaScript Basics"]),
            ("React Basics", ["JavaScript Basics", "DOM Manipulation"]),
            ("React Hooks", ["React Basics"]),
            ("State Management", ["React Basics"]),
            ("Backend Basics", ["REST API"]),
            ("Databases", ["Backend Basics"]),
        ],
        "Machine Learning": [
            ("Linear Algebra", []),
            ("Calculus", []),
            ("Probability & Statistics", ["Calculus"]),
            ("Supervised Learning", ["Linear Algebra", "Probability & Statistics"]),
            ("Unsupervised Learning", ["Linear Algebra", "Probability & Statistics"]),
            ("Neural Networks", ["Calculus", "Linear Algebra"]),
            ("Deep Learning", ["Neural Networks"]),
            ("NLP Basics", ["Deep Learning"]),
            ("Computer Vision", ["Deep Learning"]),
            ("Reinforcement Learning", ["Probability & Statistics"]),
        ],
    }
    
    def __init__(self, topic: str = None):
        """
        Initialize knowledge graph for a topic.
        
        Args:
            topic: Topic name to load predefined graph (or create empty graph)
        """
        self.graph = nx.DiGraph()
        self.topic = topic
        
        if topic and topic in self.TOPIC_GRAPHS:
            self._load_predefined_graph(topic)
    
    def _load_predefined_graph(self, topic: str):
        """Load predefined concept graph for a topic"""
        concepts = self.TOPIC_GRAPHS[topic]
        
        for concept_name, prerequisites in concepts:
            self.graph.add_node(concept_name)
            for prereq in prerequisites:
                self.graph.add_edge(prereq, concept_name)
    
    def add_concept(self, concept_name: str, prerequisites: List[str] = None):
        """Add a concept to the graph"""
        if prerequisites is None:
            prerequisites = []
        
        self.graph.add_node(concept_name)
        for prereq in prerequisites:
            if self.graph.has_node(prereq):
                self.graph.add_edge(prereq, concept_name)
    
    def get_prerequisites(self, concept: str) -> List[str]:
        """Get immediate prerequisites for a concept"""
        return list(self.graph.predecessors(concept))
    
    def get_dependents(self, concept: str) -> List[str]:
        """Get concepts that depend on this concept"""
        return list(self.graph.successors(concept))
    
    def get_all_prerequisites(self, concept: str) -> List[str]:
        """Get all prerequisites recursively"""
        return list(nx.ancestors(self.graph, concept))
    
    def get_all_dependents(self, concept: str) -> List[str]:
        """Get all dependent concepts recursively"""
        return list(nx.descendants(self.graph, concept))
    
    def get_learning_path(self, target_concept: str) -> List[str]:
        """Get optimal learning path to reach a concept"""
        try:
            # Topological sort to get all prerequisites in order
            all_prereqs = nx.algorithms.dag.topological_sort(
                self.graph.subgraph(self.get_all_prerequisites(target_concept) | {target_concept})
            )
            return list(all_prereqs)
        except:
            return [target_concept]
    
    def get_concepts(self) -> List[str]:
        """Get all concepts in the graph"""
        return list(self.graph.nodes())
    
    def get_graph_structure(self) -> Dict:
        """Get graph structure as dictionary for visualization"""
        nodes = []
        edges = []
        
        for node in self.graph.nodes():
            nodes.append({"id": node, "label": node})
        
        for edge in self.graph.edges():
            edges.append({"source": edge[0], "target": edge[1]})
        
        return {"nodes": nodes, "edges": edges}


class MasteryTracker:
    """Tracks learner's mastery of concepts"""
    
    def __init__(self):
        """Initialize mastery tracker"""
        self.mastery_scores: Dict[str, float] = {}  # concept -> mastery (0-1)
        self.attempt_counts: Dict[str, int] = {}
        self.correct_attempts: Dict[str, int] = {}
    
    def record_attempt(self, concept: str, correct: bool):
        """Record a quiz attempt for a concept"""
        if concept not in self.attempt_counts:
            self.attempt_counts[concept] = 0
            self.correct_attempts[concept] = 0
            self.mastery_scores[concept] = 0.0
        
        self.attempt_counts[concept] += 1
        if correct:
            self.correct_attempts[concept] += 1
        
        # Update mastery score (simple approach: percentage correct)
        self.mastery_scores[concept] = (
            self.correct_attempts[concept] / self.attempt_counts[concept]
        )
    
    def get_mastery(self, concept: str) -> float:
        """Get current mastery score for a concept (0-1)"""
        return self.mastery_scores.get(concept, 0.0)
    
    def get_mastery_report(self) -> Dict[str, Dict]:
        """Get mastery report for all concepts"""
        return {
            concept: {
                "mastery_score": self.mastery_scores[concept],
                "attempts": self.attempt_counts[concept],
                "correct": self.correct_attempts[concept],
            }
            for concept in self.attempt_counts
        }
    
    def get_concepts_ready_for_learning(self, graph: KnowledgeGraph, 
                                        concept: str, 
                                        mastery_threshold: float = 0.7) -> bool:
        """
        Check if prerequisites for a concept are sufficiently mastered.
        
        Args:
            graph: KnowledgeGraph object
            concept: Target concept
            mastery_threshold: Minimum mastery score required (0-1)
            
        Returns:
            True if all prerequisites meet threshold
        """
        prerequisites = graph.get_prerequisites(concept)
        for prereq in prerequisites:
            if self.get_mastery(prereq) < mastery_threshold:
                return False
        return True
    
    def get_next_recommended_concepts(self, graph: KnowledgeGraph,
                                      mastery_threshold: float = 0.7) -> List[str]:
        """Get list of concepts ready to learn next"""
        ready_concepts = []
        
        for concept in graph.get_concepts():
            if self.get_concepts_ready_for_learning(graph, concept, mastery_threshold):
                # Only recommend if not already mastered
                if self.get_mastery(concept) < mastery_threshold:
                    ready_concepts.append(concept)
        
        return ready_concepts


class ConceptSimilarity:
    """Calculates similarity between concepts for personalization"""
    
    @staticmethod
    def calculate_structural_similarity(graph: KnowledgeGraph, 
                                       concept1: str, 
                                       concept2: str) -> float:
        """
        Calculate similarity based on position in knowledge graph.
        Similar difficulty and prerequisites suggest similar content.
        """
        if concept1 not in graph.get_concepts() or concept2 not in graph.get_concepts():
            return 0.0
        
        # Get prerequisites
        prereqs1 = set(graph.get_prerequisites(concept1))
        prereqs2 = set(graph.get_prerequisites(concept2))
        
        if len(prereqs1 | prereqs2) == 0:
            return 1.0 if prereqs1 == prereqs2 else 0.0
        
        # Jaccard similarity
        intersection = len(prereqs1 & prereqs2)
        union = len(prereqs1 | prereqs2)
        
        return intersection / union
