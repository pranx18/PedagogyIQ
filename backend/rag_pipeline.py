"""
RAG (Retrieval-Augmented Generation) Pipeline
Manages document storage, retrieval, and vector embeddings.
"""

import math
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


_FENCED_BLOCK = re.compile(r"(?ms)^```[^\n]*\n.*?^```\s*$")


def clean_learning_material(source_text: str) -> str:
    """Remove broken math markup and repair common line-break loss without flattening code."""
    text = str(source_text or "").replace("\r\n", "\n").replace("\r", "\n")
    # Restore statement boundaries commonly lost by PDF/text extraction.
    text = re.sub(r"(?i)(#[^\n]*?)(?=\b[A-Za-z_]\w*\.(?:append|extend|insert|pop)\s*\()", r"\1\n", text)
    text = re.sub(r"(?i)(#[^\n]*?)(?=\b[A-Za-z_]\w*\[[^\]\n]+\]\s*=)", r"\1\n", text)
    text = re.sub(r"(?<=\))(?=[ \t]*(?:print\s*\(|#\s*[A-Z]|[A-Za-z_]\w*\.(?:append|extend)\s*\())", "\n", text)
    text = re.sub(r"(?<=\])(?=[ \t]*(?:print\s*\(|#\s*[A-Z]|[A-Za-z_]\w*\[[^\]\n]+\]\s*=))", "\n", text)
    text = re.sub(r"(?<=[0-9])(?=print\s*\()", "\n", text)

    # Complete or broken display/inline math is not useful in this no-KaTeX tutor.
    text = re.sub(r"\\\[[\s\S]*?\\\]", " ", text)
    text = re.sub(r"\\\([\s\S]*?\\\)", " ", text)
    text = re.sub(r"\$\$[\s\S]*?\$\$", " ", text)
    text = re.sub(r"\$(?!\s)([^$\n]+)\$", " ", text)
    # An unmatched display-math opener means the rest is a truncated formula.
    text = re.sub(r"\\\[[\s\S]*\Z", "", text)
    text = re.sub(r"\\\([\s\S]*\Z", "", text)
    text = re.sub(r"\$\$[\s\S]*\Z", "", text)
    # Drop residual matrix/environment fragments, including tokens cut off mid-command.
    text = re.sub(r"(?im)^.*\\(?:begin|end)\{(?:bmatri(?:x)?|matrix|pmatrix|array)[^\n]*$", "", text)
    text = re.sub(r"(?m)^.*\\(?:frac|cdot|times|left|right)\b.*$", "", text)
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if text.count("```") % 2:
        text += "\n```"
    return text


def split_learning_material(source_text: str, max_chars: int = 1000) -> List[str]:
    """Split cleaned notes at paragraph, sentence, or line boundaries; keep fenced code intact."""
    text = clean_learning_material(source_text)
    if not text:
        return []
    chunks: List[str] = []
    cursor = 0
    for match in _FENCED_BLOCK.finditer(text):
        chunks.extend(_split_plain_material(text[cursor:match.start()], max_chars))
        chunks.append(match.group(0).strip())
        cursor = match.end()
    chunks.extend(_split_plain_material(text[cursor:], max_chars))
    return [chunk for chunk in chunks if chunk.strip()]


def _split_plain_material(text: str, max_chars: int) -> List[str]:
    chunks: List[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = paragraph.strip("\n")
        if not paragraph.strip():
            continue
        if len(paragraph) <= max_chars:
            chunks.append(paragraph)
            continue
        lines = paragraph.splitlines(keepends=True)
        current = ""
        for line in lines:
            if current and len(current) + len(line) > max_chars:
                chunks.append(current.rstrip("\n"))
                current = ""
            if len(line) > max_chars:
                # A very long line is kept whole so no token or code statement is cut.
                if current:
                    chunks.append(current.rstrip("\n"))
                    current = ""
                chunks.append(line.rstrip("\n"))
            else:
                current += line
        if current.strip():
            chunks.append(current.rstrip("\n"))
    return chunks


@dataclass
class Document:
    """Represents a document chunk"""
    id: str
    content: str
    topic: str
    source: Optional[str] = None
    embedding: Optional[List[float]] = None
    metadata: Dict = None


class SimpleEmbedder:
    """
    Simple embedding generator using TF-IDF style approach.
    In production, use sentence-transformers or OpenAI embeddings.
    """
    
    def __init__(self, vocab_size: int = 1000):
        """Initialize embedder"""
        self.vocab_size = vocab_size
        self.vocabulary = {}
        self.doc_frequency = {}
        self.idf = {}
    
    def _tokenize(self, text: str) -> List[str]:
        """Normalize punctuation so a query word matches its source form."""
        return re.findall(r"[a-z0-9_]+", text.lower())
    
    def _build_vocabulary(self, documents: List[str]):
        """Build vocabulary from documents"""
        word_count = {}
        for doc in documents:
            tokens = set(self._tokenize(doc))
            for token in tokens:
                word_count[token] = word_count.get(token, 0) + 1
        
        # Keep frequent terms and calculate inverse document frequency so
        # topic-specific words contribute more than words repeated everywhere.
        sorted_words = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
        self.vocabulary = {word: idx for idx, (word, _) in enumerate(sorted_words[:self.vocab_size])}
        self.doc_frequency = word_count
        document_count = max(1, len(documents))
        self.idf = {
            word: math.log(1 + document_count / (frequency + 1)) + 1
            for word, frequency in word_count.items()
            if word in self.vocabulary
        }
    
    def embed(self, text: str) -> List[float]:
        """
        Generate embedding for text.
        Returns TF-weighted vector.
        """
        if not self.vocabulary:
            return [0.0] * self.vocab_size
        
        tokens = self._tokenize(text)
        vector = [0.0] * self.vocab_size
        
        token_counts = {}
        for token in tokens:
            if token in self.vocabulary:
                token_counts[token] = token_counts.get(token, 0) + 1
        
        # TF-IDF weighting reduces the influence of common words.
        total_tokens = len(tokens)
        for token, count in token_counts.items():
            idx = self.vocabulary[token]
            vector[idx] = (count / max(1, total_tokens)) * self.idf.get(token, 1.0)
        
        # L2 normalization
        magnitude = math.sqrt(sum(v * v for v in vector))
        if magnitude > 0:
            vector = [v / magnitude for v in vector]
        
        return vector
    
    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(v * v for v in vec1))
        magnitude2 = math.sqrt(sum(v * v for v in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)


class DocumentStore:
    """Stores and retrieves documents"""
    
    def __init__(self):
        """Initialize document store"""
        self.documents: Dict[str, Document] = {}
        self.embedder = SimpleEmbedder()
        self.index_built = False
    
    def add_document(self, doc_id: str, content: str, topic: str, 
                     source: Optional[str] = None) -> Document:
        """
        Add document to store.
        
        Args:
            doc_id: Unique document identifier
            content: Document content
            topic: Topic the document covers
            source: Optional source (file name, URL, etc.)
            
        Returns:
            Document object
        """
        doc = Document(
            id=doc_id,
            content=content,
            topic=topic,
            source=source
        )
        self.documents[doc_id] = doc
        self.index_built = False
        return doc

    def remove_documents(self, topic: str, source: str) -> None:
        """Remove prior chunks for a replaceable source and invalidate the index."""
        stale_ids = [
            doc_id for doc_id, doc in self.documents.items()
            if doc.topic == topic and doc.source == source
        ]
        for doc_id in stale_ids:
            del self.documents[doc_id]
        if stale_ids:
            self.index_built = False
    
    def build_index(self):
        """Build embeddings for all documents"""
        if not self.documents:
            return
        
        # Build vocabulary from all documents
        all_texts = [doc.content for doc in self.documents.values()]
        self.embedder._build_vocabulary(all_texts)
        
        # Generate embeddings
        for doc in self.documents.values():
            doc.embedding = self.embedder.embed(doc.content)
        
        self.index_built = True
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        topic: Optional[str] = None,
        min_score: float = 0.08,
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve most relevant documents for query.
        
        Args:
            query: Search query
            top_k: Number of documents to return
            topic: Optional filter by topic
            
        Returns:
            List of (document, similarity_score) tuples sorted by relevance
        """
        if not self.index_built:
            self.build_index()
        
        query_embedding = self.embedder.embed(query)
        
        # Calculate similarity for all documents
        similarities = []
        for doc in self.documents.values():
            if topic and doc.topic != topic:
                continue
            
            if doc.embedding:
                similarity = SimpleEmbedder.cosine_similarity(query_embedding, doc.embedding)
                similarities.append((doc, similarity))
        
        # Ignore unrelated and zero-overlap chunks instead of returning
        # arbitrary documents as if they were useful evidence.
        similarities = [(doc, score) for doc, score in similarities if score >= min_score]
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_by_topic(self, topic: str) -> List[Document]:
        """Get all documents for a topic"""
        return [doc for doc in self.documents.values() if doc.topic == topic]


class RAGPipeline:
    """
    Retrieval-Augmented Generation Pipeline
    Retrieves relevant documents and uses them to augment content generation
    """
    
    def __init__(self):
        """Initialize RAG pipeline"""
        self.document_store = DocumentStore()
    
    def add_training_data(self, topic: str, documents: List[Dict]):
        """
        Add training documents for a topic.
        
        Args:
            topic: Topic name
            documents: List of {'content': str, 'source': str} dicts
        """
        for i, doc in enumerate(documents):
            doc_id = f"{topic}_doc_{i}"
            self.document_store.add_document(
                doc_id=doc_id,
                content=doc.get("content", ""),
                topic=topic,
                source=doc.get("source")
            )
        
        self.document_store.build_index()
    def add_source_text(self, topic: str, source_text: str, source: str = "User Input"):
        """Replace prior chunks from this source and index the current material."""
        self.document_store.remove_documents(topic, source)
        if not source_text or not source_text.strip():
            self.document_store.build_index()
            return

        chunks = split_learning_material(source_text, max_chars=1000)

        for i, chunk in enumerate(chunks):
            self.document_store.add_document(
                doc_id=f"{topic}_user_{i}",
                content=chunk,
                topic=topic,
                source=source,
            )

        self.document_store.build_index()
    
    def retrieve_context(self, query: str, topic: Optional[str] = None, 
                         top_k: int = 3, min_score: float = 0.08) -> List[Dict]:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: Query or concept to explain
            topic: Optional topic filter
            top_k: Number of context documents to retrieve
            
        Returns:
            List of context documents with relevance scores
        """
        retrieved_docs = self.document_store.retrieve(query, top_k, topic, min_score)
        
        return [
            {
                "content": doc.content,
                "source": doc.source,
                "document_id": doc.id,
                "relevance_score": score,
                "topic": doc.topic
            }
            for doc, score in retrieved_docs
        ]
    
    def augment_prompt(self, query: str, topic: Optional[str] = None) -> str:
        """
        Augment a prompt with relevant context from document store.
        
        Args:
            query: Base query
            topic: Optional topic filter
            
        Returns:
            Augmented prompt with context
        """
        retrieved = self.retrieve_context(query, topic, top_k=3)
        
        if not retrieved:
            return query
        
        # Build augmented prompt with retrieved context
        augmented = f"{query}\n\nRelevant Context:\n"
        for i, doc in enumerate(retrieved, 1):
            augmented += f"\n{i}. {doc['content']}\n"
        
        return augmented


# Predefined training data for topics
DEFAULT_TRAINING_DATA = {
    "Python Programming": [
        {
            "content": "Variables in Python are containers for storing data values. Python has no command for declaring a variable; a variable is created when you first assign a value to it. Variables can be reassigned to different types.",
            "source": "Python Basics Tutorial"
        },
        {
            "content": "Functions are reusable blocks of code that perform a specific task. They are defined using the 'def' keyword and can take parameters and return values. Functions help organize code and make it more modular.",
            "source": "Python Functions Guide"
        },
        {
            "content": "Conditionals (if/elif/else) allow programs to make decisions based on conditions. They execute different code blocks depending on whether a condition is true or false.",
            "source": "Python Control Flow"
        },
        {
            "content": "Loops (for/while) allow repetition of code blocks. 'for' loops iterate over sequences, while 'while' loops continue until a condition is false.",
            "source": "Python Loops Tutorial"
        },
        {
            "content": "Lists are ordered, mutable collections of items. They can contain different data types and support indexing, slicing, and various methods like append(), remove(), sort().",
            "source": "Python Data Structures"
        },
    ],
    "Data Structures": [
        {
            "content": "Arrays are fixed-size collections of elements stored in contiguous memory. They provide fast access via indexing but have limited flexibility.",
            "source": "Data Structures Fundamentals"
        },
        {
            "content": "Linked Lists use nodes containing data and pointers/references. They allow dynamic size but slower access compared to arrays.",
            "source": "Linked Data Structures"
        },
        {
            "content": "Stacks follow LIFO (Last In First Out) principle. Common operations are push (add) and pop (remove). Used in function calls and undo functionality.",
            "source": "Stack Data Structure"
        },
        {
            "content": "Queues follow FIFO (First In First Out) principle. Used in task scheduling, breadth-first search, and producer-consumer problems.",
            "source": "Queue Data Structure"
        },
    ],
    "Machine Learning": [
        {
            "content": "Supervised Learning trains on labeled data to learn the mapping from inputs to outputs. Common algorithms include linear regression, decision trees, and neural networks.",
            "source": "ML Algorithms Overview"
        },
        {
            "content": "Unsupervised Learning finds patterns in unlabeled data. Clustering and dimensionality reduction are common techniques like K-means and PCA.",
            "source": "Clustering and Dimensionality"
        },
        {
            "content": "Neural Networks are inspired by biological neurons. They consist of layers of interconnected nodes that learn to recognize patterns through backpropagation.",
            "source": "Deep Learning Fundamentals"
        },
    ],
}
