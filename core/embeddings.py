import re
import numpy as np
from typing import List, Dict, Any, Optional

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


class EmbeddingEngine:
    """
    Embedding and Semantic Similarity Engine with dual backend:
    1. SentenceTransformer (dense neural embeddings)
    2. TF-IDF + Cosine Similarity fallback (fast, lightweight, offline)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", use_transformer: bool = True):
        self.model_name = model_name
        self.use_transformer = use_transformer
        self.transformer_model = None
        self._init_transformer()

    def _init_transformer(self):
        if self.use_transformer and SentenceTransformer is not None:
            try:
                # Load lightweight SentenceTransformer model
                self.transformer_model = SentenceTransformer(self.model_name)
            except Exception as e:
                # Graceful fallback to TF-IDF
                self.transformer_model = None

    def clean_text(self, text: str) -> str:
        """Clean and normalize text for vectorization."""
        if not text:
            return ""
        # Remove extra whitespace and special characters
        cleaned = re.sub(r'[\r\n\t]+', ' ', text)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine semantic similarity between two texts.
        Returns score from 0.0 to 1.0.
        """
        t1 = self.clean_text(text1)
        t2 = self.clean_text(text2)

        if not t1 or not t2:
            return 0.0

        # 1. Try SentenceTransformer Dense Embeddings
        if self.transformer_model is not None:
            try:
                embeddings = self.transformer_model.encode([t1, t2], normalize_embeddings=True)
                sim = float(np.dot(embeddings[0], embeddings[1]))
                # Scale from [-1, 1] to [0, 1]
                return max(0.0, min(1.0, (sim + 1.0) / 2.0 if sim < 0 else sim))
            except Exception:
                pass

        # 2. Fallback to TF-IDF with character and word n-grams
        if TfidfVectorizer is not None and cosine_similarity is not None:
            try:
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words='english',
                    sublinear_tf=True,
                    lowercase=True
                )
                tfidf_matrix = vectorizer.fit_transform([t1, t2])
                sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
                return max(0.0, min(1.0, sim))
            except Exception:
                pass

        # 3. Simple Jaccard word overlap fallback
        words1 = set(t1.lower().split())
        words2 = set(t2.lower().split())
        union = words1.union(words2)
        if not union:
            return 0.0
        return len(words1.intersection(words2)) / len(union)

    def compute_section_similarities(self, resume_sections: Dict[str, str], jd_text: str) -> Dict[str, float]:
        """
        Compute granular semantic similarity across distinct resume sections against the JD.
        """
        similarities = {}
        
        # Overall
        similarities["overall"] = round(self.compute_similarity(resume_sections.get("raw_text", ""), jd_text) * 100, 2)
        
        # Experience
        exp_text = resume_sections.get("experience", "")
        if exp_text:
            similarities["experience"] = round(self.compute_similarity(exp_text, jd_text) * 100, 2)
        else:
            similarities["experience"] = similarities["overall"]
            
        # Skills
        skills_text = resume_sections.get("skills", "")
        if skills_text:
            similarities["skills"] = round(self.compute_similarity(skills_text, jd_text) * 100, 2)
        else:
            similarities["skills"] = similarities["overall"]
            
        # Summary
        sum_text = resume_sections.get("summary", "")
        if sum_text:
            similarities["summary"] = round(self.compute_similarity(sum_text, jd_text) * 100, 2)
        else:
            similarities["summary"] = similarities["overall"]

        return similarities


# Global singleton instance for high performance
_default_engine: Optional[EmbeddingEngine] = None

def get_embedding_engine() -> EmbeddingEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = EmbeddingEngine()
    return _default_engine
