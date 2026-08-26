import re
from typing import List, Dict, Any, Optional
from core.embeddings import get_embedding_engine


class RAGEngine:
    """
    RAG (Retrieval-Augmented Generation) Knowledge Base & Search Engine
    for conversational query against candidate resumes and job descriptions.
    """

    def __init__(self, resume_text: str = "", jd_text: str = "", candidate_name: str = "Candidate"):
        self.candidate_name = candidate_name
        self.embedding_engine = get_embedding_engine()
        self.chunks: List[Dict[str, Any]] = []
        if resume_text or jd_text:
            self.index_documents(resume_text, jd_text)

    def _chunk_text(self, text: str, source: str, chunk_size: int = 300) -> List[Dict[str, Any]]:
        """Split text into semantically cohesive paragraphs/chunks."""
        if not text:
            return []
        
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        chunks = []
        
        for p in paragraphs:
            lines = [l.strip() for l in p.split('\n') if l.strip()]
            current_chunk = []
            current_len = 0
            
            for line in lines:
                current_chunk.append(line)
                current_len += len(line)
                if current_len >= chunk_size:
                    chunk_str = " ".join(current_chunk)
                    chunks.append({
                        "text": chunk_str,
                        "source": source,
                        "length": len(chunk_str)
                    })
                    current_chunk = []
                    current_len = 0
                    
            if current_chunk:
                chunk_str = " ".join(current_chunk)
                chunks.append({
                    "text": chunk_str,
                    "source": source,
                    "length": len(chunk_str)
                })
                
        return chunks

    def index_documents(self, resume_text: str, jd_text: str):
        """Chunk and index resume and job description into searchable vector chunks."""
        self.chunks = []
        if resume_text:
            self.chunks.extend(self._chunk_text(resume_text, f"{self.candidate_name}'s Resume"))
        if jd_text:
            self.chunks.extend(self._chunk_text(jd_text, "Target Job Description"))

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top_k most relevant chunks using semantic similarity."""
        if not self.chunks or not query:
            return []

        scored_chunks = []
        for chunk in self.chunks:
            sim = self.embedding_engine.compute_similarity(query, chunk["text"])
            scored_chunks.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "similarity": round(sim * 100, 1)
            })

        # Sort descending by similarity
        scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
        return scored_chunks[:top_k]

    def answer_query(self, query: str, evaluator=None) -> Dict[str, Any]:
        """
        Synthesize answer using retrieved RAG context.
        """
        top_chunks = self.search(query, top_k=4)
        if not top_chunks:
            return {
                "answer": "No indexed resume or job description content found. Please upload a resume and job description first.",
                "sources": []
            }

        context_text = "\n\n".join([f"[{c['source']}]: {c['text']}" for c in top_chunks])

        prompt = f"""
You are an intelligent Recruiter Assistant and Enterprise Knowledge Search Agent.
Answer the user's question accurately based strictly on the provided resume and job description snippets.
If the information is not present, clearly state that it was not found in the documents.

Context Snippets:
{context_text}

Question:
{query}

Answer clearly, citing relevant facts from the context:
"""
        if evaluator is not None and hasattr(evaluator, '_call_llm'):
            llm_response = evaluator._call_llm(prompt)
            if llm_response:
                return {
                    "answer": llm_response.strip(),
                    "sources": top_chunks
                }

        # Deterministic context summary fallback
        best_chunk = top_chunks[0]
        summary_answer = f"Based on {best_chunk['source']}: \"{best_chunk['text'][:250]}...\"\n\n" \
                         f"Relevant matches were found with a semantic confidence of {best_chunk['similarity']}%."
        return {
            "answer": summary_answer,
            "sources": top_chunks
        }
