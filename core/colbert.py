import numpy as np
from utils.llm import embed
from config import COLBERT_TOPK

class ColBERTReranker:
    """
    Token-level MaxSim reranking.
    Calculates the sum of maximum similarities between query tokens and document tokens.
    """
    def __init__(self, top_k: int = COLBERT_TOPK):
        self.top_k = top_k

    def maxsim_score(self, query: str, document: str) -> float:
        """
        Calculates the MaxSim score for a query against a single document.
        Logic: For every token in the query, find the document token that 
        shares the highest similarity, then sum those scores.
        """
        q_tokens = query.split()
        d_tokens = document.split()
        
        if not q_tokens or not d_tokens:
            return 0.0

        # Embed individual tokens (treating them as mini-sentences)
        q_embs = embed(q_tokens) # Shape: (len_q, dim)
        d_embs = embed(d_tokens) # Shape: (len_d, dim)

        # Compute dot product between all query tokens and all doc tokens
        # Matrix shape: (len_q, len_d)
        scores = np.dot(q_embs, d_embs.T)
        
        # MaxSim: Sum of max similarity per query token
        return float(np.sum(np.max(scores, axis=1)))

    def rerank(self, query: str, candidates: list[str]) -> list[str]:
        """Reranks candidates and returns the top_k."""
        scored = []
        for doc in candidates:
            score = self.maxsim_score(query, doc)
            scored.append((doc, score))
        
        # Sort by score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:self.top_k]]