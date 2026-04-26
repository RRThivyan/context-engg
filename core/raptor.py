from sklearn.cluster import KMeans
from utils.llm import embed, client, DEPLOYMENT_NAME
import numpy as np

class RAPTOREngine:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.tree = {"leaves": [], "summaries": [], "root": ""}

    def build_tree(self, chunks: list[str]):
        # Level 0
        leaf_embs = embed(chunks)
        self.tree["leaves"] = list(zip(chunks, leaf_embs))
        
        # Level 1: Clustering
        km = KMeans(n_clusters=min(self.n_clusters, len(chunks))).fit(leaf_embs)
        for i in range(self.n_clusters):
            cluster_text = " ".join([chunks[j] for j, label in enumerate(km.labels_) if label == i])
            if not cluster_text: continue
            
            # Summarize cluster
            summary = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[{"role": "user", "content": f"Summarize this: {cluster_text[:2000]}"}]
            ).choices[0].message.content
            self.tree["summaries"].append({"text": summary, "emb": embed([summary])[0]})