import asyncio
from core.raptor import RAPTOREngine
from core.colbert import ColBERTReranker
from core.memory import ContextMemory
from utils.formatters import toon_format, assemble_final_prompt
from utils.llm import client, DEPLOYMENT_NAME

async def main():
    # 1. Initialize Components
    raptor = RAPTOREngine(n_clusters=2)
    reranker = ColBERTReranker(top_k=3)
    memory = ContextMemory()
    
    # 2. Mock Data for RAPTOR to Index
    docs = [
    "Retrieval-Augmented Generation (RAG) combines dense retrieval with generative models. "
    "The retriever fetches relevant documents from a vector store. The generator synthesizes "
    "an answer using the retrieved context. RAG reduces hallucination by grounding responses "
    "in real documents.",

    "RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) builds a hierarchical "
    "tree over document chunks. Leaf nodes are raw chunks. Parent nodes are LLM-generated summaries "
    "of clustered leaves. This allows retrieval at multiple levels of abstraction.",

    """
    The Indian Railways (IR) is often referred to as the "lifeline of the nation," operating one of the world's largest and most complex rail networks under a single management. 
    Governed by the Ministry of Railways, it spans over 68,000 kilometers of route length, connecting the furthest corners of the Indian subcontinent. 
    As a state-owned public utility, it plays a critical role in the country’s socio-economic development by transporting millions of passengers daily and moving essential freight, including coal, food grains, and petroleum. 
    The department is organized into 19 zones, each headed by a General Manager, ensuring decentralized administration across a diverse geographical landscape.
    """,

    "ColBERT performs late interaction retrieval. Unlike dense embeddings that compress a passage "
    "into one vector, ColBERT creates an embedding for every token. The MaxSim operator scores "
    "each query token against all document tokens to find precise matches.",

    "Context engineering is the discipline of deciding what information the LLM receives at each "
    "call. It uses four memory layers: working memory (recent turns verbatim), episodic memory "
    "(compressed summaries), semantic memory (extracted facts), and archival memory (vector retrieval).",

    "TOON (Token-Oriented Object Notation) reduces token usage by 30-60% for tabular data. "
    "Headers are declared once. Values are positional. This eliminates JSON's key repetition "
    "which repeats every field name for every row. TOON is a prompt-layer optimization only.",

    "Fine-tuning adapts a pre-trained model to a specific domain. LoRA (Low-Rank Adaptation) "
    "freezes the base model and trains small adapter matrices. This reduces GPU memory from 40GB "
    "to 6-10GB while retaining the model's general knowledge through catastrophic forgetting prevention.",

    "Speaker diarization segments audio by speaker identity. pyannote.audio uses clustering on "
    "speaker embeddings (ECAPA-TDNN) to assign speaker labels. Diarization Error Rate (DER) "
    "measures the fraction of audio attributed to the wrong speaker.",

    "Word Error Rate (WER) measures ASR quality. It counts substitutions, deletions, and insertions "
    "relative to the reference transcript. A WER of 5% means 5 errors per 100 words. Legal ASR "
    "systems target WER under 5% overall and under 8% on domain-specific terminology.",

    "Vector databases store embeddings for similarity search. FAISS (Facebook AI Similarity Search) "
    "supports approximate nearest neighbour search with IVF and HNSW indexing. Cosine similarity "
    "is the standard distance metric for semantic similarity between embedding vectors.",

    """
    In recent years, the Indian Railways department has undergone a massive modernization phase aimed at enhancing safety, speed, and passenger comfort. 
    This includes the large-scale electrification of tracks, the introduction of indigenous high-speed trains like the Vande Bharat Express, and the redevelopment of stations into world-class transit hubs. 
    Beyond infrastructure, Indian Railways is also a massive employment engine, being one of the largest employers in the world. With a strong push toward a "Net Zero Carbon Emitter" goal by 2030, the department is increasingly integrating solar energy and green technologies into its operations, reflecting a shift toward a sustainable and tech-driven future for Indian transport.
    """,

    "LangGraph enables stateful multi-agent workflows. Nodes are Python functions. Edges define "
    "routing logic. State is passed between nodes as a typed dictionary. The supervisor pattern "
    "uses a coordinator node to route between specialist agents based on query classification.",

    "Sensor calibration measures the deviation of sensor readings from a known reference. "
    "Error percentage is (reading - reference) / reference * 100. Sensors with error above "
    "2% typically require recalibration. Drift is the gradual increase in error over time.",

    "The noisy student pipeline is semi-supervised learning for ASR. A teacher model generates "
    "pseudo-labels on unlabeled audio. High-confidence pseudo-labels are filtered and added to "
    "training data. The student model trains on combined labeled + pseudo-labeled data with noise augmentation.",
]
    print("[System] Building RAPTOR tree...")
    raptor.build_tree(docs)

    # 3. Chat Loop
    while True:
        query = input("\nUser: ")
        if query.lower() in ["exit", "quit"]: break

        # Retrieval Phase
        # For simplicity, we'll combine leaves and summaries for the reranker
        candidates = [node[0] for node in raptor.tree["leaves"]] + \
                     [node["text"] for node in raptor.tree["summaries"]]
        
        # Rerank & Format
        best_chunks = reranker.rerank(query, candidates)
        context_payload = toon_format(best_chunks)
        
        # Assemble & Call LLM
        final_prompt = assemble_final_prompt(query, context_payload, memory.episodic, "Expert AI Assistant")
        
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": final_prompt}]
        ).choices[0].message.content

        print(f"\nAI: {response}")
        
        # Update Memory Layer (Async)
        await memory.add_turn(query, response)

if __name__ == "__main__":
    asyncio.run(main())