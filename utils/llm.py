from openai import AsyncAzureOpenAI, AzureOpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
from config import *

# Synchronous client for RAG/main flow
client = AzureOpenAI(azure_endpoint=AZURE_OPENAI_ENDPOINT, api_key=API_KEY, api_version=API_VERSION)
# Async client for background memory processing
aclient = AsyncAzureOpenAI(azure_endpoint=AZURE_OPENAI_ENDPOINT, api_key=API_KEY, api_version=API_VERSION)

embedder = SentenceTransformer(EMBED_MODEL)

def embed(texts: list[str]):
    return embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

async def call_llm_async(prompt, system="You are a helpful assistant.", max_tokens=300):
    response = await aclient.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()