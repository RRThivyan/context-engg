import os

# Azure OpenAI Settings
AZURE_OPENAI_ENDPOINT = "https://ai-gptsouth01111234130006870.openai.azure.com"
DEPLOYMENT_NAME = "gpt-4o"
API_VERSION = "2025-01-01-preview"
API_KEY = "api_key_here"

# Retrieval Settings
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
TOKEN_BUDGET = 3000
COLBERT_TOPK = 5

# Budget Allocation (Tokens)
BUDGET = {
    "system": 400,
    "memory": 300,
    "raptor": 500,
    "colbert": 1200,
    "toon": 400,
    "window": 800,
}