import json
from config import BUDGET

def toon_format(chunks: list[str]) -> str:
    """
    Serializes retrieved chunks into the TOON format:
    [ID|SOURCE|CONTENT]
    1|RAPTOR_L1|Summary of cluster...
    2|LEAF|Specific detail about...
    """
    if not chunks:
        return "NO_CONTEXT_AVAILABLE"

    # Header-once formatting
    header = "[ID|CONTENT]"
    rows = []
    
    for i, content in enumerate(chunks, 1):
        # Clean content of newlines/pipes to maintain TOON structure
        clean_content = content.replace("\n", " ").replace("|", " ")
        rows.append(f"{i}|{clean_content}")
    
    return f"{header}\n" + "\n".join(rows)

def budget_enforcer(payload: str, component_name: str) -> str:
    """
    Truncates a specific payload if it exceeds the allocated 
    token budget defined in config.py.
    """
    allowed = BUDGET.get(component_name, 500)
    
    # Heuristic: 1 token ~= 4 characters
    char_limit = allowed * 4
    if len(payload) > char_limit:
        return payload[:char_limit] + "... [TRUNCATED]"
    return payload

def assemble_final_prompt(query, context, memory_summary, system_prompt):
    """
    Assembles the final XML-structured prompt with 
    recency-biased query placement.
    """
    prompt = f"<SYSTEM>\n{system_prompt}\n</SYSTEM>\n\n"
    prompt += f"<CONTEXT_TOON>\n{context}\n</CONTEXT_TOON>\n\n"
    prompt += f"<MEMORY_EPISODIC>\n{memory_summary}\n</MEMORY_EPISODIC>\n\n"
    prompt += f"USER_QUERY: {query}"
    
    return prompt