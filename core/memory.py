import asyncio
from utils.llm import call_llm_async

class ContextMemory:
    def __init__(self, window_size=4):
        self.working = []    # L1: Verbatim turns
        self.episodic = ""   # L2: Compressed summary
        self.semantic = {}   # L3: Extracted Facts (JSON)
        self.window_size = window_size

    async def add_turn(self, user_msg, assistant_msg):
        self.working.append({"u": user_msg, "a": assistant_msg})
        
        # If window exceeds limit, move oldest to Episodic Memory
        if len(self.working) > self.window_size:
            oldest = self.working.pop(0)
            await self._update_episodic(oldest)

    async def _update_episodic(self, turn):
        prompt = f"Current Summary: {self.episodic}\nNew Turn: {turn}\nUpdate the summary."
        self.episodic = await call_llm_async(prompt, system="Update memory summary.")