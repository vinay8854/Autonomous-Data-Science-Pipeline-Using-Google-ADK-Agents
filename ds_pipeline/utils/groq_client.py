"""
groq_client.py
--------------
Thin wrapper around the Groq SDK for structured LLM calls.
Used by StrategyBrain and any other agent needing LLM reasoning.
"""
import os
import json
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"
FAST_MODEL    = "llama-3.1-8b-instant"


class GroqClient:
    """
    Wraps Groq chat completions.
    Provides two helpers:
      - chat()         : plain text response
      - chat_json()    : returns parsed JSON dict from LLM output
    """

    def __init__(self, model: str = DEFAULT_MODEL):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. Set it in ds_pipeline/.env"
            )
        self.client = Groq(api_key=api_key)
        self.model = model

    # ------------------------------------------------------------------
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat request and return the raw string response."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> dict:
        """
        Send a chat request expecting a JSON response.
        Strips markdown code fences if present, then parses JSON.
        Falls back to {'raw': <content>} on parse failure.
        """
        full_system = (
            system_prompt
            + "\n\nIMPORTANT: Respond ONLY with valid JSON. No prose, no markdown fences."
        )
        content = self.chat(full_system, user_prompt, temperature, max_tokens)

        # Strip ```json ... ``` fences if the model adds them anyway
        content = re.sub(r"^```[a-z]*\n?", "", content.strip(), flags=re.IGNORECASE)
        content = re.sub(r"\n?```$", "", content.strip())

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Try to extract the first JSON object from the text
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            return {"raw": content}
