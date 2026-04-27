"""
src/ollama_client.py — HTTP client for the local Ollama API.
"""

import json
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Lightweight client that sends prompts to the Ollama /api/generate endpoint
    and returns the raw text response.
    """

    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        """
        Args:
            model:    Ollama model name, e.g. "gemma4:4b".
            base_url: Base URL of the Ollama server.
        """
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.generate_url = f"{self.base_url}/api/generate"

    def generate(self, prompt: str, timeout: int = 120) -> str:
        """
        Send a prompt to Ollama and return the complete response text.

        Args:
            prompt:  The full prompt string to send.
            timeout: Request timeout in seconds (default 120s for local LLMs).

        Returns:
            The model's raw text response.

        Raises:
            ConnectionError: If Ollama is unreachable.
            RuntimeError:    If the API returns an unexpected response.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,  # We want the full response at once
        }

        logger.debug("Sending request to Ollama: model=%s, url=%s", self.model, self.generate_url)

        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.generate_url}. "
                "Make sure Ollama is running: `ollama serve`"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise TimeoutError(
                f"Ollama request timed out after {timeout}s. "
                "The model may be loading; try again in a few seconds."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"Ollama API returned HTTP {response.status_code}: {response.text}"
            ) from exc

        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Ollama returned non-JSON response: {response.text[:200]}"
            ) from exc

        if "response" not in data:
            raise RuntimeError(
                f"Ollama response missing 'response' field. Got: {data}"
            )

        return data["response"]

    def is_available(self) -> bool:
        """
        Check if Ollama is running and reachable.
        Returns True if the server responds, False otherwise.
        """
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def list_models(self) -> list[str]:
        """
        Return the list of locally available model names from Ollama.
        Returns an empty list if the server is unavailable.
        """
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
        except requests.exceptions.RequestException:
            return []
