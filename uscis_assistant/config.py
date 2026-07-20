"""Environment loading and validation. All key checks happen here so a missing
key fails with one clear message instead of a stack trace deep in a client."""

import os

from dotenv import load_dotenv

load_dotenv()

# Model-tier routing (spec §2): cheap model for routine steps, stronger for synthesis.
ROUTING_MODEL = os.getenv("ROUTING_MODEL", "claude-haiku-4-5")
SYNTHESIS_MODEL = os.getenv("SYNTHESIS_MODEL", "claude-opus-4-8")

VOYAGE_MODEL = os.getenv("VOYAGE_MODEL", "voyage-3.5")
EMBEDDING_DIM = 1024  # voyage-3.5 output dimension; must match the chunks table

TOP_K_PER_QUERY = 5
MAX_CHUNKS = 8
MAX_SEARCH_ITERATIONS = 2
# Cosine-similarity floor: below this, retrieval is treated as low-confidence
# regardless of what the sufficiency check says.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.35"))

_PLACEHOLDERS = {"sk-ant-...", "pa-...", ""}

_HINTS = {
    "ANTHROPIC_API_KEY": "Get one at https://console.anthropic.com/settings/keys and add it to .env",
    "VOYAGE_API_KEY": "Get one at https://dashboard.voyageai.com/api-keys and add it to .env",
    "DATABASE_URL": "Copy the default from .env.example and make sure `docker compose up -d` is running",
}


class MissingKeyError(RuntimeError):
    def __init__(self, name: str):
        self.name = name
        super().__init__(
            f"{name} is not set (or still has the placeholder value). {_HINTS.get(name, '')}"
        )


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value in _PLACEHOLDERS:
        raise MissingKeyError(name)
    return value
