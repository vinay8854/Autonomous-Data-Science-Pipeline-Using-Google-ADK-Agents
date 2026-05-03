"""
memory_store.py
---------------
Custom persistent memory system (replaces Mem0).
Stores and retrieves successful ML pipeline strategies keyed by data fingerprints.
Backend: JSON file on disk + in-memory dict for fast access.
"""
import json
import os
import time
from pathlib import Path
from typing import Optional
from memory.fingerprint import DataFingerprinter

STORE_PATH = Path(__file__).parent.parent / "memory_store" / "strategies.json"
SIMILARITY_THRESHOLD = 0.80  # minimum score to consider a memory a "match"


class MemoryStore:
    """
    Long-term persistent memory for pipeline strategies.

    Each entry is keyed by a fingerprint hash and contains:
        - fingerprint     : raw fingerprint dict
        - preprocessing   : list of steps applied
        - model_name      : winning model
        - hyperparams     : best hyperparameters
        - metrics         : evaluation metrics
        - dataset_hint    : short description
        - timestamp       : unix epoch when saved
    """

    def __init__(self):
        self._fingerprinter = DataFingerprinter()
        self._store: dict = {}
        self._load()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _load(self):
        """Load existing strategies from disk."""
        STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if STORE_PATH.exists():
            try:
                with open(STORE_PATH, "r") as f:
                    self._store = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._store = {}
        else:
            self._store = {}

    def _save(self):
        """Persist current store to disk."""
        STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(STORE_PATH, "w") as f:
            json.dump(self._store, f, indent=2)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def search(self, fingerprint: dict, top_k: int = 1) -> list[dict]:
        """
        Retrieve the most similar stored strategies for a given fingerprint.
        Returns a list of match dicts sorted by similarity (desc).
        Each match: { 'entry': <stored entry>, 'similarity': float }
        """
        if not self._store:
            return []

        results = []
        for key, entry in self._store.items():
            stored_fp = entry.get("fingerprint", {})
            score = self._fingerprinter.similarity_score(fingerprint, stored_fp)
            if score >= SIMILARITY_THRESHOLD:
                results.append({"entry": entry, "similarity": round(score, 4)})

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def save(
        self,
        fingerprint: dict,
        preprocessing_steps: list,
        model_name: str,
        hyperparams: dict,
        metrics: dict,
        dataset_hint: str = "",
    ):
        """
        Store a successful pipeline strategy, keyed by fingerprint hash.
        Overwrites an existing entry if the same hash is found.
        """
        key = self._fingerprinter.to_hash(fingerprint)
        self._store[key] = {
            "fingerprint": fingerprint,
            "preprocessing_steps": preprocessing_steps,
            "model_name": model_name,
            "hyperparams": hyperparams,
            "metrics": metrics,
            "dataset_hint": dataset_hint,
            "timestamp": time.time(),
        }
        self._save()
        return key

    def get_all(self) -> dict:
        """Return the full in-memory store (for display / debugging)."""
        return dict(self._store)

    def count(self) -> int:
        return len(self._store)

    def clear(self):
        """Wipe all stored strategies (use with caution)."""
        self._store = {}
        self._save()
