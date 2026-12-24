import logging
import threading
import time
from typing import Callable

from rate_limiter import estimate_tokens

log = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 3600  # 60 minutes
DEFAULT_MAX_TOKENS = 800
DEFAULT_KEEP_RECENT_TURNS = 2


class SessionMemoryStore:
    """
    Thread-safe in-memory session store with:
    - session_id -> running summary + last N raw turns verbatim
    - Automatic TTL eviction for inactive sessions
    - Token-threshold resummarization preserving exact technical details
    """

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
    ):
        self._ttl_seconds = ttl_seconds
        self._max_tokens = max_tokens
        self._keep_recent_turns = keep_recent_turns
        self._lock = threading.Lock()
        # session_id -> {"summary": str, "recent_turns": list[dict], "updated_at": float}
        self._sessions: dict[str, dict] = {}

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid
            for sid, data in self._sessions.items()
            if (now - data["updated_at"]) >= self._ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def _format_turns(self, turns: list[dict]) -> str:
        lines = []
        for turn in turns:
            lines.append(f"User: {turn['user']}")
            lines.append(f"Assistant: {turn['assistant']}")
        return "\n".join(lines)

    def get_context(self, session_id: str | None) -> str:
        """Return formatted session summary + recent raw turns for prompts."""
        if not session_id:
            return ""
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            data = self._sessions.get(session_id)
            if not data:
                return ""
            data["updated_at"] = now
            parts = []
            if data["summary"]:
                parts.append(f"Conversation Summary:\n{data['summary']}")
            if data["recent_turns"]:
                parts.append(f"Recent Turns:\n{self._format_turns(data['recent_turns'])}")
            return "\n\n".join(parts)

    def append_turn(
        self,
        session_id: str | None,
        user_query: str,
        assistant_answer: str,
        summarizer_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        """
        Append a (user, assistant) turn to the session.
        Keeps the latest `keep_recent_turns` raw turns verbatim and folds older
        turns into the running summary. When total tokens exceed `max_tokens`,
        calls `summarizer_fn(existing_summary, overflow_text)` to resummarize.
        """
        if not session_id:
            return

        now = time.time()
        overflow_text = ""
        existing_summary = ""
        needs_resummary = False

        with self._lock:
            self._evict_expired(now)
            data = self._sessions.setdefault(
                session_id,
                {"summary": "", "recent_turns": [], "updated_at": now},
            )
            data["recent_turns"].append(
                {"user": user_query.strip(), "assistant": assistant_answer.strip()}
            )
            data["updated_at"] = now

            # Fold turns older than keep_recent_turns into the running summary
            if len(data["recent_turns"]) > self._keep_recent_turns:
                overflow_turns = data["recent_turns"][: -self._keep_recent_turns]
                data["recent_turns"] = data["recent_turns"][-self._keep_recent_turns :]
                overflow_text = self._format_turns(overflow_turns)
                if data["summary"]:
                    data["summary"] = f"{data['summary']}\n{overflow_text}".strip()
                else:
                    data["summary"] = overflow_text

            # Check if total memory tokens exceed the threshold
            combined = data["summary"] + "\n" + self._format_turns(data["recent_turns"])
            if data["summary"] and estimate_tokens(combined) > self._max_tokens:
                existing_summary = data["summary"]
                needs_resummary = True

        # Run LLM resummarization outside the lock so other sessions aren't blocked
        if needs_resummary and summarizer_fn is not None:
            try:
                new_summary = summarizer_fn(existing_summary, overflow_text).strip()
                if new_summary:
                    with self._lock:
                        if session_id in self._sessions:
                            self._sessions[session_id]["summary"] = new_summary
                            self._sessions[session_id]["updated_at"] = time.time()
                            log.info("Resummarized session '%s' memory.", session_id)
            except Exception as e:
                log.warning("Failed to resummarize session '%s': %s", session_id, e)

    def clear(self, session_id: str) -> bool:
        """Delete a session from memory. Returns True if it existed."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


# Global singleton session memory store
session_memory = SessionMemoryStore()
