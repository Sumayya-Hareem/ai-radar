"""Settings, read from environment variables (optionally via a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader so we need no extra dependency. Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
SLOTS = ("news", "face-off", "quantum")  # what a posting day can hold


def parse_week(text: str) -> dict[str, str]:
    """"tue:news, sun:face-off" -> {"tue": "news", "sun": "face-off"}. A day has one post at most."""
    week: dict[str, str] = {}
    for part in filter(None, (p.strip().lower() for p in text.split(","))):
        day, _, slot = (x.strip() for x in part.partition(":"))
        if day[:3] not in WEEKDAYS or slot not in SLOTS or day[:3] in week:
            raise ValueError(f"POSTING_WEEK: {part!r} is not valid. Write one entry per day, such as "
                             f"'tue:news, sun:face-off'. Each is one of: {', '.join(SLOTS)}.")
        week[day[:3]] = slot
    return week


@dataclass
class Settings:
    # LLM
    provider: str = "mock"  # mock | gemini | ollama
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallbacks: tuple[str, ...] = ("gemini-3.6-flash", "gemini-3.5-flash-lite")  # tried in order when busy
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "mistral"
    # Storage
    db_path: Path = ROOT / "data" / "radar.db"
    out_dir: Path = ROOT / "out"
    feeds_path: Path = ROOT / "feeds.yaml"
    # Pipeline behaviour
    posting_week: str = "tue:news, thu:news, sat:news, sun:face-off"  # other days only collect news
    lookback_days: int = 3  # a story must be this fresh to lead a post, and covers the longest gap between them
    quantum_every_days: int = 28  # a big quantum story may take a news day, at most this often
    quantum_min_score: int = 8
    face_off_days: int = 7  # the weekly face-off may start from any launch of the past week
    compare_window_days: int = 45  # how far back to look for same-purpose tools
    expire_days: int = 2  # unapproved posts older than this are dropped as stale news
    max_triage: int = 60  # cap LLM triage per run (keeps free-tier usage low)
    triage_batch: int = 8
    min_score: int = 6
    max_revisions: int = 1  # redraft attempts after the grounding check fails
    # Branding on slides
    brand_name: str = "AI Radar"
    brand_handle: str = ""

    def demo_warning(self) -> str:
        """Why the writing is only a demo, or "" when a real model is in use."""
        if self.provider != "mock":
            return ""
        why = ("LLM_PROVIDER is set to mock. Delete that word in .env to use your Gemini key."
               if self.gemini_api_key else "There is no GEMINI_API_KEY in .env.")
        return f"DEMO MODE: no AI model is choosing or writing these posts, so do not publish them. {why}"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        _load_dotenv(ROOT / ".env")
        env = {k: v for k, v in os.environ.items() if v.strip()}  # a blank setting means "use the default"
        key = env.get("GEMINI_API_KEY", "")
        s = cls(
            provider=env.get("LLM_PROVIDER", "gemini" if key else "mock").lower(),
            gemini_api_key=key,
            gemini_model=env.get("GEMINI_MODEL", cls.gemini_model),
            gemini_fallbacks=tuple(m.strip() for m in env["GEMINI_FALLBACKS"].split(",") if m.strip())
            if "GEMINI_FALLBACKS" in env else cls.gemini_fallbacks,
            ollama_host=env.get("OLLAMA_HOST", cls.ollama_host),
            ollama_model=env.get("OLLAMA_MODEL", cls.ollama_model),
            db_path=Path(env.get("DB_PATH", ROOT / "data" / "radar.db")),
            out_dir=Path(env.get("OUT_DIR", ROOT / "out")),
            lookback_days=int(env.get("LOOKBACK_DAYS", cls.lookback_days)),
            compare_window_days=int(env.get("COMPARE_WINDOW_DAYS", cls.compare_window_days)),
            posting_week=env.get("POSTING_WEEK", cls.posting_week),
            expire_days=int(env.get("EXPIRE_DAYS", cls.expire_days)),
            max_triage=int(env.get("MAX_TRIAGE", cls.max_triage)),
            min_score=int(env.get("MIN_SCORE", cls.min_score)),
            brand_name=env.get("BRAND_NAME", cls.brand_name),
            brand_handle=env.get("BRAND_HANDLE", cls.brand_handle),
        )
        overrides = {k: v for k, v in overrides.items() if v is not None}
        return replace(s, **overrides) if overrides else s
