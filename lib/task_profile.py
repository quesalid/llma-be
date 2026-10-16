"""
    Profilo del compito di una pipeline: a cosa serve l'agente, chi lo usa,
    in che lingua risponde e alcune richieste d'esempio. È l'input da cui le
    fasi ricavano ciò che dipende dal compito (tipi di esempio della
    distillazione, scenari degli strumenti), invece di valori scritti nel
    codice per un caso particolare.

    - Si imposta nel wizard e si modifica in ogni momento
      (PUT /api/pipelines/{id}/task-profile); le fasi lo leggono quando
      partono (RunSpec.task_profile), quindi una modifica vale per i run
      successivi.
    - Una pipeline creata prima del profilo ha come scopo la sua descrizione.
    - profile_prompt: il profilo come testo per i prompt del teacher.
"""
from pydantic import BaseModel, Field, field_validator

# Lingue delle risposte dell'agente: le stesse dell'interfaccia.
LANGUAGES = {
    "it": "italiano",
    "en": "inglese",
    "de": "tedesco",
    "es": "spagnolo",
    "fr": "francese",
    "pt": "portoghese",
    "zh": "cinese",
}
DEFAULT_LANGUAGE = "it"
MAX_EXAMPLE_REQUESTS = 20
MAX_TEXT = 2000
MAX_REQUEST_TEXT = 500


class TaskProfile(BaseModel):
    purpose: str = Field(default="", max_length=MAX_TEXT)
    audience: str = Field(default="", max_length=MAX_TEXT)
    language: str = DEFAULT_LANGUAGE
    exampleRequests: list[str] = Field(default_factory=list)

    @field_validator("purpose", "audience")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @field_validator("language")
    @classmethod
    def _known_language(cls, value: str) -> str:
        if value not in LANGUAGES:
            raise ValueError(f"lingua non supportata: {value!r} (ammesse: {', '.join(LANGUAGES)})")
        return value

    @field_validator("exampleRequests")
    @classmethod
    def _requests(cls, value: list[str]) -> list[str]:
        requests = [r.strip() for r in value if r and r.strip()]
        if len(requests) > MAX_EXAMPLE_REQUESTS:
            raise ValueError(f"al massimo {MAX_EXAMPLE_REQUESTS} richieste d'esempio")
        if any(len(r) > MAX_REQUEST_TEXT for r in requests):
            raise ValueError(f"ogni richiesta d'esempio ha al massimo {MAX_REQUEST_TEXT} caratteri")
        return requests


def profile_for(stored: dict | None, description: str | None) -> dict:
    """Il profilo della pipeline, completo dei valori predefiniti; senza
    profilo salvato lo scopo è la descrizione."""
    description = (description or "").strip()
    profile = TaskProfile.model_validate(stored) if stored else TaskProfile(purpose=description)
    if not profile.purpose:
        profile.purpose = description
    return profile.model_dump()


def profile_prompt(profile: dict | None) -> str:
    """Il profilo come testo per i prompt del teacher ("" se non dice nulla)."""
    if not profile:
        return ""
    lines = []
    if profile.get("purpose"):
        lines.append(f"Compito dell'agente: {profile['purpose']}")
    if profile.get("audience"):
        lines.append(f"Chi lo usa: {profile['audience']}")
    language = LANGUAGES.get(profile.get("language") or DEFAULT_LANGUAGE)
    if language:
        lines.append(f"Lingua delle risposte: {language}")
    requests = profile.get("exampleRequests") or []
    if requests:
        lines.append("Richieste tipiche degli utenti:\n" + "\n".join(f"- {r}" for r in requests))
    return "\n".join(lines)
