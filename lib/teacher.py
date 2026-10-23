"""
    Il modello teacher: scelta nel wizard, provider e client per chiamarlo.

    Il teacher genera dati (distillazione) e giudica risposte (valutazione,
    DPO). La chiave API è quella della pipeline, salvata cifrata
    (Pipeline.teacherApiKeyEncrypted) e decifrata solo da chi chiama il
    teacher, nel processo runner: non passa mai in chiaro su disco.

    Claude si chiama con l'SDK ufficiale anthropic; gli altri provider
    espongono API compatibili con quella di OpenAI (chat/completions), a cui
    basta httpx. Il nome esatto del modello per ogni provider è
    sostituibile con LLMA_TEACHER_MODEL_<OPZIONE> (es.
    LLMA_TEACHER_MODEL_MISTRAL_LARGE), così un modello ritirato o rinominato
    dal provider non richiede di toccare il codice né le pipeline.
"""
import enum
import os
import random
import time
from dataclasses import dataclass, field

import anthropic
import httpx

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode


# Nomi di modelli/brand: non tradotti, restano uguali in tutte le lingue.
class TeacherModelOption(str, enum.Enum):
    gpt_4o = "gpt-4o"
    claude_opus = "claude-opus"
    gemini_1_5_pro = "gemini-1-5-pro"
    deepseek_v3 = "deepseek-v3"
    mistral_large = "mistral-large"
    kimi_k2 = "kimi-k2"


TEACHER_MODEL_DISPLAY_NAME: dict[TeacherModelOption, str] = {
    TeacherModelOption.gpt_4o: "GPT-4o",
    TeacherModelOption.claude_opus: "Claude Opus",
    TeacherModelOption.gemini_1_5_pro: "Gemini 1.5 Pro",
    TeacherModelOption.deepseek_v3: "DeepSeek V3",
    TeacherModelOption.mistral_large: "Mistral Large",
    TeacherModelOption.kimi_k2: "Kimi K2",
}


@dataclass(frozen=True)
class TeacherProvider:
    # "anthropic" (SDK ufficiale) o "openai_compatible" (POST {base_url}/chat/completions)
    kind: str
    base_url: str | None
    default_model: str


TEACHER_PROVIDERS: dict[TeacherModelOption, TeacherProvider] = {
    TeacherModelOption.gpt_4o: TeacherProvider("openai_compatible", "https://api.openai.com/v1", "gpt-4o"),
    TeacherModelOption.claude_opus: TeacherProvider("anthropic", None, "claude-opus-5-5"),
    TeacherModelOption.gemini_1_5_pro: TeacherProvider(
        "openai_compatible", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-1.5-pro"
    ),
    TeacherModelOption.deepseek_v3: TeacherProvider("openai_compatible", "https://api.deepseek.com", "deepseek-chat"),
    TeacherModelOption.mistral_large: TeacherProvider(
        "openai_compatible", "https://api.mistral.ai/v1", "mistral-large-latest"
    ),
    TeacherModelOption.kimi_k2: TeacherProvider("openai_compatible", "https://api.moonshot.ai/v1", "kimi-k2-0905-preview"),
}

DEFAULT_TIMEOUT_SECONDS = 120
MAX_RETRIES = 4
# I limiti di frequenza (HTTP 429) dei provider sono spesso al minuto: con
# una GPU veloce le chiamate (es. del giudice) arrivano fitte e li superano.
# Per questi si aspetta di più e più a lungo, separatamente dagli altri errori.
RATE_LIMIT_RETRIES = 10
RATE_LIMIT_MAX_WAIT_SECONDS = 60
# Provider sovraccarico o giù (5xx): spesso per qualche minuto. Un job che
# genera esempi per un'ora non deve fallire per questo: attese come per i
# limiti di frequenza, circa 6 minuti in tutto prima di arrendersi.
SERVER_ERROR_RETRIES = 8
_SERVER_ERRORS = {500, 502, 503, 504, 529}
# Stati per cui ha senso riprovare: troppe richieste, errori del provider.
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def teacher_option_for(display_name: str) -> TeacherModelOption | None:
    """Pipeline.teacherModel contiene il nome mostrato ("Mistral Large")."""
    return next((o for o, name in TEACHER_MODEL_DISPLAY_NAME.items() if name == display_name), None)


def teacher_api_model(option: TeacherModelOption) -> str:
    return os.environ.get(f"LLMA_TEACHER_MODEL_{option.name.upper()}", TEACHER_PROVIDERS[option].default_model)


# Prezzi indicativi in euro per milione di token (ingresso, uscita), per
# stimare la spesa e fermarsi entro il budget della pipeline. Cambiano
# spesso: si sostituiscono con LLMA_TEACHER_PRICE_<OPZIONE>="in,out".
TEACHER_PRICE_PER_MTOK: dict[TeacherModelOption, tuple[float, float]] = {
    TeacherModelOption.gpt_4o: (2.5, 10.0),
    TeacherModelOption.claude_opus: (4.0, 20.0),
    TeacherModelOption.gemini_1_5_pro: (1.25, 5.0),
    TeacherModelOption.deepseek_v3: (0.3, 1.2),
    TeacherModelOption.mistral_large: (2.0, 6.0),
    TeacherModelOption.kimi_k2: (0.6, 2.5),
}


def teacher_price_per_mtok(option: TeacherModelOption) -> tuple[float, float]:
    configured = os.environ.get(f"LLMA_TEACHER_PRICE_{option.name.upper()}")
    if configured:
        input_price, output_price = (float(v) for v in configured.split(","))
        return input_price, output_price
    return TEACHER_PRICE_PER_MTOK[option]


@dataclass
class TeacherUsage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def cost_eur(self, option: TeacherModelOption) -> float:
        input_price, output_price = teacher_price_per_mtok(option)
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1_000_000


@dataclass
class TeacherClient:
    """Chat con il teacher. Riprova da solo gli errori temporanei (rete,
    limiti di frequenza, errori del provider); quelli definitivi diventano
    RunRejected con un codice che spiega cosa fare (chiave rifiutata,
    provider non raggiungibile, richiesta rifiutata)."""

    option: TeacherModelOption
    api_key: str
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = MAX_RETRIES
    usage: TeacherUsage = field(default_factory=TeacherUsage)

    @property
    def model(self) -> str:
        return teacher_api_model(self.option)

    def chat(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        """messages: [{role: "user"|"assistant", content: str}, ...]. Ritorna il testo della risposta.

        json_mode chiede un oggetto JSON ai provider che lo supportano
        (response_format); il prompt deve comunque descrivere il formato, e
        chi legge la risposta deve tollerare eventuali blocchi ```json.
        temperature è ignorata da Claude, i cui modelli attuali la rifiutano."""
        provider = TEACHER_PROVIDERS[self.option]
        if provider.kind == "anthropic":
            return self._chat_anthropic(messages, system, max_tokens)
        return self._chat_openai_compatible(provider.base_url, messages, system, max_tokens, temperature, json_mode)

    def _chat_openai_compatible(
        self,
        base_url: str,
        messages: list[dict],
        system: str | None,
        max_tokens: int,
        temperature: float | None,
        json_mode: bool,
    ) -> str:
        body = {
            "model": self.model,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        attempt = rate_limited = server_errors = 0
        while True:
            try:
                response = httpx.post(f"{base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise self._unavailable(f"{type(exc).__name__}: {exc}") from exc
                self._wait(attempt, None)
                attempt += 1
                continue

            if response.status_code in (401, 403):
                raise self._auth_failed(_error_detail(response))
            if response.status_code == 429 and rate_limited < RATE_LIMIT_RETRIES:
                self._wait_rate_limit(rate_limited, response.headers.get("retry-after"))
                rate_limited += 1
                continue
            if response.status_code in _SERVER_ERRORS and server_errors < SERVER_ERROR_RETRIES:
                self._wait_rate_limit(server_errors, response.headers.get("retry-after"))
                server_errors += 1
                continue
            if response.status_code in _RETRYABLE_STATUS - {429} - _SERVER_ERRORS and attempt < self.max_retries:
                self._wait(attempt, response.headers.get("retry-after"))
                attempt += 1
                continue
            if response.status_code >= 400:
                if response.status_code in _RETRYABLE_STATUS:
                    raise self._unavailable(f"HTTP {response.status_code}: {_error_detail(response)}")
                raise RunRejected(
                    JobErrorCode.run_failed,
                    f"Richiesta rifiutata dal teacher {self._name} (HTTP {response.status_code}): "
                    f"{_error_detail(response)}",
                )

            data = response.json()
            usage = data.get("usage") or {}
            self._count(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            return (data["choices"][0]["message"].get("content") or "").strip()

    def _chat_anthropic(self, messages: list[dict], system: str | None, max_tokens: int) -> str:
        # Retry e backoff li fa l'SDK (429, 5xx, errori di rete).
        client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout, max_retries=self.max_retries)
        kwargs = {"system": system} if system else {}
        try:
            # Fallback lato server: se il modello rifiuta per una delle sue
            # categorie di sicurezza, la richiesta riparte su un altro modello
            # Claude nella stessa chiamata invece di fermarsi.
            response = client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **kwargs,
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise self._auth_failed(exc.message) from exc
        except anthropic.BadRequestError as exc:
            raise RunRejected(
                JobErrorCode.run_failed, f"Richiesta rifiutata dal teacher {self._name}: {exc.message}"
            ) from exc
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as exc:
            raise self._unavailable(f"{type(exc).__name__}: {exc}") from exc
        except anthropic.APIStatusError as exc:  # es. 404 modello inesistente
            raise RunRejected(
                JobErrorCode.run_failed,
                f"Richiesta rifiutata dal teacher {self._name} (HTTP {exc.status_code}): {exc.message}",
            ) from exc

        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            raise RunRejected(
                JobErrorCode.teacher_refused,
                f"Il teacher {self._name} ha rifiutato la richiesta (categoria: {category or 'non indicata'}).",
            )
        self._count(response.usage.input_tokens, response.usage.output_tokens)
        return "".join(block.text for block in response.content if block.type == "text").strip()

    @property
    def _name(self) -> str:
        return f"{TEACHER_MODEL_DISPLAY_NAME[self.option]} ({self.model})"

    def _count(self, input_tokens: int, output_tokens: int) -> None:
        self.usage.requests += 1
        self.usage.input_tokens += input_tokens or 0
        self.usage.output_tokens += output_tokens or 0

    def _auth_failed(self, detail: str) -> RunRejected:
        return RunRejected(
            JobErrorCode.teacher_auth_failed,
            f"La chiave API del teacher {self._name} è stata rifiutata ({detail}): verificala o rigenerala presso "
            "il provider.",
        )

    def _unavailable(self, detail: str) -> RunRejected:
        return RunRejected(
            JobErrorCode.teacher_unavailable,
            f"Il teacher {self._name} non risponde dopo {self.max_retries + 1} tentativi ({detail}).",
        )

    def _wait_rate_limit(self, attempt: int, retry_after: str | None) -> None:
        try:
            requested = float(retry_after) if retry_after else 0.0
        except ValueError:
            requested = 0.0
        time.sleep(max(requested, min(5 * 2**attempt, RATE_LIMIT_MAX_WAIT_SECONDS)) + random.random())

    def _wait(self, attempt: int, retry_after: str | None) -> None:
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        if delay is None:
            delay = min(2**attempt + random.random(), 60)
        time.sleep(delay)


def _error_detail(response: httpx.Response) -> str:
    """Il messaggio d'errore del provider, nei formati più comuni."""
    try:
        data = response.json()
    except ValueError:
        return response.text[:300]
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)[:300]
    return str(error or data.get("message") or data.get("detail") or data)[:300]


def teacher_client_from_spec(teacher: dict | None) -> TeacherClient:
    """Il client dal campo RunSpec.teacher ({option, apiKeyEncrypted}),
    decifrando la chiave nel processo che la usa."""
    from lib.crypto import decrypt_secret

    if not teacher or not teacher.get("apiKeyEncrypted"):
        raise RunRejected(JobErrorCode.teacher_auth_failed, "La pipeline non ha una chiave API del teacher.")
    try:
        api_key = decrypt_secret(teacher["apiKeyEncrypted"])
    except Exception as exc:
        raise RunRejected(
            JobErrorCode.teacher_auth_failed,
            "Impossibile decifrare la chiave API del teacher: TEACHER_API_KEY_ENCRYPTION_KEY del worker è diversa "
            "da quella con cui è stata salvata (o manca dal .env).",
        ) from exc
    return TeacherClient(TeacherModelOption(teacher["option"]), api_key)


def teacher_budget_eur(teacher: dict | None) -> float | None:
    """Il budget della pipeline passato con RunSpec.teacher, se c'è."""
    budget = (teacher or {}).get("budgetEur")
    return float(budget) if budget is not None else None


def check_teacher_key(option: TeacherModelOption, api_key: str) -> dict:
    """Una chiamata minima al teacher per verificare chiave e modello prima
    di creare la pipeline (bloccante: chiamare fuori dall'event loop).
    {ok, model} oppure {ok: False, code, message}."""
    client = TeacherClient(option, api_key, timeout=30, max_retries=1)
    try:
        client.chat([{"role": "user", "content": "Rispondi soltanto: OK"}], max_tokens=16)
    except RunRejected as exc:
        return {"ok": False, "code": exc.code.value, "message": exc.message, "model": client.model}
    return {"ok": True, "model": client.model}
