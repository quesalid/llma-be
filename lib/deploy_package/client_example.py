"""
    Client di prova per il server del pacchetto, con l'SDK ufficiale OpenAI:
    il server è compatibile, quindi basta cambiare base_url.

    Installazione:  pip install openai
    Uso:            python client_example.py "Chi dirige il reparto IT?"
                    python client_example.py              (conversazione interattiva)
    Opzioni:        --url http://localhost:8000/v1   indirizzo del server
                    --max-tokens 256                  lunghezza massima della risposta
"""
import argparse
import time

from openai import OpenAI


def main() -> None:
    parser = argparse.ArgumentParser(description="Client di prova per l'agente (API compatibile OpenAI)")
    parser.add_argument("question", nargs="?", help="domanda singola; senza, conversazione interattiva")
    parser.add_argument("--url", default="http://localhost:8000/v1", help="base URL del server")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    # Il server non controlla la chiave, ma l'SDK ne richiede una.
    client = OpenAI(base_url=args.url, api_key="non-serve")

    if args.question:
        ask(client, [{"role": "user", "content": args.question}], args.max_tokens)
        return

    print(f"Connesso a {args.url}. Scrivi una domanda (riga vuota per uscire).")
    history: list[dict] = []
    while True:
        try:
            question = input("\nTu: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        history.append({"role": "user", "content": question})
        answer = ask(client, history, args.max_tokens)
        history.append({"role": "assistant", "content": answer})


def ask(client: OpenAI, messages: list[dict], max_tokens: int) -> str:
    start = time.time()
    response = client.chat.completions.create(model="agent", messages=messages, max_tokens=max_tokens)
    answer = response.choices[0].message.content
    print(f"Agente: {answer}")
    # "sources" non fa parte dello standard OpenAI: è un campo in più del
    # server, che l'SDK conserva tra i campi extra della risposta.
    sources = (response.model_extra or {}).get("sources") or []
    usage = response.usage
    print(
        f"        [{time.time() - start:.1f}s, {usage.prompt_tokens}+{usage.completion_tokens} token"
        + (f", fonti: {', '.join(sorted(set(sources)))}" if sources else "")
        + "]"
    )
    return answer


if __name__ == "__main__":
    main()
