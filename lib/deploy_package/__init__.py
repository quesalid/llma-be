"""
    File copiati così come sono nel pacchetto di deployment (vedi
    lib.runners.deploy). server.py non importa nulla da lib: deve girare
    fuori dalla pipeline, con le sole dipendenze di requirements.txt.

    RUNTIME_MODULES: i moduli che server.py importa come file accanto a sé,
    gli stessi della pipeline, così ricerca, prompt e controlli sono
    identici. copy_runtime li copia in una cartella (il pacchetto, o una
    cartella temporanea nei test).
"""
import shutil
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent
LIB = TEMPLATE.parent
RUNTIME_MODULES = {
    "lexical.py": LIB / "runners" / "lexical.py",
    "tool_prompt.py": LIB / "runners" / "tool_prompt.py",
    "agent_tools.py": TEMPLATE / "agent_tools.py",
    "guardrails.py": TEMPLATE / "guardrails.py",
    "calculator.py": LIB / "tools" / "sim" / "calculator.py",
    "sql_guard.py": LIB / "tools" / "sql_guard.py",
}


def copy_runtime(folder: Path) -> None:
    for name, source in RUNTIME_MODULES.items():
        shutil.copyfile(source, folder / name)
