"""
    Runner locali: il codice che esegue davvero una fase sulla GPU della
    macchina, lanciato da LocalGpuBackend in un processo separato con
    `python -m lib.runners <run_dir>`.

    Un runner è un modulo con una funzione `run(ctx: RunContext) -> None`,
    registrato in lib.runners.registry.RUNNER_MODULES, che:
    - legge la fase da eseguire da ctx.spec (tipo, config, formato, ...);
    - riporta l'avanzamento con ctx.report_progress(percent, message);
    - a fine lavoro registra i risultati con ctx.set_outputs(metrics, artifacts);
    - per riprendere dopo una pausa usa ctx.checkpoint_dir (il processo viene
      terminato e rilanciato da capo: senza checkpoint si riparte da zero).
    Un'eccezione non gestita fa fallire il run con il suo messaggio.

    Questo __init__ resta volutamente vuoto: il pacchetto viene importato sia
    dal worker (tramite lib.backends) sia dal processo runner, e qualunque
    import qui creerebbe un ciclo lib.runners -> lib.backends -> lib.runners.
"""
