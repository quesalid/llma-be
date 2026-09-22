import shutil

import psutil
import pynvml

APP_VERSION = "0.1.0"


def _format_bytes(n: int) -> str:
    return f"{n / (1024 ** 3):.1f} GB"


def _get_gpu_info() -> tuple[bool, str, str]:
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return True, name, _format_bytes(memory.total)
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return False, "none", "0 GB"


def get_backend_info() -> dict:
    gpu_available, gpu_type, gpu_memory_size = _get_gpu_info()
    ram_size = _format_bytes(psutil.virtual_memory().total)
    disk_size = _format_bytes(shutil.disk_usage("/").total)

    return {
        "version": APP_VERSION,
        "status": "ok",
        "GPU": "available" if gpu_available else "unavailable",
        "GPU_type": gpu_type,
        "GPU_memory_size": gpu_memory_size,
        "RAM_size": ram_size,
        "Disk_size": disk_size,
    }
