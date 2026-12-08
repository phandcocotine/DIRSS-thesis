import os
import sys
from pathlib import Path


def get_resource_root() -> Path:
    env_root = os.getenv("APP_RESOURCE_ROOT")
    if env_root:
        return Path(env_root).resolve()

    pyinstaller_root = getattr(sys, "_MEIPASS", None)
    if pyinstaller_root:
        return Path(pyinstaller_root).resolve()

    return Path(__file__).resolve().parents[2]


def resource_path(*parts: str) -> Path:
    return get_resource_root().joinpath(*parts)


def get_runtime_dir() -> Path:
    env_runtime_dir = os.getenv("APP_RUNTIME_DIR")
    if env_runtime_dir:
        runtime_dir = Path(env_runtime_dir).resolve()
    else:
        runtime_dir = Path(__file__).resolve().parents[2] / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return runtime_dir
