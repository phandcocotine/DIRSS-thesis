# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata


PROJECT_ROOT = Path.cwd()
mediapipe_datas = collect_data_files(
    "mediapipe",
    includes=[
        "modules/**/*.binarypb",
        "modules/**/*.tflite",
        "modules/**/*.task",
    ],
)
mediapipe_hiddenimports = collect_submodules("mediapipe.solutions")
speechbrain_datas = collect_data_files("speechbrain")
llama_cpp_datas = collect_data_files("llama_cpp")
llama_cpp_binaries = collect_dynamic_libs("llama_cpp")
ctranslate2_binaries = collect_dynamic_libs("ctranslate2")
av_binaries = collect_dynamic_libs("av")
qwen_datas = collect_data_files("qwen_asr") + collect_data_files("nagisa")
qwen_imports = collect_submodules(
    "qwen_asr", filter=lambda name: ".vllm" not in name and ".cli" not in name,
)
for distribution in ("qwen-asr", "transformers", "accelerate", "huggingface-hub",
                     "safetensors", "tokenizers", "nagisa", "DyNet38", "soynlp"):
    qwen_datas += copy_metadata(distribution)


a = Analysis(
    [str(PROJECT_ROOT / "backend" / "desktop_server.py")],
    pathex=[str(PROJECT_ROOT), str(PROJECT_ROOT / "backend")],
    binaries=llama_cpp_binaries + ctranslate2_binaries + av_binaries,
    datas=(
        mediapipe_datas
        + speechbrain_datas
        + llama_cpp_datas
        + qwen_datas
    ),
    hiddenimports=[
        "app.main",
        "app.models",
        "app.live_runtime.speaker_runtime",
        "app.live_runtime.qwen_asr_runtime",
        *qwen_imports,
        "transformers.models.whisper.processing_whisper",
        "transformers.models.whisper.feature_extraction_whisper",
        "transformers.models.qwen2.tokenization_qwen2_fast",
        *mediapipe_hiddenimports,
        "llama_cpp",
        "ctranslate2",
        "av",
        "ml.audio.train_cnn_audio",
        "ml.facial.extract_casme2_features",
        "ml.facial.extract_casme2_objective_motion_features",
        "faster_whisper",
        "speechbrain.inference.speaker",
        "sklearn.ensemble._forest",
        "sklearn.tree._tree",
        "sklearn.neighbors._partition_nodes",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.loops.asyncio",
        "uvicorn.lifespan.on",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "IPython",
        "jupyter",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="backend-server",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="backend-server",
)
