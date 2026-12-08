"""Qwen adapter/turn regression tests, plus an optional offline smoke test.

python tools/test_qwen_asr.py
python tools/test_qwen_asr.py --audio sample.wav --model D:/Models/Qwen3-ASR-0.6B
"""
import argparse
import faulthandler
import os
import sys
import tempfile
import time
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from app.live_runtime import qwen_asr_runtime as runtime


class QwenAdapterTests(unittest.TestCase):
    def test_language_aliases_and_auto(self):
        for setting, expected in [("auto", None), ("tl", "Filipino"), ("fil", "Filipino"), ("en", "English")]:
            with patch.dict(os.environ, {"QWEN_ASR_LANGUAGE": setting}):
                self.assertEqual(runtime.get_language(), expected)

    def test_mono_validation_and_silent_input(self):
        with patch.object(runtime, "load_model") as loader:
            self.assertEqual(runtime.transcribe(np.zeros(16000), 16000), ("", None))
            loader.assert_not_called()
        for audio, rate in [(np.ones((5, 2)), 16000), (np.ones(10), 0), (np.array([np.nan]), 16000)]:
            with self.assertRaises(ValueError):
                runtime.transcribe(audio, rate)

    def test_asr_receives_audio_without_whisper_prompt_or_forced_alignment(self):
        with patch.dict(os.environ, {"QWEN_ASR_LANGUAGE": "auto"}), patch.object(runtime, "load_model") as loader:
            loader.return_value.transcribe.return_value = [SimpleNamespace(text="  Sige, I will check. ", language="Filipino")]
            text, language = runtime.transcribe(np.ones(16000, dtype=np.float32), 16000)
            self.assertEqual((text, language), ("Sige, I will check.", "Filipino"))
            kwargs = loader.return_value.transcribe.call_args.kwargs
            self.assertIsNone(kwargs["language"])
            self.assertEqual(kwargs["context"], "")
            self.assertFalse(kwargs["return_time_stamps"])

    def test_packaged_path_ignores_development_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "backend/models/Qwen3-ASR-0.6B"
            model.mkdir(parents=True)
            for name in ["config.json", "preprocessor_config.json", "tokenizer_config.json", "model.safetensors"]:
                (model / name).touch()
            with patch.dict(os.environ, {"DESKTOP_APP": "1", "QWEN_ASR_MODEL_PATH": "Z:/missing", "QWEN_ASR_MODEL_NAME": "Qwen3-ASR-0.6B"}), patch.object(runtime, "get_resource_root", return_value=root):
                self.assertEqual(runtime.get_model_path(), model.resolve())

    def test_missing_model_is_not_downloaded(self):
        with patch.dict(os.environ, {"DESKTOP_APP": "0", "QWEN_ASR_MODEL_PATH": "Z:/missing-qwen-asr"}):
            with self.assertRaisesRegex(RuntimeError, "No model is downloaded"):
                runtime.get_model_path()

    def test_warmup_is_non_blocking_and_deduplicated(self):
        pending = Future()
        executor = Mock()
        executor.submit.return_value = pending
        with patch.object(runtime, "_MODEL", None), patch.object(runtime, "_WARMUP_FUTURE", None), patch.object(runtime, "_LOAD_STATUS", "not_started"), patch.object(runtime, "_LOAD_ERROR", None), patch.object(runtime, "_WARMUP_EXECUTOR", executor):
            first = runtime.start_warmup()
            second = runtime.start_warmup()
            self.assertEqual(first["status"], "loading")
            self.assertEqual(second["status"], "loading")
            self.assertEqual(executor.submit.call_count, 1)

    def test_ready_warmup_status_does_not_expose_local_path(self):
        with patch.object(runtime, "_MODEL", object()), patch.object(runtime, "_LOAD_STATUS", "loading"):
            status = runtime.start_warmup()
        self.assertEqual(status["status"], "ready")
        self.assertTrue(status["ready"])
        self.assertNotIn("path", status)


class TranscriptTurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.services import transcription_service
        cls.service = transcription_service

    def test_overlapping_channels_keep_speaker_and_times_and_report_cache(self):
        service = self.service
        with tempfile.TemporaryDirectory() as temp, patch.object(service, "TRANSCRIPT_DIR", Path(temp)), patch.object(service, "TRANSCRIPTION_ENGINE", "qwen3_asr"), patch.object(runtime, "transcribe", return_value=("Sige, I will check.", "Filipino")):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(service.transcribe_and_append_live_segment, "test", np.ones(16000), 16000,
                    end, duration, {"matched_speaker": speaker, "speaker_match_status": "channel_assigned"})
                    for end, duration, speaker in [(15, 5, "investigator"), (14, 3, "interviewee")]]
                for future in futures:
                    future.result()
            transcript = service.get_or_generate_transcript_for_report("test")
            self.assertEqual([(x["start"], x["end"], x["speaker"]) for x in transcript["segments"]],
                             [(10, 15, "Investigator"), (11, 14, "Interviewee")])
            self.assertTrue(all(x["source"] == "live_vad_segment" for x in transcript["segments"]))

    def test_whisper_is_never_loaded_when_qwen_selected(self):
        with patch.object(self.service, "TRANSCRIPTION_ENGINE", "qwen3_asr"), patch.object(self.service, "load_whisper_model") as whisper, patch.object(runtime, "transcribe", return_value=("Hello", "English")):
            self.assertEqual(self.service.transcribe_live_audio_segment(audio=np.ones(8), sample_rate=16000), ("Hello", "English"))
            whisper.assert_not_called()

    def test_full_recording_fallback_uses_vad_offsets(self):
        audio = np.ones(8000, dtype=np.float32)
        windows = [
            {"ok": True, "start_block": 1, "end_block": 3, "audio": audio[:1600]},
            {"ok": True, "start_block": 0, "end_block": 2, "audio": audio[:1600]},
            {"ok": False},
        ]
        vad_runtime = SimpleNamespace(BLOCK_SECONDS=0.05, extract_speech_segment_from_audio=Mock(side_effect=windows))
        decoder = SimpleNamespace(load=Mock(return_value=(audio, 16000)))
        with patch.object(self.service, "TRANSCRIPTION_ENGINE", "qwen3_asr"), patch.object(self.service, "librosa", decoder), patch("app.live_runtime.audio_runtime", vad_runtime, create=True), patch.object(runtime, "transcribe", return_value=("Sample", "English")), patch.object(self.service, "estimate_segment_speaker", return_value=("Unknown Speaker", {})):
            transcript = self.service.transcribe_session_audio("test", Path("unused.wav"))
            self.assertEqual([(x["start"], x["end"]) for x in transcript["segments"]], [(0.05, 0.15), (0.15, 0.25)])
            self.assertTrue(all(x["speaker"] == "Unknown Speaker" for x in transcript["segments"]))

    def test_failure_does_not_create_empty_turn(self):
        with patch.object(self.service, "TRANSCRIPTION_ENGINE", "qwen3_asr"), patch.object(runtime, "transcribe", side_effect=RuntimeError("test failure")), patch.object(self.service, "append_transcript_segment") as append:
            with self.assertLogs(self.service.__name__, level="ERROR"):
                result = self.service.transcribe_and_append_live_segment("test", np.ones(8), 16000, 4, 1, {})
            self.assertIsNone(result)
            append.assert_not_called()

    def test_pending_turns_are_reported_without_running_another_model(self):
        service = self.service
        queued = Future()
        with tempfile.TemporaryDirectory() as temp, patch.object(service, "TRANSCRIPT_DIR", Path(temp) / "transcripts"), patch.object(service, "TRANSCRIPTION_PENDING_DIR", Path(temp) / "pending"), patch.object(service, "_LIVE_PENDING", {}), patch.object(service, "_PENDING_BATCHES", {}), patch.object(service, "TRANSCRIPTION_BATCH_IDLE_FLUSH_SECONDS", 60), patch.object(service, "_TRANSCRIPTION_EXECUTOR") as executor:
            executor.submit.return_value = queued
            future = service.append_live_transcript_segment_async(session_id="test", audio=np.ones(10),
                sample_rate=16000, timestamp=5, segment_duration=1, speaker_match={})
            self.assertFalse(future.done())
            self.assertEqual(service.get_or_generate_transcript_for_report("test")["status"], "processing")
            service.flush_session_transcription_batches("test")
            executor.submit.assert_called_once()
            service.append_transcript_segment(session_id="test", segment={
                "turn_id": "first", "source": "live_vad_segment", "start": 1, "end": 2,
                "speaker": "Interviewee", "text": "Previously completed turn"})
            partial = service.get_or_generate_transcript_for_report("test")
            self.assertIn("still processing", partial["note"])
            self.assertEqual(len(partial["segments"]), 1)
            queued.set_result(None)
            self.assertIsNone(future.result())
            self.assertNotIn("test", service._LIVE_PENDING)
            self.assertIsNone(service.get_or_generate_transcript_for_report("test")["note"])

    def test_session_status_blocks_report_until_pending_turns_finish(self):
        service = self.service
        with tempfile.TemporaryDirectory() as temp, patch.object(service, "TRANSCRIPT_DIR", Path(temp) / "transcripts"), patch.object(service, "_LIVE_PENDING", {"test": 2}), patch.object(service, "_PENDING_BATCHES", {}):
            processing = service.get_session_transcription_status("test")
            self.assertTrue(processing["is_processing"])
            self.assertFalse(processing["report_ready"])
            self.assertEqual(processing["pending_segment_count"], 2)

        with tempfile.TemporaryDirectory() as temp, patch.object(service, "TRANSCRIPT_DIR", Path(temp) / "transcripts"), patch.object(service, "_LIVE_PENDING", {}), patch.object(service, "_PENDING_BATCHES", {}):
            service.append_transcript_segment(session_id="test", segment={
                "turn_id": "completed", "source": "live_vad_segment", "start": 1,
                "end": 2, "speaker": "Interviewee", "text": "Completed transcript turn",
            })
            ready = service.get_session_transcription_status("test")
            self.assertEqual(ready["status"], "ready")
            self.assertTrue(ready["report_ready"])
            self.assertEqual(ready["completed_turn_count"], 1)

    def test_queue_submission_failure_clears_pending_state(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(self.service, "TRANSCRIPTION_PENDING_DIR", Path(temp)), patch.object(self.service, "_PENDING_BATCHES", {}), patch.object(self.service, "_LIVE_PENDING", {}), patch.object(self.service, "TRANSCRIPTION_BATCH_IDLE_FLUSH_SECONDS", 60), patch.object(self.service, "_TRANSCRIPTION_EXECUTOR") as executor:
            executor.submit.side_effect = RuntimeError("executor unavailable")
            self.service.append_live_transcript_segment_async(session_id="test", audio=np.ones(10),
                sample_rate=16000, timestamp=5, segment_duration=1, speaker_match={})
            with self.assertRaises(RuntimeError):
                self.service.flush_session_transcription_batches("test")
            self.assertNotIn("test", self.service._LIVE_PENDING)

    def test_same_channel_segments_are_batched_with_timeline_gap(self):
        service = self.service
        with tempfile.TemporaryDirectory() as temp, patch.object(service, "TRANSCRIPT_DIR", Path(temp) / "transcripts"), patch.object(service, "TRANSCRIPTION_PENDING_DIR", Path(temp) / "pending"), patch.object(service, "transcribe_live_audio_segment_with_metadata", return_value=("Sige, I will check it.", "tl", "whisper")) as transcribe:
            completion = Future()
            first_audio = np.ones(16000, dtype=np.float32)
            second_audio = np.ones(16000, dtype=np.float32)
            first = service.persist_pending_transcript_segment(session_id="test", audio=np.ones(16000), sample_rate=16000,
                start=1.0, end=2.0, channel_key="interviewee",
                speaker_match={"matched_speaker": "interviewee", "capture_channel": "interviewee"}, completion=completion,
                source_segment_id=service.build_live_source_segment_id(session_id="test", channel_key="interviewee", start=1.0, end=2.0, audio=first_audio))
            second = service.persist_pending_transcript_segment(session_id="test", audio=np.ones(16000), sample_rate=16000,
                start=2.5, end=3.5, channel_key="interviewee",
                speaker_match={"matched_speaker": "interviewee", "capture_channel": "interviewee"}, completion=Future(),
                source_segment_id=service.build_live_source_segment_id(session_id="test", channel_key="interviewee", start=2.5, end=3.5, audio=second_audio))
            transcript = service.transcribe_and_append_live_batch("test", [first.metadata, second.metadata])
            saved = transcript["segments"][0]
            self.assertEqual((saved["source"], saved["speaker"], saved["vad_segment_count"]),
                             ("live_vad_batch", "Interviewee", 2))
            self.assertEqual((saved["start"], saved["end"], saved["transcription_engine"]),
                             (1.0, 3.5, "whisper"))
            self.assertEqual(transcribe.call_args.kwargs["audio"].size, 40000)

    def test_retry_of_same_vad_segment_is_not_queued_twice(self):
        service = self.service
        with tempfile.TemporaryDirectory() as temp, patch.object(service, "TRANSCRIPT_DIR", Path(temp) / "transcripts"), patch.object(service, "TRANSCRIPTION_PENDING_DIR", Path(temp) / "pending"), patch.object(service, "_PENDING_BATCHES", {}), patch.object(service, "_LIVE_PENDING", {}), patch.object(service, "TRANSCRIPTION_BATCH_IDLE_FLUSH_SECONDS", 60):
            audio = np.ones(16000, dtype=np.float32)
            first = service.append_live_transcript_segment_async(session_id="test", audio=audio,
                sample_rate=16000, timestamp=2, segment_duration=1,
                speaker_match={"matched_speaker": "interviewee"})
            retry = service.append_live_transcript_segment_async(session_id="test", audio=audio,
                sample_rate=16000, timestamp=2, segment_duration=1,
                speaker_match={"matched_speaker": "interviewee"})
            self.assertFalse(first.done())
            self.assertTrue(retry.done())
            self.assertEqual(service._LIVE_PENDING["test"], 1)

    def test_whisper_failure_uses_explicit_qwen_fallback(self):
        service = self.service
        with patch.object(service, "TRANSCRIPTION_ENGINE", "whisper"), patch.object(service, "TRANSCRIPTION_FALLBACK_ENGINE", "qwen3_asr"), patch.object(service, "transcribe_whisper_audio_segment", side_effect=RuntimeError("missing model")), patch.object(runtime, "transcribe", return_value=("Fallback text", "Filipino")):
            result = service.transcribe_live_audio_segment_with_metadata(audio=np.ones(16000), sample_rate=16000)
        self.assertEqual(result, ("Fallback text", "Filipino", "qwen3_asr_fallback"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--timeout", type=int, default=180, help="Hard limit for the actual smoke-test process.")
    args = parser.parse_args()
    if not args.audio:
        unittest.main(argv=[sys.argv[0]])
        return
    if args.model:
        os.environ["QWEN_ASR_MODEL_PATH"] = str(args.model)
    def timed_out():
        print("Qwen smoke test exceeded its time limit.", flush=True)
        faulthandler.dump_traceback()
        os._exit(124)
    watchdog = threading.Timer(args.timeout, timed_out)
    watchdog.daemon = True
    watchdog.start()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import soundfile as sf
    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    print("Loading local Qwen3-ASR...", flush=True)
    started = time.perf_counter()
    runtime.load_model()
    print(f"Loaded in {time.perf_counter() - started:.1f}s; transcribing...", flush=True)
    started = time.perf_counter()
    text, language = runtime.transcribe(audio, sr)
    print(f"Language: {language}\nText: {text}\nInference seconds: {time.perf_counter() - started:.1f}", flush=True)
    if not text:
        raise RuntimeError("Smoke test returned no speech text.")
    watchdog.cancel()


if __name__ == "__main__":
    main()
