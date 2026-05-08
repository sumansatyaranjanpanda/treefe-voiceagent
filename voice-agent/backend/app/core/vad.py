"""
Voice Activity Detection (VAD) module.

Primary:  Silero VAD via PyTorch — high-accuracy ML model.
Fallback: Energy-based VAD (RMS threshold) — used if torch/torchaudio
          fails to load. Less accurate but always available.

Either path runs synchronous inference in a thread pool to avoid
blocking the async event loop.
"""

import asyncio
import warnings
from typing import TypedDict

import numpy as np

# Suppress PyTorch/Silero warnings
warnings.filterwarnings("ignore", category=UserWarning)

from app.config import get_settings
from app.exceptions import VADError
from app.logger import get_logger

logger = get_logger(__name__)


# ── Pre-load Silero VAD model once at import time ────────────────────────
# torch.hub.load blocks for 3-7s on CPU — doing it per-session freezes the
# async event loop. Load once here; SessionVAD instances borrow this model.
_SILERO_MODEL = None
_SILERO_TORCH = None

try:
    import torch as _torch

    _torch.set_num_threads(1)
    logger.info("loading_silero_vad")
    _model, _ = _torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
        trust_repo=True,
    )
    _model.eval()
    _SILERO_MODEL = _model
    _SILERO_TORCH = _torch
    logger.info("silero_vad_loaded")
except Exception as _exc:
    logger.warning(
        "silero_vad_load_failed_using_energy_fallback",
        error=str(_exc),
        error_type=type(_exc).__name__,
    )


# ── Hysteresis thresholds for energy-based VAD ───────────────────────────
# Two thresholds prevent noise oscillation:
#   - To START speech, RMS must exceed _SPEECH_START_RMS (high bar)
#   - To END speech (silence), RMS must drop below _SPEECH_CONTINUE_RMS
#   - In the gap, current state is preserved (= "continued speech" if speaking)
# This is how production VAD (WebRTC, Silero) avoids false re-triggers.
_SPEECH_START_RMS = 280.0      # need this to BEGIN speech
_SPEECH_CONTINUE_RMS = 130.0   # below this = real silence (when in speech)

# Periodic RMS sampling for tuning (logged once every ~3 seconds)
_RMS_LOG_INTERVAL_CHUNKS = 30


class VADResult(TypedDict):
    """Result of processing an audio chunk for VAD."""
    is_speech: bool
    event: str | None  # "speech_start" or "speech_end"
    buffered_audio: bytes | None
    speech_prob: float


class SessionVAD:
    """
    Stateful Voice Activity Detector for a single WebSocket session.

    Buffers audio during speech and emits start/end events based on
    silence thresholds. Tries Silero VAD; falls back to RMS-energy VAD.
    """

    def __init__(self) -> None:
        """
        Initialize VAD state and load the model.

        If Silero/torch fails to load, automatically falls back to
        energy-based detection — never raises.
        """
        self._settings = get_settings()
        self._sample_rate = self._settings.sample_rate
        self._chunk_duration_ms = self._settings.chunk_duration_ms

        # ── Smart endpointing parameters ────────────────────────────────────
        # Silence ms required to declare end-of-utterance.
        # Too short = cuts off mid-thought ("umm" pause). Too long = laggy.
        # 700ms is the production sweet-spot used by Perplexity / Vapi.
        self._silence_threshold_ms = self._settings.vad_silence_threshold_ms
        self._silence_chunk_limit = max(
            1, self._silence_threshold_ms // self._chunk_duration_ms
        )

        # Require N consecutive speech chunks before declaring speech_start.
        # Filters single-spike noise (door slams, key clicks).
        self._speech_start_confirm_chunks = max(
            1, self._settings.vad_speech_start_confirm_ms // self._chunk_duration_ms
        )

        # Reject utterances shorter than this — likely noise / cough.
        # If buffered speech < this, we silently drop on speech_end.
        self._min_utterance_ms = self._settings.vad_min_utterance_ms
        self._min_utterance_chunks = max(
            1, self._min_utterance_ms // self._chunk_duration_ms
        )

        self.reset()

        # Borrow the module-level pre-loaded Silero model (loaded at import time).
        # This avoids blocking the async event loop on every new WebSocket connection.
        if _SILERO_MODEL is not None:
            self._use_energy_fallback = False
            self._model = _SILERO_MODEL
            self._torch = _SILERO_TORCH
        else:
            self._use_energy_fallback = True
            self._model = None

    def reset(self) -> None:
        """Clear the audio buffer and reset all internal state."""
        self.is_speaking = False
        self.audio_buffer: list[bytes] = []
        self.silence_count = 0
        self.speech_start_time: float | None = None
        # Pre-trigger buffer: holds audio chunks BEFORE we declare speech_start,
        # so when start fires we keep the lead-in audio (don't lose syllables).
        self._pretrigger_buffer: list[bytes] = []
        self._consecutive_speech_chunks = 0
        # Total chunks of actual speech in current utterance — used to reject noise.
        self._speech_chunk_count = 0

    # --- Inference paths ----------------------------------------------------

    def _infer_silero(self, pcm_bytes: bytes) -> float:
        """Silero ML inference. Returns speech probability 0.0–1.0."""
        torch = self._torch

        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        # Silero VAD expects exactly 512-sample chunks at 16kHz
        chunk_size = 512
        probs: list[float] = []

        for i in range(0, len(audio_float32), chunk_size):
            chunk = audio_float32[i:i + chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)), "constant")
            tensor = torch.from_numpy(chunk).unsqueeze(0)
            prob = self._model(tensor, self._sample_rate).item()
            probs.append(prob)

        return sum(probs) / len(probs) if probs else 0.0

    def _infer_energy(self, pcm_bytes: bytes) -> float:
        """
        Energy-based fallback with hysteresis.

        Returns 1.0 (speech) or 0.0 (silence). Two thresholds based on
        current speaking state:

          - When NOT speaking: need RMS >= _SPEECH_START_RMS to begin.
            This is the strict "start of utterance" threshold.

          - When speaking: keep returning speech as long as RMS >=
            _SPEECH_CONTINUE_RMS. Only return silence on real quiet.
            This prevents minor noise from resetting the silence counter
            mid-utterance.

        Not a real probability — binary 0/1 rendered as float so the
        downstream pipeline (which uses a 0.5 threshold) treats it
        consistently with Silero's true probability output.
        """
        if not pcm_bytes:
            return 0.0
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if audio_int16.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(audio_int16 ** 2)))

        # Periodic logging so we can tune by watching real values
        self._rms_log_counter = getattr(self, "_rms_log_counter", 0) + 1
        if self._rms_log_counter % _RMS_LOG_INTERVAL_CHUNKS == 0:
            logger.debug(
                "vad_rms_sample",
                rms=round(rms, 1),
                state="speaking" if self.is_speaking else "idle",
                start_thresh=_SPEECH_START_RMS,
                continue_thresh=_SPEECH_CONTINUE_RMS,
            )

        # Hysteresis: different threshold based on current state
        if self.is_speaking:
            return 1.0 if rms >= _SPEECH_CONTINUE_RMS else 0.0
        else:
            return 1.0 if rms >= _SPEECH_START_RMS else 0.0

    def _infer(self, pcm_bytes: bytes) -> float:
        """Dispatch to whichever inference engine is active."""
        if self._use_energy_fallback:
            return self._infer_energy(pcm_bytes)
        return self._infer_silero(pcm_bytes)

    # --- Public API ---------------------------------------------------------

    async def process_chunk(self, pcm_bytes: bytes) -> VADResult:
        """
        Process an audio chunk in a background thread and update state.

        Returns a VADResult with speech probability and (optionally) a
        speech_start / speech_end event.
        """
        loop = asyncio.get_running_loop()

        try:
            prob = await loop.run_in_executor(None, self._infer, pcm_bytes)
        except Exception as exc:
            logger.error("vad_inference_failed", error=str(exc))
            raise VADError(
                message=f"VAD inference failed: {exc}",
                code="VAD_INFERENCE_ERROR",
            )

        # Hysteresis on the speech probability:
        #   - To START speech: prob > 0.55 (strict, avoids false starts)
        #   - To CONTINUE speech: prob > 0.30 (loose, ignores minor dips)
        # The energy fallback already does this internally and returns
        # binary 0/1, so this also works for it (1.0 > both thresholds).
        if self.is_speaking:
            is_speech = prob > 0.30
        else:
            is_speech = prob > 0.55

        event: str | None = None
        buffered_audio: bytes | None = None

        if is_speech:
            # ── SPEECH CHUNK ────────────────────────────────────────────────
            self.silence_count = 0
            self._consecutive_speech_chunks += 1

            if not self.is_speaking:
                # Not yet declared "speaking" — accumulate in pre-trigger buffer
                # so we don't lose the start of the word.
                self._pretrigger_buffer.append(pcm_bytes)
                # Cap pre-trigger buffer so it doesn't grow unbounded
                if len(self._pretrigger_buffer) > self._speech_start_confirm_chunks * 3:
                    self._pretrigger_buffer.pop(0)

                # Confirm speech_start only after N consecutive speech chunks
                if self._consecutive_speech_chunks >= self._speech_start_confirm_chunks:
                    self.is_speaking = True
                    event = "speech_start"
                    # Move pre-trigger audio into the main buffer so we don't lose it
                    self.audio_buffer.extend(self._pretrigger_buffer)
                    self._pretrigger_buffer = []
                    self._speech_chunk_count = self._consecutive_speech_chunks
            else:
                # Already speaking — just append
                self.audio_buffer.append(pcm_bytes)
                self._speech_chunk_count += 1
        else:
            # ── SILENCE CHUNK ───────────────────────────────────────────────
            self._consecutive_speech_chunks = 0

            if self.is_speaking:
                # In an utterance — count silence toward end-of-speech threshold
                self.silence_count += 1
                self.audio_buffer.append(pcm_bytes)  # keep brief silences

                if self.silence_count >= self._silence_chunk_limit:
                    self.is_speaking = False

                    # Reject utterance if it was too short (cough / noise burst)
                    if self._speech_chunk_count < self._min_utterance_chunks:
                        logger.info(
                            "vad_utterance_too_short_dropped",
                            speech_chunks=self._speech_chunk_count,
                            min_required=self._min_utterance_chunks,
                        )
                        # Drop everything — don't fire speech_end
                        self.audio_buffer = []
                        self.silence_count = 0
                        self._speech_chunk_count = 0
                    else:
                        # Real utterance — emit speech_end with full audio
                        event = "speech_end"
                        buffered_audio = b"".join(self.audio_buffer)
                        self.audio_buffer = []
                        self.silence_count = 0
                        self._speech_chunk_count = 0
            else:
                # Not speaking and silent — clear pre-trigger so noise doesn't accumulate
                if self._pretrigger_buffer:
                    self._pretrigger_buffer = []

        return {
            "is_speech": is_speech,
            "event": event,
            "buffered_audio": buffered_audio,
            "speech_prob": prob,
        }
