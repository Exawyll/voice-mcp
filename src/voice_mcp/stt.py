"""Reconnaissance vocale temps réel via Gradium STT (UE), VAD sémantique et barge-in."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from gradium.client import GradiumClient

from voice_mcp.config import VoiceConfig, configure_ssl, load_keywords, mic_barge_in_active, require_gradium_key
from voice_mcp.state import interrupt_requested_since, set_speaking
from voice_mcp.tts import TTSEngine, nettoyer_pour_oral

logger = logging.getLogger("voice_mcp.stt")

SAMPLE_RATE = 24_000
BLOCK_SIZE = 1_920  # 80 ms à 24 kHz
FRAME_DURATION_S = 0.08
PRE_ROLL_FRAMES = 6  # 480 ms conservés avant le déclenchement barge-in


@dataclass(frozen=True)
class TranscriptionResult:
    """Résultat d'une écoute micro transcrite."""

    text: str
    duration_s: float
    stop_reason: str
    interrupted_tts: bool = False
    barge_in_peak_rms: float = 0.0


class TurnDetector:
    """Détecteur de fin de tour basé sur les prédictions VAD sémantiques (80 ms/pas)."""

    def __init__(
        self,
        vad_threshold: float = 0.55,
        silence_seconds: float = 0.25,
        frame_duration_s: float = FRAME_DURATION_S,
        min_speech_steps: int = 3,
    ) -> None:
        self.vad_threshold = vad_threshold
        self.silence_seconds = silence_seconds
        self.frame_duration_s = frame_duration_s
        self.min_speech_steps = max(1, min_speech_steps)
        self.has_speech = False
        self.has_text = False
        self.speech_steps = 0
        self.silence_steps = 0
        self.total_steps = 0
        self.should_stop = False

    def on_text(self, text: str) -> None:
        """Signale qu'un segment de texte non vide a été reconnu."""
        if text.strip():
            self.has_text = True
            self.has_speech = True
            self.speech_steps = self.min_speech_steps
            self.silence_steps = 0

    def on_vad(self, inactivity_prob: float) -> bool:
        """Met à jour l'état après un pas VAD et indique s'il faut arrêter l'écoute."""
        self.total_steps += 1
        if inactivity_prob < self.vad_threshold:
            if not self.has_speech:
                self.speech_steps += 1
                if self.speech_steps >= self.min_speech_steps:
                    self.has_speech = True
            self.silence_steps = 0
            return False

        if not self.has_speech:
            self.speech_steps = 0
            return False

        # Ne jamais couper en vad_silence tant qu'aucun mot n'a été transcrit :
        # évite de fermer le micro en 1,7 s sur un simple bruit ambiant.
        if not self.has_text:
            return False

        self.silence_steps += 1
        if self.silence_steps * self.frame_duration_s >= self.silence_seconds:
            self.should_stop = True
        return self.should_stop


class BargeInDetector:
    """Détecteur acoustique d'interruption (barge-in) sur frames PCM int16."""

    def __init__(self, rms_threshold: float = 0.012, min_frames: int = 3) -> None:
        self.rms_threshold = rms_threshold
        self.min_frames = max(1, min_frames)
        self.consecutive = 0
        self.peak_rms = 0.0

    @staticmethod
    def compute_rms(pcm_int16_bytes: bytes) -> float:
        """Calcule le niveau RMS normalisé dans [0.0, 1.0] d'un buffer PCM int16."""
        if not pcm_int16_bytes:
            return 0.0
        samples = np.frombuffer(pcm_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples * samples)))

    def feed(self, pcm_int16_bytes: bytes) -> bool:
        """Retourne True dès que l'énergie vocale dépasse le seuil sur `min_frames` frames."""
        rms = self.compute_rms(pcm_int16_bytes)
        if rms > self.peak_rms:
            self.peak_rms = rms
        if rms >= self.rms_threshold:
            self.consecutive += 1
            return self.consecutive >= self.min_frames
        self.consecutive = 0
        return False


def play_tone_sequence(tones: list[tuple[float, float]], *, blocking: bool = True) -> None:
    """Joue une courte séquence de bips `(freq_hz, duration_s)` sans bloquer en cas d'erreur audio."""
    try:
        parts = []
        gap = np.zeros(int(SAMPLE_RATE * 0.025), dtype=np.float32)
        for idx, (freq_hz, duration_s) in enumerate(tones):
            t = np.linspace(0.0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False, dtype=np.float32)
            envelope = np.sin(np.pi * t / duration_s).astype(np.float32)
            parts.append(0.12 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32) * envelope)
            if idx < len(tones) - 1:
                parts.append(gap)
        if parts:
            sd.play(np.concatenate(parts), SAMPLE_RATE, blocking=blocking)
    except Exception:
        logger.debug("Séquence audio ignorée (périphérique indisponible)", exc_info=True)


def _play_beep(freq_hz: float, duration_s: float = 0.07, *, blocking: bool = True) -> None:
    """Joue un bref bip d'indication micro (silencieux si périphérique indisponible)."""
    play_tone_sequence([(freq_hz, duration_s)], blocking=blocking)


def _extract_inactivity_prob(msg: dict) -> float | None:
    vad = msg.get("vad")
    if not isinstance(vad, list) or not vad:
        return None
    # Cibler l'horizon 2.0 s (recommandé par Gradium pour équilibrer réactivité et fin de phrase).
    with_horizon = [entry for entry in vad if isinstance(entry, dict) and "horizon_s" in entry and "inactivity_prob" in entry]
    if with_horizon:
        target = min(with_horizon, key=lambda entry: abs(float(entry["horizon_s"]) - 2.0))
        return float(target["inactivity_prob"])
    target = vad[2] if len(vad) >= 3 else vad[-1]
    if isinstance(target, dict) and "inactivity_prob" in target:
        return float(target["inactivity_prob"])
    return None


def _build_stt_config(config: VoiceConfig, extra_keywords: list[str] | None) -> dict[str, object]:
    keywords = load_keywords([*config.keywords, *(extra_keywords or [])])
    json_config: dict[str, object] = {
        "language": config.stt_language,
        "delay_in_frames": config.stt_delay_frames,
    }
    if keywords:
        json_config["keywords"] = {
            "words": keywords,
            "boost": int(round(config.stt_keywords_boost)),
        }
    return json_config


async def _stream_queue_to_gradium(
    config: VoiceConfig,
    audio_queue: asyncio.Queue[bytes | None],
    stop_event: asyncio.Event,
    *,
    prefill: list[bytes] | None = None,
    timeout_s: float,
    extra_keywords: list[str] | None = None,
    on_partial: Callable[[str], None] | None = None,
    debug_vad: bool = False,
    initial_speech: bool = False,
) -> tuple[str, float, str]:
    api_key = require_gradium_key(config)
    json_config = _build_stt_config(config, extra_keywords)
    client = GradiumClient(base_url=config.gradium_base_url, api_key=api_key)
    detector = TurnDetector(
        vad_threshold=config.stt_vad_threshold,
        silence_seconds=config.stt_silence_seconds,
    )
    if initial_speech:
        detector.has_speech = True
        detector.speech_steps = detector.min_speech_steps

    segments: list[str] = []
    stop_reason = "end_of_stream"
    start_ts = time.monotonic()

    initial_silence_limit = (
        min(config.stt_initial_silence_seconds, 4.0)
        if initial_speech
        else config.stt_initial_silence_seconds
    )

    def _request_stop(reason: str) -> None:
        nonlocal stop_reason
        if not stop_event.is_set():
            stop_reason = reason
            stop_event.set()
            audio_queue.put_nowait(None)

    async with client.stt_realtime(
        model_name="default",
        input_format="pcm",
        log_level="warning",
        json_config=json_config,
    ) as stt:
        async def _sender() -> None:
            for pre_chunk in prefill or ():
                if stop_event.is_set():
                    break
                await stt.send_audio(pre_chunk)
            while True:
                chunk = await audio_queue.get()
                if chunk is None:
                    break
                await stt.send_audio(chunk)
            with contextlib.suppress(Exception):
                await stt.send_eos()

        async def _receiver() -> None:
            async for msg in stt:
                msg_type = msg.get("type")
                if msg_type == "text":
                    piece = str(msg.get("text", "")).strip()
                    if piece:
                        segments.append(piece)
                        detector.on_text(piece)
                        if on_partial is not None:
                            on_partial(piece)
                elif msg_type == "step":
                    prob = _extract_inactivity_prob(msg)
                    if debug_vad and detector.total_steps % 5 == 0:
                        horizons = [
                            (e.get("horizon_s"), round(float(e.get("inactivity_prob", 0.0)), 3))
                            for e in (msg.get("vad") or [])
                            if isinstance(e, dict)
                        ]
                        logger.info(
                            "[VAD] step=%d has_speech=%s has_text=%s horizons=%s",
                            detector.total_steps,
                            detector.has_speech,
                            detector.has_text,
                            horizons,
                        )
                    if prob is not None and detector.on_vad(prob):
                        _request_stop("vad_silence")
                    elapsed = time.monotonic() - start_ts
                    if not detector.has_text and elapsed >= initial_silence_limit:
                        _request_stop("initial_silence")
                elif msg_type == "end_of_stream":
                    break
                elif msg_type == "log":
                    logger.warning("Gradium STT serveur : %s", msg.get("message"))

        async def _watchdog() -> None:
            await asyncio.sleep(timeout_s)
            _request_stop("timeout")

        watchdog_task = asyncio.create_task(_watchdog())
        try:
            await asyncio.gather(_sender(), _receiver())
        finally:
            watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog_task

    return " ".join(segments).strip(), round(time.monotonic() - start_ts, 2), stop_reason


async def listen_gradium(
    config: VoiceConfig,
    *,
    timeout_s: float | None = None,
    extra_keywords: list[str] | None = None,
    on_partial: Callable[[str], None] | None = None,
    debug_vad: bool = False,
) -> TranscriptionResult:
    """Écoute le micro en streaming vers Gradium STT et s'arrête en fin de tour."""
    configure_ssl()
    require_gradium_key(config)
    max_s = timeout_s if timeout_s is not None else config.stt_max_seconds

    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    stop_event = asyncio.Event()

    if config.beep_enabled:
        await asyncio.to_thread(_play_beep, 660.0)
        await asyncio.sleep(0.08)

    def _mic_callback(indata: np.ndarray, _frames: int, _time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            logger.debug("État flux micro : %s", status)
        if not stop_event.is_set():
            loop.call_soon_threadsafe(audio_queue.put_nowait, bytes(indata))

    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype="int16",
            callback=_mic_callback,
        ):
            text, duration_s, stop_reason = await _stream_queue_to_gradium(
                config,
                audio_queue,
                stop_event,
                timeout_s=max_s,
                extra_keywords=extra_keywords,
                on_partial=on_partial,
                debug_vad=debug_vad,
            )
    finally:
        if config.beep_enabled:
            await asyncio.to_thread(_play_beep, 440.0)

    return TranscriptionResult(text=text, duration_s=duration_s, stop_reason=stop_reason)


async def listen_gradium_push_to_talk(
    config: VoiceConfig,
    release_event: asyncio.Event,
    *,
    max_s: float = 120.0,
    extra_keywords: list[str] | None = None,
    on_partial: Callable[[str], None] | None = None,
    prefill_chunks: list[bytes] | None = None,
    existing_queue: asyncio.Queue[bytes | None] | None = None,
    on_stop_capture: Callable[[], None] | None = None,
    tail_s: float = 0.25,
) -> TranscriptionResult:
    """Streame le micro vers Gradium STT tant que `release_event` n'est pas déclenché."""
    configure_ssl()
    api_key = require_gradium_key(config)
    json_config = _build_stt_config(config, extra_keywords)
    client = GradiumClient(base_url=config.gradium_base_url, api_key=api_key)

    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[bytes | None] = existing_queue if existing_queue is not None else asyncio.Queue()
    stop_capture = asyncio.Event()
    segments: list[str] = []
    stop_reason = "key_release"
    start_ts = time.monotonic()

    if config.beep_enabled:
        _play_beep(660.0, blocking=False)

    def _mic_callback(indata: np.ndarray, _frames: int, _time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            logger.debug("État flux micro : %s", status)
        if not stop_capture.is_set():
            loop.call_soon_threadsafe(audio_queue.put_nowait, bytes(indata))

    local_stream = (
        sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype="int16",
            callback=_mic_callback,
        )
        if existing_queue is None
        else contextlib.nullcontext()
    )

    try:
        # Ouvrir le micro avant la connexion WebSocket pour ne perdre aucune syllabe au démarrage.
        with local_stream:
            async with client.stt_realtime(
                model_name="default",
                input_format="pcm",
                log_level="warning",
                json_config=json_config,
            ) as stt:
                async def _wait_release() -> None:
                    nonlocal stop_reason
                    try:
                        await asyncio.wait_for(release_event.wait(), timeout=max_s)
                        stop_reason = "key_release"
                        if tail_s > 0:
                            await asyncio.sleep(tail_s)
                    except asyncio.TimeoutError:
                        stop_reason = "timeout"
                    stop_capture.set()
                    if on_stop_capture is not None:
                        on_stop_capture()
                    audio_queue.put_nowait(None)

                async def _sender() -> None:
                    for pre_chunk in prefill_chunks or ():
                        await stt.send_audio(pre_chunk)
                    while True:
                        chunk = await audio_queue.get()
                        if chunk is None:
                            break
                        await stt.send_audio(chunk)
                    with contextlib.suppress(Exception):
                        await stt.send_eos()

                async def _receiver() -> None:
                    async for msg in stt:
                        msg_type = msg.get("type")
                        if msg_type == "text":
                            piece = str(msg.get("text", "")).strip()
                            if piece:
                                segments.append(piece)
                                if on_partial is not None:
                                    on_partial(piece)
                        elif msg_type == "end_of_stream":
                            break
                        elif msg_type == "log":
                            logger.warning("Gradium STT serveur : %s", msg.get("message"))

                wait_task = asyncio.create_task(_wait_release())
                try:
                    await asyncio.gather(_sender(), _receiver())
                finally:
                    wait_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await wait_task
    finally:
        if config.beep_enabled:
            await asyncio.to_thread(_play_beep, 440.0)

    duration_s = round(time.monotonic() - start_ts, 2)
    return TranscriptionResult(text=" ".join(segments).strip(), duration_s=duration_s, stop_reason=stop_reason)


async def dialoguer_avec_barge_in(
    config: VoiceConfig,
    tts_engine: TTSEngine,
    text: str,
    *,
    timeout_s: float | None = None,
    extra_keywords: list[str] | None = None,
    voice: str | None = None,
    backend: str | None = None,
    rms_threshold: float | None = None,
    barge_in_grace_s: float = 0.45,
    on_partial: Callable[[str], None] | None = None,
    debug_vad: bool = False,
) -> tuple[float, TranscriptionResult]:
    """Lit `text` à voix haute en écoutant le micro pour interrompre (barge-in) puis écoute la réponse."""
    configure_ssl()
    require_gradium_key(config)
    max_s = timeout_s if timeout_s is not None else config.stt_max_seconds

    if not nettoyer_pour_oral(text):
        res = await listen_gradium(
            config,
            timeout_s=max_s,
            extra_keywords=extra_keywords,
            on_partial=on_partial,
            debug_vad=debug_vad,
        )
        return 0.0, res

    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    stop_stt = asyncio.Event()
    stop_tts = threading.Event()
    barge_in = BargeInDetector(
        rms_threshold=config.barge_in_rms_threshold if rms_threshold is None else rms_threshold,
        min_frames=config.barge_in_speech_frames,
    )
    ring_buffer: collections.deque[bytes] = collections.deque(maxlen=PRE_ROLL_FRAMES)
    interrupted = False
    interrupted_by_key = False
    tts_duration_s = 0.0
    mic_active, mic_reason = mic_barge_in_active(config)
    logger.info("Barge-in micro %s : %s", "actif" if mic_active else "inactif", mic_reason)
    speak_start_wall = time.time()
    set_speaking(True)

    def _mic_callback(indata: np.ndarray, _frames: int, _time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            logger.debug("État flux micro : %s", status)
        if not stop_stt.is_set():
            loop.call_soon_threadsafe(audio_queue.put_nowait, bytes(indata))

    tts_task = asyncio.create_task(
        asyncio.to_thread(tts_engine.speak, text, backend=backend, voice=voice, stop_event=stop_tts)
    )

    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype="int16",
            callback=_mic_callback,
        ):
            phase1_start = time.monotonic()
            # Phase 1 : surveillance micro pendant que le TTS parle.
            while not tts_task.done():
                try:
                    chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                if chunk is None:
                    break
                ring_buffer.append(chunk)
                if interrupt_requested_since(speak_start_wall):
                    logger.info("Interruption par touche Fn : arrêt du TTS")
                    stop_tts.set()
                    interrupted = True
                    interrupted_by_key = True
                    break
                if not mic_active or (time.monotonic() - phase1_start) < barge_in_grace_s:
                    continue
                if barge_in.feed(chunk):
                    logger.info("Barge-in détecté : interruption du TTS")
                    stop_tts.set()
                    interrupted = True
                    break

            if interrupted:
                # Interruption par Fn : le buffer ne contient que l'écho du TTS, on le jette.
                prefill = [] if interrupted_by_key else list(ring_buffer)
                ring_buffer.clear()
                while interrupted_by_key and not audio_queue.empty():
                    audio_queue.get_nowait()
                # Laisser le thread TTS finir son abort() en tâche de fond sans bloquer la capture.
            else:
                _, tts_duration_s, _ = await tts_task
                while not audio_queue.empty():
                    audio_queue.get_nowait()
                prefill = list(ring_buffer)[-2:]
                ring_buffer.clear()
                if config.beep_enabled:
                    _play_beep(660.0, blocking=False)

            # Phase 2 : streaming STT vers Gradium sur le même flux micro.
            transcript, stt_duration_s, stop_reason = await _stream_queue_to_gradium(
                config,
                audio_queue,
                stop_stt,
                prefill=prefill,
                timeout_s=max_s,
                extra_keywords=extra_keywords,
                on_partial=on_partial,
                debug_vad=debug_vad,
                initial_speech=interrupted and not interrupted_by_key,
            )
    finally:
        set_speaking(False)
        stop_tts.set()
        if not tts_task.done():
            with contextlib.suppress(Exception):
                _, tts_duration_s, _ = await tts_task
        if config.beep_enabled:
            await asyncio.to_thread(_play_beep, 440.0)

    return tts_duration_s, TranscriptionResult(
        text=transcript,
        duration_s=stt_duration_s,
        stop_reason=stop_reason,
        interrupted_tts=interrupted,
        barge_in_peak_rms=round(barge_in.peak_rms, 5),
    )
