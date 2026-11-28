"""Synthèse vocale (TTS) : Phonon 100 % local par défaut, Gradium API UE ou `say` macOS."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np
import sounddevice as sd
from gradium.client import GradiumClient

from voice_mcp.config import VoiceConfig, configure_ssl, require_gradium_key

logger = logging.getLogger("voice_mcp.tts")

VOICES_CACHE_DIR = Path.home() / ".cache" / "voice-mcp" / "voices"
PHONON_VOICES_BASE_URL = "https://huggingface.co/gradium/phonon-voices/resolve/main/"
_FADE_SAMPLES = 360  # ~15 ms à 24 kHz pour éviter un clic audio lors d'une coupure

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HEADING_RE = re.compile(r"(?m)^#{1,6}\s*")
_BULLET_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_|~~)")


def nettoyer_pour_oral(texte: str) -> str:
    """Nettoie un texte Markdown pour une lecture orale fluide."""
    propre = _CODE_BLOCK_RE.sub(" (voir bloc de code dans le terminal) ", texte)
    propre = _LINK_RE.sub(r"\1", propre)
    propre = _INLINE_CODE_RE.sub(r"\1", propre)
    propre = _HEADING_RE.sub("", propre)
    propre = _BULLET_RE.sub("", propre)
    propre = _BOLD_ITALIC_RE.sub("", propre)
    propre = re.sub(r"\s*\n+\s*", ". ", propre)
    propre = re.sub(r"\.\s*\.", ".", propre)
    propre = re.sub(r"\s{2,}", " ", propre)
    return propre.strip()


def _normaliser_nom(nom: str) -> str:
    """Normalise un nom de voix en minuscules sans accents."""
    decomposed = unicodedata.normalize("NFKD", nom.strip().lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def lister_voix_catalogue(lang: str = "fr") -> list[dict[str, str]]:
    """Retourne les voix du catalogue Phonon filtrées par langue."""
    import ptts

    entries = [v for v in ptts.catalog_voices() if not lang or v.get("language") == lang]
    return [dict(v) for v in entries]


def resoudre_voix_catalogue(voice_spec: str, lang: str = "fr") -> dict[str, str] | None:
    """Résout un nom de voix (insensible casse/accents) ou un voice_id dans le catalogue."""
    spec = voice_spec.strip()
    if not spec:
        return None
    norm = _normaliser_nom(spec)
    # Recherche prioritaire dans la langue demandée, puis dans tout le catalogue.
    for scope in (lang, ""):
        for entry in lister_voix_catalogue(scope):
            if entry.get("voice_id") == spec or _normaliser_nom(entry.get("name", "")) == norm:
                return entry
    return None


def telecharger_voix_catalogue(entry: dict[str, str], cache_dir: Path = VOICES_CACHE_DIR) -> Path:
    """Télécharge et met en cache local le fichier `.safetensors` d'une voix du catalogue."""
    voice_id = entry["voice_id"]
    target = cache_dir / f"{voice_id}.safetensors"
    if target.is_file() and target.stat().st_size > 0:
        return target

    filename = entry.get("filename") or f"voices/{voice_id}.safetensors"
    url = f"{PHONON_VOICES_BASE_URL}{filename}"
    configure_ssl()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".safetensors.tmp")
    logger.info("Téléchargement de la voix %s (%s) dans %s", entry.get("name"), voice_id, target)
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
        tmp_path.write_bytes(data)
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _resolve_cached_phonon_model(lang: str) -> str:
    """Retourne le snapshot local du cache HF s'il existe, sinon la ref `hf://`."""
    repo = "models--gradium--phonon-31m-en" if lang == "en" else f"models--gradium--phonon-40m-{lang}"
    snapshots_dir = Path.home() / ".cache" / "huggingface" / "hub" / repo / "snapshots"
    if snapshots_dir.is_dir():
        candidates = sorted(p for p in snapshots_dir.iterdir() if p.is_dir() and (p / "config.json").is_file())
        if candidates:
            return str(candidates[-1])
    return "hf://gradium/phonon-31m-en" if lang == "en" else f"hf://gradium/phonon-40m-{lang}"


class TTSBackend(Protocol):
    """Interface commune des moteurs de synthèse vocale."""

    name: str

    def speak(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, bool]: ...


class PhononBackend:
    """Synthèse vocale 100 % locale via Gradium Phonon (`ptts`)."""

    name = "phonon"

    def __init__(self, lang: str = "fr", voice: str = "Noémie", speed: float = -0.1) -> None:
        self.lang = lang
        self.voice = voice
        self.speed = speed
        self._tts = None
        self._registered_voices: dict[str, str] = {}

    def _ensure_loaded(self) -> None:
        if self._tts is not None:
            return
        import ptts

        model_ref = _resolve_cached_phonon_model(self.lang)
        # Rediriger stdout vers stderr pendant le chargement pour préserver MCP stdio.
        with contextlib.redirect_stdout(sys.stderr):
            tts = ptts.TTS(lang=self.lang, model=model_ref)
            if self.speed != 0.0:
                tts.set_conditions({"duration_delta": self.speed})
        self._tts = tts
        for existing in tts.voices:
            self._registered_voices[existing] = existing

    def _resolve_voice(self, voice_spec: str) -> str:
        self._ensure_loaded()
        assert self._tts is not None
        spec = voice_spec.strip() or "default"
        if spec in self._registered_voices:
            return self._registered_voices[spec]
        if spec == "default":
            return "default"

        # 1. Chemin local .safetensors explicite
        voice_path = Path(spec).expanduser()
        if voice_path.is_file():
            alias = f"file:{voice_path.stem}"
            with contextlib.redirect_stdout(sys.stderr):
                self._tts.add_voice(alias, str(voice_path))
            self._registered_voices[spec] = alias
            return alias

        # 2. Voix du catalogue Gradium Phonon (ex. "Noémie", "noemie", "Hélène"...)
        entry = resoudre_voix_catalogue(spec, lang=self.lang)
        if entry is not None:
            try:
                cached_file = telecharger_voix_catalogue(entry)
                alias = entry["name"]
                with contextlib.redirect_stdout(sys.stderr):
                    self._tts.add_voice(alias, str(cached_file))
                self._registered_voices[spec] = alias
                self._registered_voices[alias] = alias
                return alias
            except Exception as exc:
                logger.warning("Impossible de charger la voix %r (%s) ; repli sur 'default'.", spec, exc)
                return "default"

        logger.warning("Voix Phonon %r inconnue ; repli sur 'default'.", spec)
        return "default"

    def warmup(self) -> None:
        """Pré-charge le modèle Phonon et la voix par défaut en RAM."""
        self._resolve_voice(self.voice)

    def speak(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, bool]:
        self._ensure_loaded()
        assert self._tts is not None
        if stop_event is not None and stop_event.is_set():
            return 0.0, True

        active_voice = self._resolve_voice(voice or self.voice)
        t0 = time.monotonic()
        interrupted = False
        stream = sd.OutputStream(samplerate=self._tts.sample_rate, channels=1, dtype="float32")
        stream.start()
        try:
            slice_size = 1920  # 80 ms à 24 kHz pour couper en < 80 ms sur barge-in
            for chunk in self._tts.stream(text, voice=active_voice):
                arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                for offset in range(0, len(arr), slice_size):
                    sub = arr[offset : offset + slice_size]
                    if stop_event is not None and stop_event.is_set():
                        interrupted = True
                        fade_len = min(len(sub), _FADE_SAMPLES)
                        if fade_len > 0:
                            fade = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                            stream.write((sub[:fade_len] * fade).reshape(-1, 1))
                        stream.abort()
                        break
                    stream.write(sub.reshape(-1, 1))
                if interrupted:
                    break
        finally:
            if not interrupted:
                stream.stop()
            stream.close()
        return round(time.monotonic() - t0, 2), interrupted


class GradiumApiTTSBackend:
    """Synthèse vocale streaming via l'API Gradium (UE par défaut)."""

    name = "gradium"

    def __init__(self, config: VoiceConfig, voice_id: str | None = None) -> None:
        self.config = config
        self.voice_id = voice_id or config.gradium_tts_voice_id

    async def _speak_async(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, bool]:
        configure_ssl()
        api_key = require_gradium_key(self.config)
        if stop_event is not None and stop_event.is_set():
            return 0.0, True

        resolved_id = self.voice_id
        if voice:
            entry = resoudre_voix_catalogue(voice, lang=self.config.stt_language)
            resolved_id = entry["voice_id"] if entry is not None else voice

        client = GradiumClient(base_url=self.config.gradium_base_url, api_key=api_key)
        t0 = time.monotonic()
        interrupted = False
        stream: sd.RawOutputStream | None = None
        try:
            async with client.tts_realtime(
                model_name="default",
                voice_id=resolved_id,
                output_format="pcm",
                json_config={"language": self.config.stt_language},
            ) as tts:
                await tts.send_text(text)
                await tts.send_eos()
                async for msg in tts:
                    if stop_event is not None and stop_event.is_set():
                        interrupted = True
                        if stream is not None:
                            stream.abort()
                        break
                    msg_type = msg.get("type")
                    if msg_type == "ready":
                        sr = int(msg.get("sample_rate") or 48_000)
                        stream = sd.RawOutputStream(samplerate=sr, channels=1, dtype="int16")
                        stream.start()
                    elif msg_type == "audio":
                        if stream is None:
                            sr = int((tts.ready or {}).get("sample_rate") or 48_000)
                            stream = sd.RawOutputStream(samplerate=sr, channels=1, dtype="int16")
                            stream.start()
                        stream.write(msg["audio"])
                    elif msg_type == "end_of_stream":
                        break
        finally:
            if stream is not None:
                if not interrupted:
                    stream.stop()
                stream.close()
        return round(time.monotonic() - t0, 2), interrupted

    def speak(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, bool]:
        return asyncio.run(self._speak_async(text, voice=voice, stop_event=stop_event))


class MacSayBackend:
    """Synthèse vocale de secours via la commande macOS `say`."""

    name = "say"

    def __init__(self, voice: str = "Thomas") -> None:
        self.voice = voice

    def speak(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, bool]:
        if stop_event is not None and stop_event.is_set():
            return 0.0, True
        t0 = time.monotonic()
        proc = subprocess.Popen(
            ["say", "-v", voice or self.voice, text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        interrupted = False
        try:
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    interrupted = True
                    proc.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=2)
                    break
                time.sleep(0.05)
            if not interrupted and proc.returncode not in (0, None):
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise subprocess.CalledProcessError(proc.returncode, proc.args, stderr=stderr)
        finally:
            if proc.stderr:
                proc.stderr.close()
        return round(time.monotonic() - t0, 2), interrupted


class TTSEngine:
    """Gestionnaire avec cache d'instance pour éviter de recharger Phonon entre deux appels."""

    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self._backends: dict[str, TTSBackend] = {}

    def get_backend(self, name: str | None = None) -> TTSBackend:
        target = (name or self.config.tts_backend).strip().lower()
        if target not in self._backends:
            if target == "phonon":
                self._backends[target] = PhononBackend(
                    lang=self.config.phonon_lang,
                    voice=self.config.phonon_voice,
                    speed=self.config.phonon_speed,
                )
            elif target == "gradium":
                self._backends[target] = GradiumApiTTSBackend(self.config)
            elif target == "say":
                self._backends[target] = MacSayBackend(self.config.say_voice)
            else:
                raise ValueError(f"Backend TTS inconnu : {target!r} (attendu : phonon, gradium, say)")
        return self._backends[target]

    def update_config(self, config: VoiceConfig) -> None:
        """Met à jour la config en conservant Phonon chargé en RAM si la langue reste identique."""
        old = self.config
        self.config = config
        if (
            old.phonon_lang != config.phonon_lang
            or old.phonon_speed != config.phonon_speed
        ):
            self._backends.pop("phonon", None)
        elif "phonon" in self._backends:
            self._backends["phonon"].voice = config.phonon_voice  # type: ignore[attr-defined]
        self._backends.pop("gradium", None)
        self._backends.pop("say", None)

    def warmup(self) -> None:
        """Pré-charge le backend actif s'il expose `warmup()`."""
        backend = self.get_backend()
        warmup_fn = getattr(backend, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()

    def speak(
        self,
        text: str,
        backend: str | None = None,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, float, bool]:
        """Nettoie et lit `text`, puis retourne `(texte_lu, duree_s, interrupted)`."""
        cleaned = nettoyer_pour_oral(text)
        if not cleaned:
            return "", 0.0, False
        engine = self.get_backend(backend)
        duration_s, interrupted = engine.speak(cleaned, voice=voice, stop_event=stop_event)
        return cleaned, duration_s, interrupted
