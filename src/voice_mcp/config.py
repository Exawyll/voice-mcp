"""Configuration et chargement des secrets locaux (jamais exposés en clair)."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import sounddevice as sd
import yaml
from dotenv import load_dotenv

logger = logging.getLogger("voice_mcp.config")
_audio_refresh_lock = threading.Lock()

from voice_mcp import configure_ssl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
KEYWORDS_PATH = PROJECT_ROOT / "keywords.yaml"
KEYWORDS_LOCAL_PATH = PROJECT_ROOT / "keywords.local.yaml"

REGION_URLS = {
    "eu": "https://eu.api.gradium.ai/api/",
    "us": "https://api.gradium.ai/api/",
}
TTS_BACKENDS = ("phonon", "gradium", "say")


def _parse_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _parse_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "oui", "yes", "on"}


def _read_keywords_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("keywords", []) if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def load_keywords(extra: list[str] | None = None) -> list[str]:
    """Fusionne keywords.yaml, keywords.local.yaml et d'éventuels mots supplémentaires."""
    seen: set[str] = set()
    result: list[str] = []
    for word in [*_read_keywords_file(KEYWORDS_PATH), *_read_keywords_file(KEYWORDS_LOCAL_PATH), *(extra or [])]:
        cleaned = str(word).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            result.append(cleaned)
    return result


@dataclass(frozen=True)
class VoiceConfig:
    """Configuration complète du serveur MCP vocal."""

    gradium_api_key: str | None = field(default=None, repr=False)
    gradium_region: str = "eu"
    gradium_base_url: str = REGION_URLS["eu"]
    stt_language: str = "fr"
    stt_delay_frames: int = 10
    stt_vad_threshold: float = 0.55
    stt_silence_seconds: float = 0.25
    stt_initial_silence_seconds: float = 12.0
    stt_max_seconds: float = 60.0
    stt_keywords_boost: float = 4.0
    beep_enabled: bool = True
    barge_in_enabled: bool = True
    barge_in_mode: str = "auto"  # auto | on | off (détection micro uniquement ; Fn interrompt toujours)
    barge_in_rms_threshold: float = 0.012
    barge_in_speech_frames: int = 3
    tts_backend: str = "phonon"
    phonon_lang: str = "fr"
    phonon_voice: str = "Noémie"
    phonon_speed: float = -0.1
    gradium_tts_voice_id: str = "FXxJ9mANRq6BCTX5"
    say_voice: str = "Thomas"
    keywords: tuple[str, ...] = ()

    def statut_public(self) -> dict[str, object]:
        """Retourne un résumé de configuration sûr, sans jamais inclure la clé API."""
        return {
            "gradium_api_key_configuree": bool(self.gradium_api_key),
            "gradium_region": self.gradium_region,
            "gradium_base_url": self.gradium_base_url,
            "env_file": str(ENV_PATH),
            "env_file_present": ENV_PATH.is_file(),
            "stt_language": self.stt_language,
            "stt_delay_frames": self.stt_delay_frames,
            "stt_vad_threshold": self.stt_vad_threshold,
            "stt_silence_seconds": self.stt_silence_seconds,
            "stt_max_seconds": self.stt_max_seconds,
            "barge_in_enabled": self.barge_in_enabled,
            "barge_in_mode": self.barge_in_mode,
            "barge_in_micro_actif": mic_barge_in_active(self)[0],
            "barge_in_rms_threshold": self.barge_in_rms_threshold,
            "tts_backend": self.tts_backend,
            "phonon_lang": self.phonon_lang,
            "phonon_voice": self.phonon_voice,
            "keywords_count": len(self.keywords),
        }


def refresh_audio_devices() -> tuple[int, int] | None:
    """Réinitialise PortAudio pour détecter un casque branché/débranché à chaud.

    Ne doit être appelé que lorsqu'aucun flux PortAudio n'est ouvert.
    """
    with _audio_refresh_lock:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                sd._terminate()
                sd._initialize()
            default_dev = sd.default.device
            return int(default_dev[0]), int(default_dev[1])
        except Exception:
            logger.debug("Échec refresh_audio_devices()", exc_info=True)
            return None


def get_default_device_names() -> dict[str, str | None]:
    """Retourne les noms des périphériques d'entrée et sortie par défaut."""
    try:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        in_name = devices[default_in]["name"] if 0 <= int(default_in) < len(devices) else None
        out_name = devices[default_out]["name"] if 0 <= int(default_out) < len(devices) else None
        return {"entree": in_name, "sortie": out_name}
    except Exception:
        return {"entree": None, "sortie": None}


_HEADSET_HINTS = (
    "airpods", "headphone", "headset", "casque", "écouteur", "ecouteur", "earbuds", "earpods", "buds",
)


def _parse_barge_in_mode() -> str:
    mode = (os.environ.get("VOICE_BARGE_IN_MODE") or "auto").strip().lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"VOICE_BARGE_IN_MODE invalide : {mode!r} (attendu : auto, on, off)")
    return mode


def is_headset_output(output_name: str | None) -> bool:
    """True si la sortie par défaut ressemble à un casque/écouteurs (pas d'écho vers le micro)."""
    name = (output_name or "").lower()
    return any(hint in name for hint in _HEADSET_HINTS)


def mic_barge_in_active(config: VoiceConfig) -> tuple[bool, str]:
    """Indique si l'interruption par détection micro est active, avec la raison.

    En mode `auto`, elle n'est active que sur casque : avec des enceintes ou un écran, le micro
    capte la voix de synthèse (écho) et la coupe. L'interruption par la touche Fn reste toujours active.
    """
    if not config.barge_in_enabled or config.barge_in_mode == "off":
        return False, "désactivé par configuration"
    if config.barge_in_mode == "on":
        return True, "forcé (VOICE_BARGE_IN_MODE=on)"
    out_name = get_default_device_names()["sortie"]
    if is_headset_output(out_name):
        return True, f"casque détecté ({out_name})"
    return False, f"sortie non-casque ({out_name}) : risque d'écho, interruption via Fn"


def load_config(env_path: Path | None = None, *, override_env: bool = False) -> VoiceConfig:
    """Charge la configuration depuis `.env` (sans écraser les variables sauf si `override_env`)."""
    target_env = env_path if env_path is not None else ENV_PATH
    if target_env.is_file():
        load_dotenv(target_env, override=override_env)

    api_key = os.environ.get("GRADIUM_API_KEY")
    api_key = api_key.strip() if api_key and api_key.strip() else None

    region = (os.environ.get("GRADIUM_REGION") or "eu").strip().lower()
    if region not in REGION_URLS:
        raise ValueError(f"GRADIUM_REGION invalide : {region!r} (attendu : {', '.join(REGION_URLS)})")

    tts_backend = (os.environ.get("VOICE_TTS_BACKEND") or "phonon").strip().lower()
    if tts_backend not in TTS_BACKENDS:
        raise ValueError(f"VOICE_TTS_BACKEND invalide : {tts_backend!r} (attendu : {', '.join(TTS_BACKENDS)})")

    return VoiceConfig(
        gradium_api_key=api_key,
        gradium_region=region,
        gradium_base_url=REGION_URLS[region],
        stt_language=(os.environ.get("VOICE_STT_LANGUAGE") or "fr").strip(),
        stt_delay_frames=_parse_int("VOICE_STT_DELAY_FRAMES", 10),
        stt_vad_threshold=_parse_float("VOICE_STT_VAD_THRESHOLD", 0.55),
        stt_silence_seconds=_parse_float("VOICE_STT_SILENCE_SECONDS", 0.25),
        stt_initial_silence_seconds=_parse_float("VOICE_STT_INITIAL_SILENCE_SECONDS", 12.0),
        stt_max_seconds=_parse_float("VOICE_STT_MAX_SECONDS", 60.0),
        stt_keywords_boost=_parse_float("VOICE_STT_KEYWORDS_BOOST", 4.0),
        beep_enabled=_parse_bool("VOICE_BEEP", True),
        barge_in_enabled=_parse_bool("VOICE_BARGE_IN", True),
        barge_in_mode=_parse_barge_in_mode(),
        barge_in_rms_threshold=_parse_float("VOICE_BARGE_IN_RMS", 0.012),
        barge_in_speech_frames=_parse_int("VOICE_BARGE_IN_FRAMES", 3),
        tts_backend=tts_backend,
        phonon_lang=(os.environ.get("VOICE_PHONON_LANG") or "fr").strip(),
        phonon_voice=(os.environ.get("VOICE_PHONON_VOICE") or "Noémie").strip(),
        phonon_speed=_parse_float("VOICE_PHONON_SPEED", -0.1),
        gradium_tts_voice_id=(os.environ.get("VOICE_GRADIUM_TTS_VOICE_ID") or "FXxJ9mANRq6BCTX5").strip(),
        say_voice=(os.environ.get("VOICE_SAY_VOICE") or "Thomas").strip(),
        keywords=tuple(load_keywords()),
    )


def require_gradium_key(config: VoiceConfig) -> str:
    """Exige la présence de `GRADIUM_API_KEY`, sinon lève une erreur explicite."""
    if not config.gradium_api_key:
        raise RuntimeError(
            "GRADIUM_API_KEY manquante. Créez le fichier local "
            f"{ENV_PATH} (modèle : {PROJECT_ROOT / '.env.example'}) "
            "et renseignez GRADIUM_API_KEY=<votre_clé>."
        )
    return config.gradium_api_key


def update_env_value(key: str, value: str, env_path: Path = ENV_PATH) -> None:
    """Met à jour ou ajoute une clé dans `.env` sans lire ni altérer les autres secrets."""
    cleaned_key = key.strip()
    if not cleaned_key or "=" in cleaned_key or "\n" in value:
        raise ValueError("Clé ou valeur .env invalide")

    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
    new_line = f"{cleaned_key}={value}"
    replaced = False
    out_lines: list[str] = []
    for line in lines:
        if line.startswith(f"{cleaned_key}="):
            out_lines.append(new_line)
            replaced = True
        else:
            out_lines.append(line)
    if not replaced:
        out_lines.append(new_line)

    env_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = env_path.with_suffix(".env.tmp")
    tmp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    tmp_path.replace(env_path)
