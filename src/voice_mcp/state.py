"""État partagé entre le démon clavier (`voice-daemon`) et le serveur MCP (`voice-mcp`)."""

from __future__ import annotations

import json
import time
from pathlib import Path

STATE_PATH = Path.home() / ".cache" / "voice-mcp" / "mode.json"
MODE_ECRIT = "ecrit"
MODE_ORAL = "oral"
VALID_MODES = {MODE_ECRIT, MODE_ORAL}
SPEAKING_PATH = STATE_PATH.with_name("speaking.json")
INTERRUPT_PATH = STATE_PATH.with_name("interrupt.json")
SPEAKING_MAX_AGE_S = 120.0


def get_mode(path: Path = STATE_PATH) -> str:
    """Retourne le mode courant ('oral' ou 'ecrit'). Défaut 'oral' si absent."""
    if not path.is_file():
        return MODE_ORAL
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        mode = str(data.get("mode", MODE_ORAL)).strip().lower()
        return mode if mode in VALID_MODES else MODE_ORAL
    except Exception:
        return MODE_ORAL


def set_mode(mode: str, path: Path = STATE_PATH) -> str:
    """Enregistre atomiquement le mode courant ('oral' ou 'ecrit')."""
    normalized = mode.strip().lower()
    if normalized not in VALID_MODES:
        raise ValueError(f"Mode invalide : {mode!r} (attendu : {', '.join(sorted(VALID_MODES))})")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    payload = {"mode": normalized, "updated_at": round(time.time(), 3)}
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)
    return normalized


def _write_ts(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps({"ts": time.time()}), encoding="utf-8")
    tmp_path.replace(path)


def _read_ts(path: Path) -> float | None:
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["ts"])
    except Exception:
        return None


def set_speaking(active: bool, path: Path = SPEAKING_PATH) -> None:
    """Signale (ou efface) qu'une synthèse vocale est en cours de lecture."""
    if active:
        _write_ts(path)
    else:
        path.unlink(missing_ok=True)


def is_speaking(path: Path = SPEAKING_PATH, max_age_s: float = SPEAKING_MAX_AGE_S) -> bool:
    """True si une lecture est en cours (marqueur récent, pour ignorer un fichier périmé)."""
    ts = _read_ts(path)
    return ts is not None and (time.time() - ts) <= max_age_s


def request_interrupt(path: Path = INTERRUPT_PATH) -> None:
    """Demande l'interruption de la lecture en cours (touche Fn du démon)."""
    _write_ts(path)


def interrupt_requested_since(since: float, path: Path = INTERRUPT_PATH) -> bool:
    """True si une interruption a été demandée après l'instant `since` (time.time())."""
    ts = _read_ts(path)
    return ts is not None and ts >= since
