"""État partagé entre le démon clavier (`voice-daemon`) et le serveur MCP (`voice-mcp`)."""

from __future__ import annotations

import json
import time
from pathlib import Path

STATE_PATH = Path.home() / ".cache" / "voice-mcp" / "mode.json"
MODE_ECRIT = "ecrit"
MODE_ORAL = "oral"
VALID_MODES = {MODE_ECRIT, MODE_ORAL}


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
