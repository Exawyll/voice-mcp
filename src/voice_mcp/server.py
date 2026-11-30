"""Serveur MCP stdio exposant les outils vocaux aux agents (Antigravity, Claude Code)."""

from __future__ import annotations

import asyncio
import json
import logging
import sys

from mcp.server.mcpserver import MCPServer

from voice_mcp.config import (
    ENV_PATH,
    VoiceConfig,
    configure_ssl,
    get_default_device_names,
    load_config,
    refresh_audio_devices,
)
from voice_mcp.state import MODE_ECRIT, get_mode
from voice_mcp.stt import dialoguer_avec_barge_in, listen_gradium
from voice_mcp.tts import TTSEngine, lister_voix_catalogue

# Hygiène MCP stdio stricte : jamais d'écriture sur stdout.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("voice_mcp.server")
configure_ssl()

INSTRUCTIONS = (
    "Outils vocaux speech-to-speech pour dialoguer avec l'utilisateur. "
    "Si un message utilisateur commence par '[mode vocal]' (ou si la session vocale est active), "
    "affiche un résumé visuel court (3 à 5 puces : actions menées, faits clés, options numérotées) dans le chat "
    "et réponds à l'oral via dialoguer() en 2 phrases courtes et directes max (~8-10s : constat/problème + choix). "
    "Avant une opération longue (appels API, requêtes BDD, recherches multi-fichiers), "
    "appelle un bref parler('Je vérifie ça, deux secondes.') si le mode partagé est 'oral' pour éviter un long silence. "
    "Si le mode partagé est 'ecrit' (Open Space), réponds uniquement par écrit dans le chat sans émettre de son. "
    "Si dialoguer retourne '[Interrompu par l'utilisateur] ...', prends immédiatement en compte la nouvelle consigne "
    "sans répéter ce qui a été interrompu. "
    "Ne considère jamais une confirmation orale seule comme validation d'une écriture critique."
)

mcp = MCPServer("voice-mcp", instructions=INSTRUCTIONS)

_config_cache: VoiceConfig | None = None
_tts_cache: TTSEngine | None = None
_env_mtime: float | None = None


def _get_runtime() -> tuple[VoiceConfig, TTSEngine]:
    global _config_cache, _tts_cache, _env_mtime
    current_mtime = ENV_PATH.stat().st_mtime if ENV_PATH.is_file() else None
    if _config_cache is None:
        _config_cache = load_config()
        _env_mtime = current_mtime
        _tts_cache = TTSEngine(_config_cache)
    elif current_mtime != _env_mtime:
        _config_cache = load_config(override_env=True)
        _env_mtime = current_mtime
        if _tts_cache is None:
            _tts_cache = TTSEngine(_config_cache)
        else:
            _tts_cache.update_config(_config_cache)
    elif _tts_cache is None:
        _tts_cache = TTSEngine(_config_cache)
    return _config_cache, _tts_cache


def _format_error(exc: Exception, config: VoiceConfig | None = None) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if config and config.gradium_api_key:
        msg = msg.replace(config.gradium_api_key, "[REDACTED]")
    return msg


@mcp.tool()
async def parler(texte: str, backend: str | None = None, voix: str | None = None, forcer_oral: bool = False) -> str:
    """Lit un message court à voix haute pour l'utilisateur (TTS local Phonon par défaut).

    Respecte le mode partagé ('oral' / 'ecrit') sauf si `forcer_oral=True`.
    À privilégier pour restituer un diagnostic, une problématique et un choix à arbitrer
    en 2 à 3 phrases courtes, tout en gardant un résumé visuel court dans le chat.
    `voix` permet de choisir parmi les 15 voix FR (ex. Noémie, Tiphaine, Hélène, Arnaud).
    """
    config: VoiceConfig | None = None
    try:
        if not forcer_oral and get_mode() == MODE_ECRIT:
            return "Mode silencieux (Open Space) actif : réponds uniquement par écrit dans le chat."
        config, tts = _get_runtime()
        await asyncio.to_thread(refresh_audio_devices)
        cleaned, duration_s, _ = await asyncio.to_thread(tts.speak, texte, backend, voix)
        if not cleaned:
            return "Aucun texte prononçable."
        used_backend = (backend or tts.config.tts_backend).strip().lower()
        return f"Message lu à voix haute ({used_backend}, {duration_s:.1f}s)."
    except Exception as exc:
        logger.exception("Erreur dans parler()")
        return f"Erreur TTS ({_format_error(exc, config)})."


@mcp.tool()
async def ecouter(timeout_secondes: float = 45.0, mots_cles_sup: list[str] | None = None) -> str:
    """Écoute l'utilisateur au micro via Gradium STT (UE) avec détection automatique de fin de phrase.

    Retourne exactement la phrase transcrite (ou une indication si rien n'a été capté).
    """
    config: VoiceConfig | None = None
    try:
        config, _ = _get_runtime()
        await asyncio.to_thread(refresh_audio_devices)
        result = await listen_gradium(
            config,
            timeout_s=timeout_secondes,
            extra_keywords=mots_cles_sup,
        )
        if not result.text:
            return f"(Aucune parole détectée en {result.duration_s:.1f}s, motif={result.stop_reason})"
        return result.text
    except Exception as exc:
        logger.exception("Erreur dans ecouter()")
        return f"Erreur STT ({_format_error(exc, config)})."


@mcp.tool()
async def dialoguer(
    message: str,
    ecouter_reponse: bool = True,
    timeout_secondes: float = 45.0,
    mots_cles_sup: list[str] | None = None,
    voix: str | None = None,
    barge_in: bool | None = None,
    forcer_oral: bool = False,
) -> str:
    """Parle à l'utilisateur (avec interruption vocale barge-in active par défaut) puis écoute sa réponse.

    Respecte le mode partagé ('oral' / 'ecrit') sauf si `forcer_oral=True`.
    Idéal pour présenter une problématique + un choix en 2-3 phrases et récupérer la décision
    orale de l'utilisateur (ou son interruption immédiate) dans le même tour.
    """
    config: VoiceConfig | None = None
    try:
        if not forcer_oral and get_mode() == MODE_ECRIT:
            return "Mode silencieux (Open Space) actif : réponds uniquement par écrit dans le chat."
        config, tts = _get_runtime()
        await asyncio.to_thread(refresh_audio_devices)
        if not ecouter_reponse:
            cleaned, tts_duration, _ = await asyncio.to_thread(tts.speak, message, None, voix)
            return f"Message lu ({tts_duration:.1f}s) : {cleaned}"

        # La détection micro est décidée dans dialoguer_avec_barge_in (mode auto/on/off) ;
        # l'interruption par Fn y reste toujours active, sauf barge_in=False explicite.
        if barge_in is not False:
            tts_duration, result = await dialoguer_avec_barge_in(
                config,
                tts,
                message,
                timeout_s=timeout_secondes,
                extra_keywords=mots_cles_sup,
                voice=voix,
            )
        else:
            _, tts_duration, _ = await asyncio.to_thread(tts.speak, message, None, voix)
            result = await listen_gradium(
                config,
                timeout_s=timeout_secondes,
                extra_keywords=mots_cles_sup,
            )

        if not result.text:
            prefix = "Interrompu, puis " if result.interrupted_tts else ""
            return (
                f"Message lu ({tts_duration:.1f}s). "
                f"{prefix}Réponse orale : (aucune parole détectée en {result.duration_s:.1f}s, motif={result.stop_reason})"
            )
        if result.interrupted_tts:
            return f"[Interrompu par l'utilisateur] {result.text}"
        return result.text
    except Exception as exc:
        logger.exception("Erreur dans dialoguer()")
        return f"Erreur dialogue vocal ({_format_error(exc, config)})."


@mcp.tool()
def statut_voix() -> str:
    """Retourne l'état de configuration vocal, le mode courant et la liste des voix FR (sans clé API)."""
    config, _ = _get_runtime()
    refresh_audio_devices()
    data = config.statut_public()
    data["mode_courant"] = get_mode()
    data["peripheriques_defaut"] = get_default_device_names()
    data["voix_fr_disponibles"] = [v["name"] for v in lister_voix_catalogue("fr")]
    return json.dumps(data, ensure_ascii=False, indent=2)


def main() -> None:
    """Point d'entrée du serveur MCP stdio."""
    logger.info("Démarrage du serveur voice-mcp (stdio)")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
