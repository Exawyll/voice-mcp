"""CLI de test autonome pour vérifier configuration, TTS local, voix et Gradium STT."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

import sounddevice as sd

from voice_mcp.config import TTS_BACKENDS, configure_ssl, load_config
from voice_mcp.stt import dialoguer_avec_barge_in, listen_gradium
from voice_mcp.tts import TTSEngine, lister_voix_catalogue


def _cmd_status() -> int:
    config = load_config()
    print("=== Configuration voice-mcp ===")
    print(json.dumps(config.statut_public(), ensure_ascii=False, indent=2))
    print("\n=== Périphériques audio ===")
    try:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        for idx, dev in enumerate(devices):
            marks = []
            if idx == default_in:
                marks.append("entrée par défaut")
            if idx == default_out:
                marks.append("sortie par défaut")
            tag = f" [{' / '.join(marks)}]" if marks else ""
            if dev["max_input_channels"] > 0 or dev["max_output_channels"] > 0:
                print(
                    f"  [{idx}] {dev['name']} "
                    f"(in={dev['max_input_channels']}, out={dev['max_output_channels']}){tag}"
                )
    except Exception as exc:
        print(f"Impossible de lister les périphériques audio : {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_voices(lang: str) -> int:
    entries = lister_voix_catalogue(lang=lang)
    print(f"=== Voix Phonon/Gradium ({lang or 'toutes'}, {len(entries)}) ===")
    for entry in entries:
        print(f"  - {entry.get('name', '?')} | id={entry.get('voice_id', '?')} | {entry.get('description', '')}")
    return 0


def _cmd_tts(text: str, backend: str | None, voice: str | None) -> int:
    config = load_config()
    engine = TTSEngine(config)
    used = backend or config.tts_backend
    print(f"🔊 Lecture ({used}, voix={voice or config.phonon_voice}) : {text}")
    _, duration_s, interrupted = engine.speak(text, backend=used, voice=voice)
    print(f"✅ Terminé en {duration_s:.2f}s (interrupted={interrupted})")
    return 0


def _cmd_stt(timeout_s: float, raw_keywords: str | None, debug_vad: bool = False) -> int:
    if debug_vad:
        logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    config = load_config()
    extra = [w.strip() for w in raw_keywords.split(",") if w.strip()] if raw_keywords else None
    print(f"🎙️  Écoute Gradium STT ({config.gradium_region.upper()}, max {timeout_s:.0f}s) — parlez après le bip...")

    def _on_partial(piece: str) -> None:
        print(piece, end=" ", flush=True)

    result = asyncio.run(
        listen_gradium(config, timeout_s=timeout_s, extra_keywords=extra, on_partial=_on_partial, debug_vad=debug_vad)
    )
    print()
    print(f"\n📝 Transcription ({result.duration_s:.2f}s, motif={result.stop_reason}) :")
    print(result.text or "(vide)")
    return 0


def _cmd_roundtrip(timeout_s: float, backend: str | None, voice: str | None) -> int:
    config = load_config()
    engine = TTSEngine(config)
    print(f"🎙️  Parlez après le bip (max {timeout_s:.0f}s)...")
    result = asyncio.run(listen_gradium(config, timeout_s=timeout_s))
    print(f"📝 Compris ({result.duration_s:.2f}s, {result.stop_reason}) : {result.text or '(vide)'}")
    if result.text:
        reply = f"J'ai compris : {result.text}"
        engine.speak(reply, backend=backend, voice=voice)
    return 0


def _cmd_bargein(timeout_s: float, backend: str | None, voice: str | None, rms: float | None = None) -> int:
    config = load_config()
    engine = TTSEngine(config)
    used_rms = config.barge_in_rms_threshold if rms is None else rms
    phrase_test = (
        "Bonjour, je vais te présenter un diagnostic assez long pour que tu puisses tester "
        "l'interruption vocale en temps réel. L'analyse des appels API et de la base de données "
        "montre deux options d'architecture possibles. Tu peux me couper la parole à tout moment "
        "en parlant directement dans ton micro-casque pour me dire ce que tu veux faire."
    )
    print(f"🔊🎙️  Test barge-in (seuil RMS={used_rms:.4f}) : parle pendant la lecture pour couper la voix !")
    tts_s, res = asyncio.run(
        dialoguer_avec_barge_in(
            config,
            engine,
            phrase_test,
            timeout_s=timeout_s,
            voice=voice,
            backend=backend,
            rms_threshold=rms,
        )
    )
    print(
        f"\n📝 Résultat (TTS={tts_s:.2f}s, interrompu={res.interrupted_tts}, "
        f"peak_rms={res.barge_in_peak_rms:.4f}, seuil={used_rms:.4f}, "
        f"STT={res.duration_s:.2f}s, motif={res.stop_reason}) :"
    )
    print(res.text or "(vide)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI de test pour voice-mcp (Gradium STT + Phonon TTS)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Affiche la configuration (clé masquée) et les périphériques audio")

    p_voices = sub.add_parser("voices", help="Liste les voix du catalogue Phonon/Gradium")
    p_voices.add_argument("--lang", default="fr", help="Filtre langue (fr, en, ... ou vide pour toutes)")

    p_tts = sub.add_parser("tts", help="Teste la synthèse vocale")
    p_tts.add_argument("text", help="Texte à lire à voix haute")
    p_tts.add_argument("--backend", choices=TTS_BACKENDS, help="Moteur TTS (défaut : .env)")
    p_tts.add_argument("--voice", help="Nom de voix (ex: Noémie, Hélène, Arnaud) ou chemin .safetensors")

    p_stt = sub.add_parser("stt", help="Teste Gradium STT en streaming")
    p_stt.add_argument("--timeout", type=float, default=30.0, help="Durée max d'écoute en secondes")
    p_stt.add_argument("--keywords", help="Mots-clés supplémentaires séparés par des virgules")
    p_stt.add_argument("--debug-vad", action="store_true", help="Affiche les probabilités VAD sur stderr")

    p_rt = sub.add_parser("roundtrip", help="Écoute via Gradium STT puis relit via TTS")
    p_rt.add_argument("--timeout", type=float, default=30.0, help="Durée max d'écoute en secondes")
    p_rt.add_argument("--backend", choices=TTS_BACKENDS, help="Moteur TTS de relecture")
    p_rt.add_argument("--voice", help="Nom de voix ou chemin .safetensors")

    p_bi = sub.add_parser("bargein", help="Teste l'interruption vocale (barge-in) pendant la lecture")
    p_bi.add_argument("--timeout", type=float, default=30.0, help="Durée max d'écoute en secondes")
    p_bi.add_argument("--backend", choices=TTS_BACKENDS, help="Moteur TTS")
    p_bi.add_argument("--voice", help="Nom de voix ou chemin .safetensors")
    p_bi.add_argument("--rms", type=float, help="Seuil RMS de déclenchement (défaut : .env)")

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_ssl()
    args = build_parser().parse_args(argv)
    try:
        if args.command == "status":
            return _cmd_status()
        if args.command == "voices":
            return _cmd_voices(args.lang)
        if args.command == "tts":
            return _cmd_tts(args.text, args.backend, args.voice)
        if args.command == "stt":
            return _cmd_stt(args.timeout, args.keywords, debug_vad=args.debug_vad)
        if args.command == "roundtrip":
            return _cmd_roundtrip(args.timeout, args.backend, args.voice)
        if args.command == "bargein":
            return _cmd_bargein(args.timeout, args.backend, args.voice, rms=args.rms)
    except KeyboardInterrupt:
        print("\nInterrompu.")
        return 130
    except Exception as exc:
        print(f"❌ Erreur : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
