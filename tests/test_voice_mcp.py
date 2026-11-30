"""Tests unitaires de voice_mcp (sans appel réseau ni micro requis)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import struct
import threading

import pytest

from voice_mcp import config as cfg_mod
from voice_mcp import daemon as daemon_mod
from voice_mcp import server as srv_mod
from voice_mcp import state as state_mod
from voice_mcp.daemon import (
    FnGestureDetector,
    VoiceDaemon,
    build_launchagent_plist,
    build_macos_app_info_plist,
)
from voice_mcp.stt import BargeInDetector, TurnDetector, _extract_inactivity_prob
from voice_mcp.tts import PhononBackend, nettoyer_pour_oral, resoudre_voix_catalogue


def test_nettoyer_pour_oral() -> None:
    texte = (
        "## Diagnostic Service\n"
        "- Vérifie **`my-service`** via [le runbook](https://example.com/doc).\n"
        "```bash\n"
        "python -m app.check_status\n"
        "```\n"
        "Veux-tu continuer ?"
    )
    propre = nettoyer_pour_oral(texte)
    assert "##" not in propre
    assert "**" not in propre
    assert "`" not in propre
    assert "https://example.com" not in propre
    assert "le runbook" in propre
    assert "my-service" in propre
    assert "voir bloc de code dans le terminal" in propre
    assert "Veux-tu continuer ?" in propre


def test_turn_detector_ignore_silence_initial_et_coupe_apres_parole() -> None:
    detector = TurnDetector(vad_threshold=0.55, silence_seconds=0.24, frame_duration_s=0.08, min_speech_steps=3)

    # Silence initial prolongé : ne doit pas couper tant qu'il n'y a pas eu de parole.
    for _ in range(10):
        assert detector.on_vad(0.99) is False
    assert detector.has_speech is False

    # Pic isolé de 2 pas (< min_speech_steps=3) : ne déclenche pas has_speech.
    assert detector.on_vad(0.10) is False
    assert detector.on_vad(0.10) is False
    assert detector.has_speech is False
    assert detector.on_vad(0.90) is False
    assert detector.speech_steps == 0

    # Vraie prise de parole (3 pas consécutifs < vad_threshold + segment texte reçu).
    assert detector.on_vad(0.10) is False
    assert detector.on_vad(0.10) is False
    assert detector.on_vad(0.10) is False
    assert detector.has_speech is True
    detector.on_text("allo")

    # Pause courte (2 pas = 0.16s < 0.24s) puis reprise : compteur remis à zéro.
    assert detector.on_vad(0.90) is False
    assert detector.on_vad(0.90) is False
    assert detector.on_vad(0.20) is False
    assert detector.silence_steps == 0

    # Fin de tour : 3 pas consécutifs >= 0.24s.
    assert detector.on_vad(0.85) is False
    assert detector.on_vad(0.85) is False
    assert detector.on_vad(0.85) is True


def test_turn_detector_ne_coupe_pas_sans_texte() -> None:
    detector = TurnDetector(vad_threshold=0.55, silence_seconds=0.24, frame_duration_s=0.08, min_speech_steps=3)

    # Même si un bruit ambiant fait passer has_speech=True, sans aucun mot transcrit (on_text),
    # le détecteur ne doit pas couper en vad_silence.
    for _ in range(4):
        assert detector.on_vad(0.10) is False
    assert detector.has_speech is True
    assert detector.has_text is False

    for _ in range(10):
        assert detector.on_vad(0.90) is False

    # Dès qu'un mot est transcrit, 3 pas de silence coupent proprement.
    detector.on_text("bonjour")
    assert detector.on_vad(0.90) is False
    assert detector.on_vad(0.90) is False
    assert detector.on_vad(0.90) is True


def test_barge_in_detector() -> None:
    detector = BargeInDetector(rms_threshold=0.008, min_frames=2)
    silence = struct.pack("<100h", *([0] * 100))
    loud = struct.pack("<100h", *([1000] * 100))  # ~0.0305 RMS

    assert detector.feed(silence) is False
    assert detector.peak_rms == pytest.approx(0.0)
    # Pic isolé d'une seule frame : pas de faux positif.
    assert detector.feed(loud) is False
    assert detector.peak_rms > 0.02
    assert detector.feed(silence) is False
    assert detector.consecutive == 0

    # 2 frames consécutives >= seuil -> déclenche le barge-in.
    assert detector.feed(loud) is False
    assert detector.feed(loud) is True


def test_resoudre_voix_catalogue_sans_accent() -> None:
    noemie = resoudre_voix_catalogue("noemie", lang="fr")
    assert noemie is not None
    assert noemie["name"] == "Noémie"

    helene = resoudre_voix_catalogue("helene", lang="fr")
    assert helene is not None
    assert helene["name"] == "Hélène"

    arnaud = resoudre_voix_catalogue("aXMVwiUhITMrwPzd", lang="fr")
    assert arnaud is not None
    assert arnaud["name"] == "Arnaud"


def test_phonon_stop_event_pre_set() -> None:
    backend = PhononBackend(lang="fr", voice="default")
    backend._tts = object()  # Évite le chargement réel du modèle dans ce test unitaire.
    stop = threading.Event()
    stop.set()
    duration_s, interrupted = backend.speak("Bonjour", stop_event=stop)
    assert interrupted is True
    assert duration_s == 0.0


def test_configure_ssl_idempotent() -> None:
    import voice_mcp

    cfg_mod.configure_ssl()
    cfg_mod.configure_ssl()
    assert voice_mcp._ssl_configured is True


def test_turn_detector_on_text_active_la_parole() -> None:
    detector = TurnDetector(vad_threshold=0.55, silence_seconds=0.16, frame_duration_s=0.08)
    detector.on_text("Bonjour")
    assert detector.has_speech is True
    assert detector.on_vad(0.90) is False
    assert detector.on_vad(0.90) is True


def test_extract_inactivity_prob_cible_horizon_2s() -> None:
    msg = {
        "type": "step",
        "vad": [
            {"horizon_s": 0.5, "inactivity_prob": 0.91},
            {"horizon_s": 1.0, "inactivity_prob": 0.85},
            {"horizon_s": 2.0, "inactivity_prob": 0.62},
            {"horizon_s": 3.0, "inactivity_prob": 0.18},
        ],
    }
    assert _extract_inactivity_prob(msg) == pytest.approx(0.62)


def test_load_config_defauts_et_masquage_cle(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv("GRADIUM_API_KEY", raising=False)
    monkeypatch.delenv("GRADIUM_REGION", raising=False)
    monkeypatch.delenv("VOICE_TTS_BACKEND", raising=False)
    monkeypatch.delenv("VOICE_PHONON_VOICE", raising=False)

    fake_env = tmp_path / ".env"
    cfg = cfg_mod.load_config(env_path=fake_env)

    assert cfg.gradium_api_key is None
    assert cfg.gradium_region == "eu"
    assert cfg.gradium_base_url == "https://eu.api.gradium.ai/api/"
    assert cfg.tts_backend == "phonon"
    assert cfg.phonon_voice == "Noémie"
    assert cfg.barge_in_enabled is True
    assert cfg.barge_in_rms_threshold == pytest.approx(0.012)
    assert cfg.barge_in_speech_frames == 3
    assert cfg.stt_delay_frames == 10
    assert cfg.stt_vad_threshold == pytest.approx(0.55)
    assert cfg.stt_silence_seconds == pytest.approx(0.25)
    assert cfg.stt_keywords_boost == pytest.approx(4.0)
    assert "PostgreSQL" in cfg.keywords
    assert "WebSocket" in cfg.keywords
    assert "GitHub" in cfg.keywords

    with pytest.raises(RuntimeError, match="GRADIUM_API_KEY manquante"):
        cfg_mod.require_gradium_key(cfg)


def test_statut_voix_ne_fuite_jamais_la_cle(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    dummy = "placeholder-value-for-redaction-check"
    monkeypatch.setenv("GRADIUM_API_KEY", dummy)
    monkeypatch.setattr(srv_mod, "_config_cache", cfg_mod.load_config(env_path=tmp_path / ".env"))
    monkeypatch.setattr(srv_mod, "_tts_cache", None)

    statut_json = srv_mod.statut_voix()
    assert dummy not in statut_json
    assert dummy not in repr(srv_mod._config_cache)

    data = json.loads(statut_json)
    assert data["gradium_api_key_configuree"] is True
    assert data["gradium_region"] == "eu"
    assert "Noémie" in data["voix_fr_disponibles"]


def test_mcp_outils_enregistres() -> None:
    tools = asyncio.run(srv_mod.mcp.list_tools())
    names = sorted(t.name for t in tools)
    assert names == ["dialoguer", "ecouter", "parler", "statut_voix"]


def test_fn_gesture_hold_start_and_end() -> None:
    d = FnGestureDetector(hold_threshold_s=0.20, double_tap_window_s=0.40)
    assert d.on_fn_down(10.0) == "fn_down"
    assert d.on_tick(10.10) is None
    assert d.on_tick(10.22) == "hold_start"
    assert d.on_tick(10.50) is None
    assert d.on_fn_up(11.0) == "hold_end"


def test_fn_gesture_modifier_cancels() -> None:
    d = FnGestureDetector(hold_threshold_s=0.20, double_tap_window_s=0.40)
    assert d.on_fn_down(10.0) == "fn_down"
    assert d.on_other_key(10.05) == "cancelled"
    assert d.on_tick(10.35) is None
    assert d.on_fn_up(10.40) == "cancelled"


def test_fn_gesture_single_short_tap_ignored() -> None:
    d = FnGestureDetector(hold_threshold_s=0.20, double_tap_window_s=0.40)
    assert d.on_fn_down(10.0) == "fn_down"
    assert d.on_fn_up(10.10) == "short_tap"
    # Second tap trop tardif (> 0.40 s) : reste un simple short_tap.
    assert d.on_fn_down(10.65) == "fn_down"
    assert d.on_fn_up(10.75) == "short_tap"


def test_fn_gesture_double_tap() -> None:
    d = FnGestureDetector(hold_threshold_s=0.20, double_tap_window_s=0.40)
    assert d.on_fn_down(10.0) == "fn_down"
    assert d.on_fn_up(10.10) == "short_tap"
    assert d.on_fn_down(10.25) == "fn_down"
    assert d.on_fn_up(10.35) == "double_tap"


def test_double_tap_direct_relance_oral_sans_double_bascule(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    mode_file = tmp_path / "mode.json"
    state_mod.set_mode(state_mod.MODE_ORAL, path=mode_file)

    monkeypatch.setattr(daemon_mod, "get_mode", lambda: state_mod.get_mode(path=mode_file))
    monkeypatch.setattr(daemon_mod, "set_mode", lambda m: state_mod.set_mode(m, path=mode_file))

    launched: list[str] = []

    def fake_run_coro(coro, _loop):
        launched.append("oral")
        coro.close()
        fut = daemon_mod.concurrent.futures.Future()
        return fut

    monkeypatch.setattr(daemon_mod.asyncio, "run_coroutine_threadsafe", fake_run_coro)

    cfg = cfg_mod.load_config(env_path=tmp_path / ".env")
    cfg = cfg_mod.VoiceConfig(**{**cfg.__dict__, "beep_enabled": False})
    vd = VoiceDaemon(cfg)

    # Déjà en mode='oral' mais pas en cours d'écoute : double_tap lance directement l'écoute.
    vd._handle_action("double_tap")
    assert len(launched) == 1
    assert vd._oral_listening is True
    assert state_mod.get_mode(path=mode_file) == state_mod.MODE_ORAL

    # Pendant l'écoute active : double_tap annule et repasse en 'ecrit'.
    vd._handle_action("double_tap")
    assert vd._oral_listening is False
    assert state_mod.get_mode(path=mode_file) == state_mod.MODE_ECRIT


def test_mode_ecrit_rend_parler_et_dialoguer_silencieux(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    mode_file = tmp_path / "mode.json"
    state_mod.set_mode(state_mod.MODE_ECRIT, path=mode_file)
    assert state_mod.get_mode(path=mode_file) == state_mod.MODE_ECRIT

    monkeypatch.setattr(srv_mod, "get_mode", lambda: state_mod.get_mode(path=mode_file))
    res_parler = asyncio.run(srv_mod.parler("Bonjour"))
    res_dialoguer = asyncio.run(srv_mod.dialoguer("Bonjour"))
    assert "Mode silencieux" in res_parler
    assert "Mode silencieux" in res_dialoguer


def test_refresh_audio_devices_sans_stdout() -> None:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cfg_mod.refresh_audio_devices()
    assert buf.getvalue() == ""


def test_statut_voix_inclut_peripheriques_et_mode(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(srv_mod, "_config_cache", cfg_mod.load_config(env_path=tmp_path / ".env"))
    monkeypatch.setattr(srv_mod, "_env_mtime", None)
    data = json.loads(srv_mod.statut_voix())
    assert "mode_courant" in data
    assert "peripheriques_defaut" in data
    assert set(data["peripheriques_defaut"].keys()) == {"entree", "sortie"}


def test_update_env_value_preserve_api_key(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GRADIUM_REGION=eu\nVOICE_PHONON_VOICE=Noémie\n", encoding="utf-8")

    cfg_mod.update_env_value("VOICE_PHONON_VOICE", "Hélène", env_path=env_file)
    cfg_mod.update_env_value("VOICE_BARGE_IN", "1", env_path=env_file)

    content = env_file.read_text(encoding="utf-8")
    assert "GRADIUM_REGION=eu" in content
    assert "VOICE_PHONON_VOICE=Hélène" in content
    assert "VOICE_PHONON_VOICE=Noémie" not in content
    assert "VOICE_BARGE_IN=1" in content


def test_build_launchagent_plist(tmp_path) -> None:
    import plistlib

    exe = tmp_path / "VoiceMCP"
    wd = tmp_path / "repo"
    log = tmp_path / "daemon.log"
    raw = build_launchagent_plist(exe, wd, log, associated_bundle_id="com.voice-mcp.app")
    parsed = plistlib.loads(raw)
    assert parsed["Label"] == "com.voice-mcp.daemon"
    assert parsed["ProgramArguments"] == [str(exe)]
    assert parsed["WorkingDirectory"] == str(wd)
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] is True
    assert parsed["LimitLoadToSessionType"] == "Aqua"
    assert parsed["AssociatedBundleIdentifiers"] == ["com.voice-mcp.app"]
    assert parsed["StandardOutPath"] == str(log)


def test_build_macos_app_info_plist() -> None:
    import plistlib

    raw = build_macos_app_info_plist()
    parsed = plistlib.loads(raw)
    assert parsed["CFBundleIdentifier"] == "com.voice-mcp.app"
    assert parsed["CFBundleExecutable"] == "VoiceMCP"
    assert parsed["LSUIElement"] is True
    assert isinstance(parsed["NSMicrophoneUsageDescription"], str)
    assert parsed["NSMicrophoneUsageDescription"]


def test_is_headset_output() -> None:
    from voice_mcp.config import is_headset_output

    assert is_headset_output("AirPods Pro de Wylliam")
    assert is_headset_output("External Headphones")
    assert not is_headset_output("DELL S2721HS")
    assert not is_headset_output("MacBook Pro Speakers")
    assert not is_headset_output(None)


def test_interrupt_state(tmp_path) -> None:
    import time

    from voice_mcp.state import interrupt_requested_since, is_speaking, request_interrupt, set_speaking

    sp, it = tmp_path / "speaking.json", tmp_path / "interrupt.json"
    assert not is_speaking(sp)
    set_speaking(True, sp)
    assert is_speaking(sp)
    set_speaking(False, sp)
    assert not is_speaking(sp)
    start = time.time()
    assert not interrupt_requested_since(start, it)
    request_interrupt(it)
    assert interrupt_requested_since(start, it)
    assert not interrupt_requested_since(time.time() + 5, it)
