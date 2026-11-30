"""Démon clavier macOS pour remplacer Wispr Flow sur la touche Fn.

Gestes :
- Tap Fn pendant que la voix parle : interrompt la lecture et passe à l'écoute.
- Maintenir Fn (>= 200 ms) : pré-capture dès l'appui + 250 ms au relâchement, dictée
  push-to-talk en mode 'ecrit' (Open Space), colle au curseur sans appuyer sur Entrée.
- Double-tap Fn (< 400 ms) : lance directement une écoute vocale ('oral', colle
  '[mode vocal] ...' + Entrée -> réponse vocale + barge-in) ; si une écoute vocale
  est déjà en cours, l'annule et repasse en 'ecrit'.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import ctypes
import dataclasses
import hashlib
import json
import logging
import os
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

import sounddevice as sd

from voice_mcp.config import (
    PROJECT_ROOT,
    VoiceConfig,
    configure_ssl,
    load_config,
    refresh_audio_devices,
    require_gradium_key,
    update_env_value,
)
from voice_mcp.state import MODE_ECRIT, MODE_ORAL, get_mode, is_speaking, request_interrupt, set_mode
from voice_mcp.stt import (
    BLOCK_SIZE,
    SAMPLE_RATE,
    listen_gradium,
    listen_gradium_push_to_talk,
    play_tone_sequence,
)

logger = logging.getLogger("voice_mcp.daemon")

_KEYCODE_V = 9
_KEYCODE_RETURN = 36
_KEYCODE_FN = 63
_DEFAULT_PREFIX = "[mode vocal] "
_MAX_PRECAPTURE_FRAMES = 30  # ~2,4 s max en pré-capture locale sans appel réseau

LAUNCHAGENT_LABEL = "com.voice-mcp.daemon"
LAUNCHAGENT_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHAGENT_LABEL}.plist"
LAUNCHAGENT_LOG_PATH = Path.home() / "Library" / "Logs" / "voice-mcp-daemon.log"
APP_BUNDLE_NAME = "VoiceMCP"
APP_BUNDLE_ID = "com.voice-mcp.app"
APP_BUNDLE_PATH = Path.home() / "Applications" / f"{APP_BUNDLE_NAME}.app"
MENUBAR_VOICES = ("Noémie", "Tiphaine", "Hélène", "Maëlys", "Arnaud", "Marius", "Augustin")


class FnGestureDetector:
    """Machine à états pure détectant `fn_down`, `hold` et `double_tap` sur Fn."""

    def __init__(self, hold_threshold_s: float = 0.20, double_tap_window_s: float = 0.40) -> None:
        self.hold_threshold_s = hold_threshold_s
        self.double_tap_window_s = double_tap_window_s
        self._fn_is_down = False
        self._down_ts = 0.0
        self._in_hold = False
        self._cancelled = False
        self._pending_tap_ts: float | None = None

    def on_fn_down(self, now: float) -> str | None:
        if self._fn_is_down:
            return None
        self._fn_is_down = True
        self._down_ts = now
        self._in_hold = False
        self._cancelled = False
        return "fn_down"

    def on_other_key(self, now: float) -> str | None:
        """Annule le geste Fn en cours lorsqu'une combinaison de touches est utilisée."""
        del now
        if self._fn_is_down and not self._cancelled:
            self._cancelled = True
            self._pending_tap_ts = None
            return "cancelled"
        return None

    def on_tick(self, now: float) -> str | None:
        if self._fn_is_down and not self._cancelled and not self._in_hold:
            if (now - self._down_ts) >= self.hold_threshold_s:
                self._in_hold = True
                self._pending_tap_ts = None
                return "hold_start"
        return None

    def on_fn_up(self, now: float) -> str | None:
        if not self._fn_is_down:
            return None
        self._fn_is_down = False

        if self._cancelled:
            self._in_hold = False
            self._pending_tap_ts = None
            return "cancelled"

        if self._in_hold:
            self._in_hold = False
            self._pending_tap_ts = None
            return "hold_end"

        if self._pending_tap_ts is not None and (now - self._pending_tap_ts) <= self.double_tap_window_s:
            self._pending_tap_ts = None
            return "double_tap"

        self._pending_tap_ts = now
        return "short_tap"


class _MicCaptureSession:
    """Capture micro démarrée dès `fn_down` sur le thread asyncio, zéro I/O dans Quartz."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.committed = False
        self._closed = False
        self._capturing = True
        self._stream: sd.RawInputStream | None = None

    def _callback(self, indata, _frames: int, _time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            logger.debug("État pré-capture micro : %s", status)
        if self._capturing and not self._closed:
            self._loop.call_soon_threadsafe(self._push_frame, bytes(indata))

    def _push_frame(self, data: bytes) -> None:
        if not self._capturing or self._closed:
            return
        if not self.committed and self.queue.qsize() >= _MAX_PRECAPTURE_FRAMES:
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
        self.queue.put_nowait(data)

    def start(self) -> None:
        if self._closed:
            return
        try:
            refresh_audio_devices()
            self._stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                channels=1,
                dtype="int16",
                callback=self._callback,
            )
            self._stream.start()
        except Exception:
            logger.exception("Impossible de démarrer la pré-capture micro")
            self._closed = True

    def stop_capture(self) -> None:
        """Arrête l'enregistrement micro tout en laissant la queue lisible jusqu'à None."""
        self._capturing = False
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
                self._stream.close()
            self._stream = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_capture()
        while not self.queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()


def _read_clipboard() -> bytes | None:
    try:
        res = subprocess.run(["pbpaste"], capture_output=True, timeout=2)
        return res.stdout if res.returncode == 0 else None
    except Exception:
        return None


def _write_clipboard_bytes(data: bytes) -> None:
    subprocess.run(["pbcopy"], input=data, check=True, timeout=2)


def _send_keystroke(keycode: int, flags: int = 0) -> None:
    import Quartz

    for is_down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(None, keycode, is_down)
        if flags:
            Quartz.CGEventSetFlags(ev, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def paste_text(text: str, *, press_enter: bool = False) -> None:
    """Colle `text` dans l'application active via Cmd+V en restaurant le presse-papiers."""
    cleaned = text.strip()
    if not cleaned:
        return
    import Quartz

    previous = _read_clipboard()
    try:
        _write_clipboard_bytes(cleaned.encode("utf-8"))
        time.sleep(0.03)
        _send_keystroke(_KEYCODE_V, Quartz.kCGEventFlagMaskCommand)
        if press_enter:
            time.sleep(0.06)
            _send_keystroke(_KEYCODE_RETURN)
        time.sleep(0.15)
    finally:
        if previous is not None:
            with contextlib.suppress(Exception):
                _write_clipboard_bytes(previous)


def check_macos_permissions() -> dict[str, object]:
    """Vérifie les permissions macOS requises (Surveillance de l'entrée & Accessibilité)."""
    import Quartz

    listen_ok = bool(Quartz.CGPreflightListenEventAccess())
    post_ok = bool(Quartz.CGPreflightPostEventAccess())
    ax_trusted = False
    try:
        app_services = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        app_services.AXIsProcessTrusted.restype = ctypes.c_bool
        ax_trusted = bool(app_services.AXIsProcessTrusted())
    except Exception:
        ax_trusted = False

    fn_setting = None
    try:
        out = subprocess.run(
            ["defaults", "read", "com.apple.HIToolbox", "AppleFnUsageType"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if out.returncode == 0:
            fn_setting = out.stdout.strip()
    except Exception:
        fn_setting = None

    tap_created = False
    try:
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged) | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            mask,
            lambda _p, _t, ev, _r: ev,
            None,
        )
        tap_created = tap is not None
    except Exception:
        tap_created = False

    return {
        "input_monitoring_ok": listen_ok or tap_created,
        "event_tap_ok": tap_created,
        "accessibility_ok": ax_trusted,
        "post_event_ok": post_ok,
        "apple_fn_usage_type": fn_setting,
    }


def build_macos_app_info_plist(
    bundle_id: str = APP_BUNDLE_ID,
    app_name: str = APP_BUNDLE_NAME,
) -> bytes:
    """Génère le fichier `Info.plist` du bundle natif macOS (micro + barre de menus sans Dock)."""
    payload = {
        "CFBundleName": app_name,
        "CFBundleDisplayName": app_name,
        "CFBundleIdentifier": bundle_id,
        "CFBundleExecutable": app_name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "0.1.0",
        "CFBundleVersion": "1",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "VoiceMCP utilise le microphone pour la dictée vocale (touche Fn) "
            "et l'échange oral avec vos agents."
        ),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)


def _find_python_embed_flags() -> tuple[str, list[str]] | None:
    """Résout le dossier d'en-têtes et la bibliothèque Python à lier dans le lanceur natif."""
    include_dir = sysconfig.get_config_var("INCLUDEPY")
    if not include_dir or not (Path(include_dir) / "Python.h").is_file():
        return None

    candidates: list[Path] = []
    fw_prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    ld_library = sysconfig.get_config_var("LDLIBRARY")
    libdir = sysconfig.get_config_var("LIBDIR")
    version = sysconfig.get_config_var("VERSION")

    if fw_prefix and ld_library:
        candidates.append(Path(fw_prefix) / ld_library)
    if libdir and ld_library:
        candidates.append(Path(libdir) / ld_library)
    if libdir and version:
        candidates.append(Path(libdir) / f"libpython{version}.dylib")

    for lib_path in candidates:
        if lib_path.is_file():
            return str(include_dir), [str(lib_path)]
    return None


def _render_app_launcher_source(venv_python: Path, workdir: Path) -> str:
    """Génère le source Objective-C embarquant Python 3.12 dans un `.app` macOS natif."""
    venv_literal = json.dumps(str(venv_python))
    workdir_literal = json.dumps(str(workdir))
    return f"""#define PY_SSIZE_T_CLEAN
#include <Python.h>
#import <AVFoundation/AVFoundation.h>
#import <ApplicationServices/ApplicationServices.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *VENV_PYTHON = {venv_literal};
static const char *WORKDIR = {workdir_literal};

static int should_skip_prompts(int argc, char *argv[]) {{
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--check-permissions") == 0 ||
            strcmp(argv[i], "--help") == 0 ||
            strcmp(argv[i], "-h") == 0 ||
            strcmp(argv[i], "--install-launchagent") == 0 ||
            strcmp(argv[i], "--uninstall-launchagent") == 0) {{
            return 1;
        }}
    }}
    return 0;
}}

static void ensure_microphone_access(void) {{
    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    if (status == AVAuthorizationStatusNotDetermined) {{
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block BOOL granted = NO;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL ok) {{
            granted = ok;
            dispatch_semaphore_signal(sem);
        }}];
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC));
        fprintf(
            stderr,
            "VoiceMCP: autorisation microphone %s.\\n",
            granted ? "accordée" : "refusée"
        );
    }} else if (status == AVAuthorizationStatusDenied || status == AVAuthorizationStatusRestricted) {{
        fprintf(
            stderr,
            "⚠️  VoiceMCP: accès Microphone refusé (Réglages Système > Confidentialité > Micro).\\n"
        );
    }}
}}

static void ensure_accessibility_prompt(void) {{
    if (!AXIsProcessTrusted()) {{
        NSDictionary *opts = @{{(__bridge id)kAXTrustedCheckOptionPrompt: @YES}};
        AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
    }}
}}

int main(int argc, char *argv[]) {{
    if (chdir(WORKDIR) != 0) {{
        perror("VoiceMCP chdir");
    }}

    if (!should_skip_prompts(argc, argv)) {{
        @autoreleasepool {{
            ensure_microphone_access();
            ensure_accessibility_prompt();
        }}
    }}

    PyConfig config;
    PyConfig_InitPythonConfig(&config);

    PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, VENV_PYTHON);
    if (PyStatus_Exception(status)) {{
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }}

    int py_argc = argc + 2;
    char **py_argv = (char **)calloc((size_t)py_argc, sizeof(char *));
    if (py_argv == NULL) {{
        PyConfig_Clear(&config);
        return 1;
    }}
    py_argv[0] = (char *)VENV_PYTHON;
    py_argv[1] = (char *)"-m";
    py_argv[2] = (char *)"voice_mcp.daemon";
    for (int i = 1; i < argc; i++) {{
        py_argv[i + 2] = argv[i];
    }}

    status = PyConfig_SetBytesArgv(&config, py_argc, py_argv);
    if (PyStatus_Exception(status)) {{
        free(py_argv);
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }}

    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {{
        free(py_argv);
        Py_ExitStatusException(status);
    }}

    int rc = Py_RunMain();
    free(py_argv);
    return rc;
}}
"""


def build_macos_app_bundle(
    app_path: Path = APP_BUNDLE_PATH,
    *,
    workdir: Path = PROJECT_ROOT,
    venv_python: Path | None = None,
    force_rebuild: bool = False,
) -> Path | None:
    """Compile un bundle natif `VoiceMCP.app` portant les permissions TCC macOS."""
    if sys.platform != "darwin":
        return None
    if venv_python is None:
        candidate = workdir / ".venv" / "bin" / "python3"
        venv_python = candidate if candidate.exists() else Path(sys.executable)

    clang_bin = shutil.which("clang")
    embed_flags = _find_python_embed_flags()
    if clang_bin is None or embed_flags is None:
        return None

    include_dir, link_libs = embed_flags
    app_name = app_path.stem or APP_BUNDLE_NAME
    contents_dir = app_path / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    binary_path = macos_dir / app_name
    stamp_path = resources_dir / "build.sha256"

    info_plist_bytes = build_macos_app_info_plist(APP_BUNDLE_ID, app_name)
    source = _render_app_launcher_source(venv_python, workdir)
    stamp = hashlib.sha256(source.encode("utf-8") + info_plist_bytes).hexdigest()

    if (
        not force_rebuild
        and binary_path.is_file()
        and stamp_path.is_file()
        and stamp_path.read_text(encoding="utf-8").strip() == stamp
    ):
        return binary_path

    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)
    (contents_dir / "Info.plist").write_bytes(info_plist_bytes)

    with tempfile.TemporaryDirectory(prefix="voice_mcp_app_") as tmpdir:
        src_path = Path(tmpdir) / "main.m"
        src_path.write_text(source, encoding="utf-8")
        cmd = [
            clang_bin,
            "-fobjc-arc",
            "-O2",
            f"-I{include_dir}",
            str(src_path),
            *link_libs,
            "-framework",
            "Foundation",
            "-framework",
            "AVFoundation",
            "-framework",
            "ApplicationServices",
            "-o",
            str(binary_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Compilation VoiceMCP.app échouée : {res.stderr.strip()}")

    binary_path.chmod(0o755)
    codesign_bin = shutil.which("codesign")
    if codesign_bin is not None:
        res = subprocess.run(
            [codesign_bin, "--force", "--deep", "--sign", "-", "--identifier", APP_BUNDLE_ID, str(app_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Signature VoiceMCP.app échouée : {res.stderr.strip()}")

    stamp_path.write_text(stamp + "\n", encoding="utf-8")
    return binary_path


def build_launchagent_plist(
    executable: Path,
    workdir: Path,
    log_path: Path = LAUNCHAGENT_LOG_PATH,
    *,
    label: str = LAUNCHAGENT_LABEL,
    associated_bundle_id: str | None = None,
) -> bytes:
    """Génère le contenu plist d'un LaunchAgent macOS pour démarrer `voice-daemon` à la connexion."""
    payload: dict[str, object] = {
        "Label": label,
        "ProgramArguments": [str(executable)],
        "WorkingDirectory": str(workdir),
        "RunAtLoad": True,
        "KeepAlive": True,
        "LimitLoadToSessionType": "Aqua",
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        },
    }
    if associated_bundle_id:
        payload["AssociatedBundleIdentifiers"] = [associated_bundle_id]
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)


def install_launchagent(
    plist_path: Path = LAUNCHAGENT_PATH,
    log_path: Path = LAUNCHAGENT_LOG_PATH,
    *,
    use_app_bundle: bool = True,
    force_rebuild: bool = False,
) -> Path:
    """Écrit le LaunchAgent et le démarre immédiatement via `launchctl`."""
    associated_bundle_id: str | None = None
    executable: Path | None = None
    if use_app_bundle:
        executable = build_macos_app_bundle(force_rebuild=force_rebuild)
        if executable is not None:
            associated_bundle_id = APP_BUNDLE_ID

    if executable is None:
        executable = Path(sys.executable).parent / "voice-daemon"
        if not executable.is_file():
            executable = PROJECT_ROOT / ".venv" / "bin" / "voice-daemon"
        if not executable.is_file():
            raise FileNotFoundError(f"Exécutable voice-daemon introuvable : {executable}")

    plist_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    plist_path.write_bytes(
        build_launchagent_plist(
            executable,
            PROJECT_ROOT,
            log_path,
            associated_bundle_id=associated_bundle_id,
        )
    )

    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", domain, str(plist_path)], capture_output=True, text=True)
    res = subprocess.run(["launchctl", "bootstrap", domain, str(plist_path)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"launchctl bootstrap a échoué ({res.returncode}) : {res.stderr.strip()}")
    return plist_path


def uninstall_launchagent(plist_path: Path = LAUNCHAGENT_PATH) -> bool:
    """Décharge et supprime le LaunchAgent macOS."""
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", domain, str(plist_path)], capture_output=True, text=True)
    if plist_path.is_file():
        plist_path.unlink()
        return True
    return False


class _MenuBarController:
    """Icône barre de menus macOS native (AppKit) pilotant le démon sans Dock."""

    def __init__(self, daemon: "VoiceDaemon") -> None:
        import AppKit
        from Foundation import NSObject

        self._daemon = daemon
        self._app = AppKit.NSApplication.sharedApplication()
        self._app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

        self._status_item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(
            AppKit.NSVariableStatusItemLength
        )
        self._last_icon = ""

        class _MenuDelegate(NSObject):
            def toggleMode_(self_obj, _sender):  # noqa: N805
                self_obj._controller.toggle_mode()

            def selectVoice_(self_obj, sender):  # noqa: N805
                self_obj._controller.select_voice(str(sender.title()))

            def quitApp_(self_obj, _sender):  # noqa: N805
                self_obj._controller.quit()

        self._delegate = _MenuDelegate.alloc().init()
        self._delegate._controller = self
        self._menu = AppKit.NSMenu.alloc().init()

        self._status_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("", None, "")
        self._status_menu_item.setEnabled_(False)
        self._menu.addItem_(self._status_menu_item)

        self._toggle_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Basculer Oral / Écrit", "toggleMode:", ""
        )
        self._toggle_item.setTarget_(self._delegate)
        self._menu.addItem_(self._toggle_item)

        voices_menu = AppKit.NSMenu.alloc().init()
        self._voice_items: dict[str, object] = {}
        for name in MENUBAR_VOICES:
            item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(name, "selectVoice:", "")
            item.setTarget_(self._delegate)
            voices_menu.addItem_(item)
            self._voice_items[name] = item

        voices_root = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Voix (FR)", None, "")
        voices_root.setSubmenu_(voices_menu)
        self._menu.addItem_(voices_root)

        self._menu.addItem_(AppKit.NSMenuItem.separatorItem())
        quit_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Quitter voice-daemon", "quitApp:", "")
        quit_item.setTarget_(self._delegate)
        self._menu.addItem_(quit_item)

        self._status_item.setMenu_(self._menu)
        self.sync()

    def toggle_mode(self) -> None:
        self._daemon.toggle_mode_from_ui()
        self.sync()

    def select_voice(self, name: str) -> None:
        self._daemon.set_voice_from_ui(name)
        self.sync()

    def quit(self) -> None:
        self._daemon.shutdown()
        self._app.terminate_(None)

    def sync(self) -> None:
        """Synchronise l'icône et le menu sur le thread principal (appelé depuis le timer 30 ms)."""
        import AppKit

        icon = self._daemon.desired_icon()
        if icon != self._last_icon:
            btn = self._status_item.button()
            if btn is not None:
                btn.setTitle_(icon)
            self._last_icon = icon

        mode_label = "Oral (Noémie + barge-in)" if get_mode() == MODE_ORAL else "Écrit (Open Space)"
        voice_name = self._daemon.config.phonon_voice
        self._status_menu_item.setTitle_(f"Mode : {mode_label} | Voix : {voice_name}")
        for name, item in self._voice_items.items():
            item.setState_(AppKit.NSControlStateValueOn if name == voice_name else AppKit.NSControlStateValueOff)

    def run_event_loop(self) -> None:
        self._app.run()


class VoiceDaemon:
    """Démon clavier macOS pilotant dictée Open Space et interaction vocale sur Fn."""

    def __init__(
        self,
        config: VoiceConfig,
        *,
        hold_ms: int = 200,
        tail_ms: int = 250,
        double_tap_ms: int = 400,
        prefix: str = _DEFAULT_PREFIX,
        menubar: bool = True,
    ) -> None:
        self.config = config
        self.tail_s = max(0.0, tail_ms / 1000.0)
        self.prefix = prefix
        self.menubar_enabled = menubar
        self.detector = FnGestureDetector(
            hold_threshold_s=hold_ms / 1000.0,
            double_tap_window_s=double_tap_ms / 1000.0,
        )
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._active_future: concurrent.futures.Future | None = None
        self._release_event: asyncio.Event | None = None
        self._pre_capture: _MicCaptureSession | None = None
        self._oral_listening = False
        self._hold_listening = False
        self._prev_fn_down = False
        self._tap = None
        self._menubar: _MenuBarController | None = None

    def desired_icon(self) -> str:
        if self._oral_listening or self._hold_listening:
            return "🔴"
        return "🔊" if get_mode() == MODE_ORAL else "🎙️"

    def toggle_mode_from_ui(self) -> None:
        if get_mode() == MODE_ORAL:
            set_mode(MODE_ECRIT)
            self._cancel_active_task()
            logger.info("Menu -> bascule mode=%s", MODE_ECRIT)
        else:
            set_mode(MODE_ORAL)
            logger.info("Menu -> bascule mode=%s", MODE_ORAL)

    def set_voice_from_ui(self, voice_name: str) -> None:
        update_env_value("VOICE_PHONON_VOICE", voice_name)
        self.config = dataclasses.replace(self.config, phonon_voice=voice_name)
        logger.info("Menu -> voix sélectionnée : %s", voice_name)

    def shutdown(self) -> None:
        self._discard_pre_capture()
        self._cancel_active_task()
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _cancel_active_task(self) -> None:
        fut = self._active_future
        if fut is not None and not fut.done():
            self._loop.call_soon_threadsafe(fut.cancel)
        self._active_future = None
        self._release_event = None
        self._oral_listening = False
        self._hold_listening = False

    def _discard_pre_capture(self) -> None:
        session = self._pre_capture
        self._pre_capture = None
        if session is not None and not session.committed:
            self._loop.call_soon_threadsafe(session.close)

    async def _run_hold_dictation(self, session: _MicCaptureSession | None, release_event: asyncio.Event) -> None:
        try:
            if session is not None:
                res = await listen_gradium_push_to_talk(
                    self.config,
                    release_event,
                    existing_queue=session.queue,
                    on_stop_capture=session.stop_capture,
                    tail_s=self.tail_s,
                )
            else:
                res = await listen_gradium_push_to_talk(
                    self.config,
                    release_event,
                    tail_s=self.tail_s,
                )
            if res.text:
                logger.info("Dictée collée (%s chars, %.2fs)", len(res.text), res.duration_s)
                await asyncio.to_thread(paste_text, res.text, press_enter=False)
            else:
                logger.info("Dictée vide (%.2fs)", res.duration_s)
        except asyncio.CancelledError:
            logger.info("Dictée annulée")
        except Exception:
            logger.exception("Erreur dictée push-to-talk")
        finally:
            self._hold_listening = False
            if session is not None:
                session.close()

    async def _run_oral_listen(self) -> None:
        try:
            await asyncio.to_thread(refresh_audio_devices)
            if self.config.beep_enabled:
                await asyncio.to_thread(play_tone_sequence, [(520.0, 0.06), (780.0, 0.08)])
                await asyncio.sleep(0.05)
            quiet_cfg = dataclasses.replace(self.config, beep_enabled=False)
            res = await listen_gradium(quiet_cfg)
            if self.config.beep_enabled:
                await asyncio.to_thread(play_tone_sequence, [(440.0, 0.06)])
            if res.text and get_mode() == MODE_ORAL:
                payload = f"{self.prefix}{res.text}" if self.prefix else res.text
                logger.info("Mode vocal -> envoi (%s chars, %.2fs)", len(payload), res.duration_s)
                await asyncio.to_thread(paste_text, payload, press_enter=True)
            else:
                logger.info("Écoute vocale sans texte (%s)", res.stop_reason)
        except asyncio.CancelledError:
            logger.info("Écoute vocale annulée")
        except Exception:
            logger.exception("Erreur écoute mode vocal")
        finally:
            self._oral_listening = False

    def _handle_action(self, action: str | None) -> None:
        if action is None:
            return

        if action == "fn_down":
            if self._active_future is None or self._active_future.done():
                self._discard_pre_capture()
                session = _MicCaptureSession(self._loop)
                self._pre_capture = session
                self._loop.call_soon_threadsafe(session.start)
            return

        if action in ("short_tap", "cancelled"):
            self._discard_pre_capture()
            if action == "short_tap" and is_speaking():
                request_interrupt()
                logger.info("Tap Fn pendant la lecture -> interruption de la voix")
            return

        if action == "hold_start":
            session = self._pre_capture
            self._pre_capture = None
            if session is not None:
                session.committed = True
            self._cancel_active_task()
            set_mode(MODE_ECRIT)
            self._hold_listening = True
            release_event = asyncio.Event()
            self._release_event = release_event
            logger.info("Fn maintenue -> dictée Open Space (mode=%s)", MODE_ECRIT)
            self._active_future = asyncio.run_coroutine_threadsafe(
                self._run_hold_dictation(session, release_event),
                self._loop,
            )
            return

        if action == "hold_end":
            if self._release_event is not None:
                self._loop.call_soon_threadsafe(self._release_event.set)
                self._release_event = None
            return

        if action == "double_tap":
            self._discard_pre_capture()
            if self._oral_listening:
                set_mode(MODE_ECRIT)
                self._cancel_active_task()
                logger.info("Double-tap Fn -> arrêt écoute, mode=%s (Open Space silencieux)", MODE_ECRIT)
                if self.config.beep_enabled:
                    asyncio.run_coroutine_threadsafe(
                        asyncio.to_thread(play_tone_sequence, [(780.0, 0.06), (440.0, 0.08)]),
                        self._loop,
                    )
            else:
                self._cancel_active_task()
                set_mode(MODE_ORAL)
                self._oral_listening = True
                logger.info("Double-tap Fn -> écoute vocale directe (mode=%s)", MODE_ORAL)
                self._active_future = asyncio.run_coroutine_threadsafe(self._run_oral_listen(), self._loop)

    def _on_quartz_event(self, _proxy, event_type, event, _refcon):
        import Quartz

        if event_type in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
            if self._tap is not None:
                Quartz.CGEventTapEnable(self._tap, True)
            return event

        now = time.monotonic()
        if event_type == Quartz.kCGEventKeyDown:
            keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            if keycode != _KEYCODE_FN:
                self._handle_action(self.detector.on_other_key(now))
            return event

        if event_type == Quartz.kCGEventFlagsChanged:
            flags = Quartz.CGEventGetFlags(event)
            fn_down = bool(flags & Quartz.kCGEventFlagMaskSecondaryFn)
            other_mods = bool(
                flags
                & (
                    Quartz.kCGEventFlagMaskCommand
                    | Quartz.kCGEventFlagMaskControl
                    | Quartz.kCGEventFlagMaskAlternate
                    | Quartz.kCGEventFlagMaskShift
                )
            )
            if fn_down and not self._prev_fn_down:
                if not other_mods:
                    self._handle_action(self.detector.on_fn_down(now))
            elif not fn_down and self._prev_fn_down:
                self._handle_action(self.detector.on_fn_up(now))
            elif fn_down and other_mods:
                self._handle_action(self.detector.on_other_key(now))
            self._prev_fn_down = fn_down

        return event

    def _on_timer(self, _timer, _info) -> None:
        self._handle_action(self.detector.on_tick(time.monotonic()))
        if self._menubar is not None:
            self._menubar.sync()

    def run(self) -> int:
        import Quartz

        require_gradium_key(self.config)
        perms = check_macos_permissions()
        if not perms["event_tap_ok"]:
            with contextlib.suppress(Exception):
                Quartz.CGRequestListenEventAccess()
            print(
                "❌ Permission macOS 'Surveillance de l'entrée' requise pour écouter la touche Fn.\n"
                "   Réglages Système > Confidentialité et sécurité > Surveillance de l'entrée → activer VoiceMCP (ou Terminal / Python).",
                file=sys.stderr,
            )
            return 1
        if not perms["accessibility_ok"]:
            print(
                "⚠️  Permission 'Accessibilité' non détectée : le collage automatique (Cmd+V) risque d'être bloqué.\n"
                "   Réglages Système > Confidentialité et sécurité > Accessibilité → activer VoiceMCP (ou Terminal / Python).",
                file=sys.stderr,
            )

        if self.menubar_enabled:
            try:
                self._menubar = _MenuBarController(self)
            except Exception:
                logger.warning("Barre de menus indisponible, repli sans icône", exc_info=True)
                self._menubar = None

        self._loop_thread.start()
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged) | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
        self._tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            mask,
            self._on_quartz_event,
            None,
        )
        if self._tap is None:
            print("❌ Impossible de créer CGEventTap.", file=sys.stderr)
            return 1

        source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
        run_loop = Quartz.CFRunLoopGetCurrent()
        Quartz.CFRunLoopAddSource(run_loop, source, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(self._tap, True)

        timer = Quartz.CFRunLoopTimerCreate(
            None,
            Quartz.CFAbsoluteTimeGetCurrent() + 0.03,
            0.03,
            0,
            0,
            self._on_timer,
            None,
        )
        Quartz.CFRunLoopAddTimer(run_loop, timer, Quartz.kCFRunLoopCommonModes)

        print(
            f"🎙️  voice-daemon actif (mode={get_mode()}, région={self.config.gradium_region.upper()}, "
            f"voix={self.config.phonon_voice}, menubar={'oui' if self._menubar else 'non'})\n"
            "   • Maintenir Fn      → dictée silencieuse Open Space (colle au curseur)\n"
            "   • Double-tap Fn     → écoute vocale directe (barge-in ; refaire pendant écoute = stop)\n"
            "   • Ctrl+C pour quitter",
            flush=True,
        )
        try:
            if self._menubar is not None:
                self._menubar.run_event_loop()
            else:
                Quartz.CFRunLoopRun()
        except KeyboardInterrupt:
            print("\nArrêt de voice-daemon.")
        finally:
            self.shutdown()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Démon clavier macOS Fn pour voice-mcp")
    parser.add_argument("--check-permissions", action="store_true", help="Vérifie les permissions macOS et quitte")
    parser.add_argument("--install-launchagent", action="store_true", help="Installe et démarre le LaunchAgent macOS")
    parser.add_argument("--rebuild-app", action="store_true", help="Recompile ~/Applications/VoiceMCP.app lors de l'installation")
    parser.add_argument("--uninstall-launchagent", action="store_true", help="Arrête et supprime le LaunchAgent macOS")
    parser.add_argument("--no-menubar", action="store_true", help="Désactive l'icône dans la barre de menus macOS")
    parser.add_argument("--hold-ms", type=int, default=200, help="Durée d'appui Fn pour déclencher la dictée (ms)")
    parser.add_argument("--tail-ms", type=int, default=250, help="Marge d'écoute après relâchement Fn (ms)")
    parser.add_argument("--double-tap-ms", type=int, default=400, help="Fenêtre double-tap Fn (ms)")
    parser.add_argument("--prefix", default=_DEFAULT_PREFIX, help="Préfixe ajouté en mode interaction vocale")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_ssl()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    if args.check_permissions:
        print(json.dumps(check_macos_permissions(), ensure_ascii=False, indent=2))
        return 0
    if args.install_launchagent:
        plist = install_launchagent(force_rebuild=args.rebuild_app)
        print(f"✅ LaunchAgent installé et démarré : {plist}")
        if APP_BUNDLE_PATH.exists():
            print(f"   App macOS : {APP_BUNDLE_PATH}")
        print(f"   Logs : {LAUNCHAGENT_LOG_PATH}")
        return 0
    if args.uninstall_launchagent:
        removed = uninstall_launchagent()
        print("✅ LaunchAgent désinstallé." if removed else "Aucun LaunchAgent trouvé.")
        return 0
    config = load_config()
    daemon = VoiceDaemon(
        config,
        hold_ms=args.hold_ms,
        tail_ms=args.tail_ms,
        double_tap_ms=args.double_tap_ms,
        prefix=args.prefix,
        menubar=not args.no_menubar,
    )
    return daemon.run()


if __name__ == "__main__":
    raise SystemExit(main())
