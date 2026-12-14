"""LM Studio app and engine versions, for meta.json sessions and the round logs.

    python lmstudio_versions.py [--home DIR] [--app PATH]   # prints JSON plus the auto-update flag

lmstudio_versions() never raises; whatever it cannot read comes back as None.
  app              the app bundle's CFBundleShortVersionString, e.g. "0.4.30+2" (else the version
                   LM Studio last recorded in .internal/historical-version-info.json)
  mlx_engine       the engine LM Studio uses for MLX (safetensors) models, "<engine name>@<version>",
                   e.g. "mlx-llm-mac-arm64-apple-metal-nax-advsimd@1.16.0"
  llamacpp_engine  the same for GGUF models, e.g. "llama.cpp-mac-arm64-apple-metal-advsimd@2.86.1"
The engines come from .internal/backend-preferences-v2.json: formatDefaults names the engine
selected for each model format and versions holds the version selected for it. If no version is
recorded there, the newest installed copy under extensions/backends is reported instead.

LM Studio home: $LMS_HOME if set (our own variable, for tests; LM Studio does not read it), else
the folder named in ~/.lmstudio-home-pointer (as the lms CLI resolves it), else ~/.lmstudio.
App bundle: $LMS_APP if set, else the path LM Studio records in .internal/app-install-location.json,
else /Applications/LM Studio.app. Standard library only; works on the system python3 too.
"""

import json
import os
import plistlib
import re
import sys
from pathlib import Path

DEFAULT_APP = Path("/Applications/LM Studio.app")


def lmstudio_home(home=None):
    """The LM Studio home folder (it need not exist)."""
    if home:
        return Path(home).expanduser()
    env = os.environ.get("LMS_HOME")
    if env:
        return Path(env).expanduser()
    try:
        pointed = (Path.home() / ".lmstudio-home-pointer").read_text(encoding="utf-8").strip()
        if pointed:
            return Path(pointed).expanduser()
    except (OSError, ValueError):
        pass
    return Path.home() / ".lmstudio"


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _app_bundle(home, app=None):
    if app:
        return Path(app).expanduser()
    env = os.environ.get("LMS_APP")
    if env:
        return Path(env).expanduser()
    info = _read_json(home / ".internal" / "app-install-location.json")
    if isinstance(info, dict) and isinstance(info.get("path"), str):
        p = info["path"]
        i = p.find(".app/")
        if i > 0:
            return Path(p[:i + 4])
    return DEFAULT_APP


def _app_version(home, app):
    try:
        with open(_app_bundle(home, app) / "Contents" / "Info.plist", "rb") as f:
            plist = plistlib.load(f)
        v = plist.get("CFBundleShortVersionString") or plist.get("CFBundleVersion")
        if isinstance(v, str) and v:
            return v
    except Exception:
        pass
    hist = _read_json(home / ".internal" / "historical-version-info.json")
    if isinstance(hist, dict):
        for t in hist.get("targetHistories") or []:
            if isinstance(t, dict) and t.get("target") == "lmstudio" and t.get("lastRecordedAppVersion"):
                build = t.get("lastRecordedAppBuildVersion")
                return str(t["lastRecordedAppVersion"]) + (f"+{build}" if build else "")
    return None


def _version_key(v):
    return tuple(int(x) for x in v.split("."))


def _engine(home, prefs, model_format):
    try:
        name = prefs["formatDefaults"][model_format]
        if not isinstance(name, str) or not name:
            return None
        version = (prefs.get("versions") or {}).get(name)
        if not version:  # no version recorded: the newest installed copy of that engine
            found = []
            for d in (home / "extensions" / "backends").iterdir():
                m = re.fullmatch(re.escape(name) + r"-(\d+(?:\.\d+)*)", d.name)
                if m and d.is_dir():
                    found.append(m.group(1))
            version = max(found, key=_version_key) if found else None
        return f"{name}@{version}" if version else name
    except Exception:
        return None


def lmstudio_versions(home=None, app=None):
    """{"app": ..., "mlx_engine": ..., "llamacpp_engine": ...}; never raises."""
    out = {"app": None, "mlx_engine": None, "llamacpp_engine": None}
    try:
        h = lmstudio_home(home)
        out["app"] = _app_version(h, app)
        prefs = _read_json(h / ".internal" / "backend-preferences-v2.json")
        if isinstance(prefs, dict):
            out["mlx_engine"] = _engine(h, prefs, "safetensors")
            out["llamacpp_engine"] = _engine(h, prefs, "gguf")
    except Exception:
        pass
    return out


def engine_auto_update(home=None):
    """settings.json developer.autoUpdateExtensionPacks: True, False, or None if unreadable.
    LM Studio's own default when the key is missing is True (False for the headless daemon)."""
    try:
        s = _read_json(lmstudio_home(home) / "settings.json")
        v = s["developer"]["autoUpdateExtensionPacks"]
        return v if isinstance(v, bool) else None
    except Exception:
        return None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print LM Studio app and engine versions as JSON.")
    ap.add_argument("--home", help="LM Studio home (default: $LMS_HOME, the home pointer, ~/.lmstudio)")
    ap.add_argument("--app", help="LM Studio.app bundle (default: $LMS_APP or the recorded install path)")
    args = ap.parse_args()
    print(json.dumps(lmstudio_versions(args.home, args.app)))
    au = engine_auto_update(args.home)
    print("Engine auto-update (settings.json developer.autoUpdateExtensionPacks): "
          + {True: "on", False: "off", None: "unknown"}[au])
    sys.exit(0)
