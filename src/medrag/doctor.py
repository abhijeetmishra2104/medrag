"""Health checks for the machine and the configuration, shown by ``medrag doctor``."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Literal

import httpx
import psutil

from medrag.config import Settings

Status = Literal["ok", "warn", "fail"]

MIN_FREE_DISK_GB = 20.0  # corpus, indexes and model files need room
MIN_AVAILABLE_RAM_GB = 1.5  # below this, loading a model will push the machine into swap
MIN_FREE_MEMORY_PCT = 20  # macOS "memory free percentage"; below this the system is under pressure


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def check_python() -> Check:
    v = sys.version_info
    ok = (v.major, v.minor) == (3, 12)
    return Check("python", "ok" if ok else "fail", f"{v.major}.{v.minor}.{v.micro} (need 3.12)")


def check_disk(path: str = ".") -> Check:
    free_gb = shutil.disk_usage(path).free / 1e9
    status: Status = "ok" if free_gb >= MIN_FREE_DISK_GB else "warn"
    return Check("disk", status, f"{free_gb:.1f} GB free (want >= {MIN_FREE_DISK_GB:.0f} GB)")


def _macos_memory_free_pct() -> int | None:
    """The kernel's own memory-pressure gauge (what ``memory_pressure`` prints). None off macOS.

    On macOS, psutil's "available" counts only free and inactive pages and looks alarming even when the
    system can reclaim compressed and cached memory, so this number is the better guide there.
    """
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, timeout=2
        )
        return int(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def check_ram() -> Check:
    mem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    avail_gb = mem.available / 1e9
    free_pct = _macos_memory_free_pct()
    if free_pct is not None:
        ok = free_pct >= MIN_FREE_MEMORY_PCT
        want = f"want memory free >= {MIN_FREE_MEMORY_PCT}%"
    else:
        ok = avail_gb >= MIN_AVAILABLE_RAM_GB
        want = f"want >= {MIN_AVAILABLE_RAM_GB} GB available"
    detail = f"{mem.total / 1e9:.1f} GB total, {avail_gb:.1f} GB available"
    if free_pct is not None:
        detail += f", memory free {free_pct}%"
    detail += f", swap used {swap.used / 1e9:.1f} GB ({want})"
    return Check("ram", "ok" if ok else "warn", detail)


def check_ollama(settings: Settings, timeout: float = 3.0) -> Check:
    entry = next((p for p in settings.llm.providers.values() if p.kind == "ollama"), None)
    if entry is None:
        return Check("ollama", "warn", "no ollama provider in config")
    try:
        response = httpx.get(entry.base_url.rstrip("/") + "/api/tags", timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return Check("ollama", "fail", f"not reachable at {entry.base_url}: {type(exc).__name__}")
    names = {m.get("name", "") for m in response.json().get("models", [])}
    if entry.model not in names and f"{entry.model}:latest" not in names:
        return Check("ollama", "fail", f"reachable, but model {entry.model} is not pulled")
    detail = f"reachable, model {entry.model} present"
    status: Status = "ok"
    try:
        loaded = httpx.get(entry.base_url.rstrip("/") + "/api/ps", timeout=timeout).json()
        running = loaded.get("models", [])
    except (httpx.HTTPError, ValueError):
        running = []
    if running:
        total_gb = sum(m.get("size", 0) for m in running) / 1e9
        detail += (
            f"; loaded now: {', '.join(m.get('name', '?') for m in running)} ({total_gb:.1f} GB)"
        )
        if len(running) > 1:  # two models in RAM at once breaks the 8 GB budget
            status = "warn"
    return Check("ollama", status, detail)


def check_api_keys(settings: Settings, online: bool = True, timeout: float = 10.0) -> list[Check]:
    """Key present for the main provider (and fallback); with ``online``, ask the provider to list models.

    Listing models is free and does not use generation quota, but it proves the key works.
    """
    checks = []
    wanted = [settings.llm.provider]
    if settings.llm.fallback and settings.llm.fallback not in wanted:
        wanted.append(settings.llm.fallback)
    for name in wanted:
        entry = settings.llm.providers[name]
        if entry.api_key_name is None:
            continue
        key = settings.api_key_for(name)
        label = f"key:{name}"
        if not key:
            checks.append(Check(label, "fail", f"{entry.api_key_name.upper()} not set in .env"))
            continue
        if not online:
            checks.append(Check(label, "ok", "present (not checked online)"))
            continue
        try:
            response = httpx.get(
                entry.base_url.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {key}"},
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            checks.append(Check(label, "warn", f"present, provider unreachable: {exc}"))
            continue
        if response.status_code in (401, 403):
            checks.append(
                Check(label, "fail", f"present but rejected (HTTP {response.status_code})")
            )
        elif response.is_success:
            ids = {m.get("id", "") for m in response.json().get("data", [])}
            model_ok = not ids or any(i.removeprefix("models/") == entry.model for i in ids)
            detail = f"valid, model {entry.model} " + ("listed" if model_ok else "NOT listed")
            checks.append(Check(label, "ok" if model_ok else "fail", detail))
        else:
            checks.append(Check(label, "warn", f"present, /models returned {response.status_code}"))
    return checks


def _uses_ollama(settings: Settings) -> bool:
    """True when the main or fallback provider is a local Ollama model."""
    names = [settings.llm.provider, settings.llm.fallback]
    return any(n and settings.llm.providers[n].kind == "ollama" for n in names)


def run_checks(settings: Settings, online: bool = True) -> list[Check]:
    return [
        check_python(),
        Check("config", "ok", f"provider={settings.llm.provider} fallback={settings.llm.fallback}"),
        *check_api_keys(settings, online=online),
        *([check_ollama(settings)] if _uses_ollama(settings) else []),
        check_disk(),
        check_ram(),
    ]
