"""Provision the guest Python environment and tool dependencies."""

from __future__ import annotations

import logging
import shlex
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import requires as distribution_requires
from typing import Any
from uuid import uuid4

from .archives import (
    _cloudpickle_archive,
    _exact_pin,
    _package_archive,
    _pin_requirement,
)
from .constants import (
    _BROWSER_LINK,
    _EXTRA_MARKER,
    _HOST_VERSION,
    _NETWORK_ISOLATION_PROBE,
    _PLAYWRIGHT_LINK,
    _SATISFIED_PACKAGES,
    _SYSTEM_PACKAGES,
    _VERSION_PROBE,
)
from .errors import SandboxError
from .worker import _WORKER

logger = logging.getLogger(__name__)


class ProvisioningMixin:
    """Resolve Python and install everything the wrapped tools need."""

    async def _prepare(self: Any, handle: Any) -> None:
        """Resolve Python and provision the guest once per sandbox."""
        if self._prepared:
            return
        async with self._get_lock():
            if self._prepared:
                return
            if not await handle.fs.exists(self._workspace):
                await handle.fs.mkdir(self._workspace)
            for command in self._setup:
                output = await handle.shell(
                    command, cwd=self._workspace, timeout=self._setup_timeout
                )
                if output.exit_code != 0:
                    detail = (output.stderr_text or output.stdout_text).strip()
                    raise SandboxError(
                        f"Sandbox setup command failed: {command!r}"
                        + (f"\n{detail}" if detail else "")
                    )

            self._python = await self._resolve_python(handle)
            self._guest_paths = [self._cloudpickle_path]
            await handle.fs.write(self._cloudpickle_path, _cloudpickle_archive())
            if self._install_package:
                self._guest_paths.append(self._package_path)
                await handle.fs.write(self._package_path, _package_archive())

            await self._install_system_packages(handle)

            packages = self._requirements() if self._install_dependencies else []
            packages.extend(self._packages)
            if "browser" in self._families:
                packages.append(_pin_requirement("imageio-ffmpeg"))
            if packages:
                await self._pip_install(handle, packages)
            if "browser" in self._families:
                await self._ensure_browser(handle)
            if self._network_isolated:
                await self._check_network_isolation(handle)
            self._worker_root = f"/tmp/dspy-agent-tools-worker-{uuid4().hex}"
            await handle.fs.mkdir(self._worker_root)
            env = {"DSPY_AGENT_TOOLS_SANDBOX": "1"}
            if self._network_isolated:
                env["DSPY_AGENT_TOOLS_ISOLATE_NETWORK"] = "1"
            try:
                self._worker_job = await handle.exec_detached(
                    self._python,
                    ["-c", _WORKER, self._worker_root, *self._guest_paths],
                    cwd=self._workspace,
                    env=env,
                )
            except Exception as exc:
                raise SandboxError(
                    f"Could not start the sandbox worker: {exc}"
                ) from exc
            await self._wait_worker_ready(handle)
            self._sent_tools = set()
            await self._register_tools(handle)
            self._prepared = True

    async def _check_network_isolation(self: Any, handle: Any) -> None:
        """Fail fast when the guest cannot enter a private network namespace."""
        output = await handle.exec(
            self._python,
            ["-c", _NETWORK_ISOLATION_PROBE],
            cwd=self._workspace,
            timeout=self._setup_timeout,
        )
        if output.exit_code == 0:
            return
        detail = (output.stderr_text or output.stdout_text).strip()
        raise SandboxError(
            "Sandbox network isolation is unavailable"
            + (f":\n{detail}" if detail else "")
            + "\nPass network=True to allow tool network access."
        )

    async def _install_system_packages(self: Any, handle: Any) -> None:
        """Install family-specific system packages with the guest's manager."""
        apt = set(self._system_packages)
        apk = set(self._system_packages)
        rpm = set(self._system_packages)
        if self._install_system_dependencies:
            for family in self._families:
                spec = _SYSTEM_PACKAGES.get(family, {})
                apt.update(spec.get("apt", ()))
                apk.update(spec.get("apk", ()))
                rpm.update(spec.get("rpm", ()))
        blocks = [
            (
                "apt-get",
                apt,
                "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends",
                (
                    "status=$(dpkg-query -W -f='${Status}' \"$package\" "
                    "2>/dev/null || true)\n"
                    '      [ "$status" = "install ok installed" ] || missing=1'
                ),
                "dpkg-query",
            ),
            (
                "apk",
                apk,
                "apk add --no-cache",
                'apk info -e "$package" >/dev/null 2>&1 || missing=1',
                "apk",
            ),
            (
                "dnf",
                rpm,
                "dnf install -y",
                'rpm -q "$package" >/dev/null 2>&1 || missing=1',
                "rpm",
            ),
            (
                "microdnf",
                rpm,
                "microdnf install -y",
                'rpm -q "$package" >/dev/null 2>&1 || missing=1',
                "rpm",
            ),
            (
                "yum",
                rpm,
                "yum install -y",
                'rpm -q "$package" >/dev/null 2>&1 || missing=1',
                "rpm",
            ),
        ]
        commands: list[str] = []
        for manager, packages, install, check, query in blocks:
            if not packages:
                continue
            quoted = " ".join(shlex.quote(name) for name in sorted(packages))
            commands.append(
                f"if command -v {manager} >/dev/null 2>&1; then\n"
                f"  if command -v {query} >/dev/null 2>&1; then\n"
                f"    missing=0\n"
                f"    for package in {quoted}; do\n"
                f"      {check}\n"
                f"    done\n"
                f'    if [ "$missing" -eq 0 ]; then exit 0; fi\n'
                f"  fi\n"
                f"  {install} {quoted}\n"
                f"  exit 0\n"
                f"fi"
            )
        if not commands:
            return
        script = (
            "set -e\n"
            + "\n".join(commands)
            + (
                '\necho "No supported package manager (apt-get, apk, dnf, microdnf, yum)" >&2\nexit 127'
            )
        )
        output = await handle.shell(
            script, cwd=self._workspace, timeout=self._setup_timeout
        )
        if output.exit_code != 0:
            detail = (output.stderr_text or output.stdout_text).strip()
            raise SandboxError(
                "Installing guest system packages failed"
                + (f":\n{detail}" if detail else "")
            )

    async def _ensure_browser(self: Any, handle: Any) -> None:
        """Make pydoll's hard-coded Chrome path resolve to a real browser."""
        output = await handle.shell(
            _BROWSER_LINK, cwd=self._workspace, timeout=self._setup_timeout
        )
        if output.exit_code == 0:
            return
        await self._pip_install(handle, ("playwright",))
        fallback = await handle.shell(
            f"{shlex.quote(self._python)} -m playwright install --with-deps chromium",
            cwd=self._workspace,
            timeout=self._setup_timeout * 3,
        )
        if fallback.exit_code != 0:
            detail = (fallback.stderr_text or fallback.stdout_text).strip()
            raise SandboxError(
                "Could not install Chrome/Chromium in the sandbox"
                + (f":\n{detail}" if detail else "")
            )
        linked = await handle.shell(
            _PLAYWRIGHT_LINK, cwd=self._workspace, timeout=self._setup_timeout
        )
        if linked.exit_code != 0:
            raise SandboxError("Could not link the Playwright Chromium binary")

    async def _resolve_python(self: Any, handle: Any) -> str:
        """Find a guest interpreter matching the host, or raise."""
        if self._python_request == "auto":
            candidates = [
                f"python{_HOST_VERSION[0]}.{_HOST_VERSION[1]}",
                "python3",
                "python",
            ]
        else:
            candidates = [self._python_request]
        found: list[str] = []
        fallback: str | None = None
        for candidate in candidates:
            try:
                output = await handle.exec(
                    candidate, ["-c", _VERSION_PROBE], cwd=self._workspace
                )
            except Exception as exc:  # noqa: BLE001 - missing executable
                logger.debug("Python candidate %r unavailable: %s", candidate, exc)
                continue
            if output.exit_code != 0:
                continue
            version = output.stdout_text.strip().splitlines()[-1:] or [""]
            try:
                parts = tuple(int(part) for part in version[0].split(".")[:2])
            except ValueError:
                continue
            found.append(f"{candidate} ({version[0]})")
            if parts == _HOST_VERSION:
                return candidate
            if fallback is None:
                fallback = candidate
        if fallback is not None and self._allow_python_mismatch:
            logger.warning(
                "Sandbox guest Python does not match host %d.%d; picked %r",
                _HOST_VERSION[0],
                _HOST_VERSION[1],
                fallback,
            )
            return fallback
        detail = ", ".join(found) or "no Python interpreter found"
        expected = f"{_HOST_VERSION[0]}.{_HOST_VERSION[1]}"
        raise SandboxError(
            f"Sandbox guest needs Python {expected} to match the host; found "
            f"{detail}. Use an image with Python {expected}, install it in "
            "setup=..., or pass allow_python_mismatch=True."
        )

    def _requirements(self: Any) -> list[str]:
        """Core and inferred-extra requirements for the host package."""
        try:
            declared = distribution_requires("dspy-agent-tools") or []
        except PackageNotFoundError:  # pragma: no cover - installed package
            return []
        selected: list[str] = []
        for raw in declared:
            base, _, marker = raw.partition(";")
            extra = _EXTRA_MARKER.search(marker)
            if extra is None or extra.group(1) in self._extras:
                selected.append(_pin_requirement(base))
        return selected

    async def _pip_install(self: Any, handle: Any, packages: Sequence[str]) -> None:
        """Install packages with the resolved guest interpreter.

        All-exact pins are probed first so a guest that already has them (for
        example a restored snapshot or a prebuilt image) skips pip entirely.
        """
        pinned: list[str] = []
        for package in packages:
            pin = _exact_pin(package)
            if pin is None:
                break
            pinned.append(f"{pin[0]}=={pin[1]}")
        else:
            if pinned:
                probe = await handle.exec(
                    self._python,
                    ["-c", _SATISFIED_PACKAGES, *pinned],
                    cwd=self._workspace,
                    timeout=self._setup_timeout,
                )
                if probe.exit_code == 0:
                    return
        argv = [
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            *packages,
        ]
        output = await handle.exec(
            self._python, argv, cwd=self._workspace, timeout=self._setup_timeout
        )
        combined = output.stdout_text + output.stderr_text
        if output.exit_code != 0 and "No module named pip" in combined:
            bootstrapped = await handle.exec(
                self._python,
                ["-m", "ensurepip", "--upgrade"],
                cwd=self._workspace,
                timeout=self._setup_timeout,
            )
            if bootstrapped.exit_code == 0:
                output = await handle.exec(
                    self._python,
                    argv,
                    cwd=self._workspace,
                    timeout=self._setup_timeout,
                )
                combined = output.stdout_text + output.stderr_text
        if output.exit_code != 0:
            raise SandboxError(
                "Installing guest packages failed with exit code "
                f"{output.exit_code}:\n{combined.strip()}"
            )
