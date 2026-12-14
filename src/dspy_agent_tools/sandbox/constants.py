"""Constants shared by the sandbox wrapper."""

from __future__ import annotations

import re
import sys

_HOST_VERSION = sys.version_info[:2]
_DEFAULT_IMAGE = (
    f"mirror.gcr.io/library/python:{_HOST_VERSION[0]}.{_HOST_VERSION[1]}-slim"
)
_DEFAULT_WORKSPACE = "/workspace"
_DEFAULT_PYTHON = "auto"
_DEFAULT_SETUP_TIMEOUT = 600.0
_WORKER_READY_TIMEOUT = 30.0
_EXTRA_MODULES = (
    ("dspy_agent_tools.mcp", "mcp"),
    ("dspy_agent_tools.browser", "browser"),
    ("dspy_agent_tools.durable", "dbos"),
)
_FAMILY_MODULES = (
    ("dspy_agent_tools.bash", "bash"),
    ("dspy_agent_tools.browser", "browser"),
)
# Package-manager specific system packages per tool family.
_SYSTEM_PACKAGES = {
    "bash": {
        "apt": (
            "bash",
            "ca-certificates",
            "coreutils",
            "curl",
            "fd-find",
            "findutils",
            "grep",
            "ripgrep",
        ),
        "apk": (
            "bash",
            "ca-certificates",
            "coreutils",
            "curl",
            "fd",
            "findutils",
            "grep",
            "ripgrep",
        ),
        "rpm": (
            "bash",
            "ca-certificates",
            "coreutils",
            "curl",
            "fd-find",
            "findutils",
            "grep",
            "ripgrep",
        ),
    },
    "browser": {
        "apt": ("chromium", "ffmpeg", "fonts-liberation"),
        "apk": ("chromium", "ffmpeg", "font-liberation"),
        "rpm": ("chromium", "ffmpeg", "liberation-fonts"),
    },
}
_BROWSER_LINK = r"""
set -e
if [ -x /usr/bin/google-chrome ] || [ -x /usr/bin/google-chrome-stable ]; then
  exit 0
fi
for name in chromium chromium-browser google-chrome-stable google-chrome; do
  p=$(command -v "$name" 2>/dev/null) || continue
  case "$p" in *snap*) continue;; esac
  "$p" --version >/dev/null 2>&1 || continue
  ln -sf "$p" /usr/bin/google-chrome
  exit 0
done
exit 1
"""
_PLAYWRIGHT_LINK = r"""
set -e
chrome=$(find /root/.cache/ms-playwright /home -path '*/chrome-linux/chrome' -type f 2>/dev/null | head -n 1)
[ -n "$chrome" ] || exit 1
ln -sf "$chrome" /usr/bin/google-chrome
"""
_SATISFIED_PACKAGES = r"""
import importlib.metadata as metadata
import sys

for spec in sys.argv[1:]:
    name, separator, version = spec.partition("==")
    if not separator or not name or not version:
        raise SystemExit(1)
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        raise SystemExit(1)
    if installed != version:
        raise SystemExit(1)
"""
_VERSION_PROBE = "import sys; print('%d.%d' % sys.version_info[:2])"
_NETWORK_ISOLATION_PROBE = r"""
import fcntl
import os
import socket
import struct
import sys

if not sys.platform.startswith("linux") or not hasattr(os, "unshare"):
    raise SystemExit("network isolation requires Linux and os.unshare")
os.unshare(os.CLONE_NEWNET)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
request = struct.pack("16sH", b"lo", 0)
flags = struct.unpack("16sH", fcntl.ioctl(sock, 0x8913, request))[1]
fcntl.ioctl(sock, 0x8914, struct.pack("16sH", b"lo", flags | 0x1))
sock.close()
"""
_EXTRA_MARKER = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
