"""Run the private cloud wrapper with longer Paramiko handshake timeouts.

This adapter does not read, copy, or print credentials.  It only patches the
in-memory SSHClient.connect call before executing the existing private wrapper.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import paramiko


PRIVATE_WRAPPER = Path(r"F:\AI\fire_project\tmp\cloud\cloud.py")
_original_connect = paramiko.SSHClient.connect


def _connect_with_long_timeouts(self, *args, **kwargs):
    kwargs["timeout"] = max(float(kwargs.get("timeout") or 0), 60.0)
    kwargs["banner_timeout"] = max(float(kwargs.get("banner_timeout") or 0), 60.0)
    kwargs["auth_timeout"] = max(float(kwargs.get("auth_timeout") or 0), 60.0)
    return _original_connect(self, *args, **kwargs)


paramiko.SSHClient.connect = _connect_with_long_timeouts
sys.argv = [str(PRIVATE_WRAPPER), *sys.argv[1:]]
runpy.run_path(str(PRIVATE_WRAPPER), run_name="__main__")
