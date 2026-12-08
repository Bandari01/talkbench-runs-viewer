#!/usr/bin/env python3
"""Pull secrets from AWS SSM Parameter Store / Secrets Manager into the files each service already reads.

Nothing secret is kept in git: every component keeps reading its own .env (viewer, talk-bench,
talk-bench-talkdesk, ai-agent-system) or key file, and this script (re)writes only the keys / files
named in a map file. Run it at boot (talkbench-secrets.service) and after rotating a secret. It uses
the `aws` CLI with the instance profile's credentials, so the EC2 role needs ssm:GetParametersByPath /
ssm:GetParameter (+ kms:Decrypt for SecureString) and secretsmanager:GetSecretValue on exactly these
names — nothing else.

Map file (default /etc/talkbench/secrets.map; see secrets.map.example), one mapping per line:

    <source>  <target file>  <kind>

  source  ssm:/path/          every parameter under the path (recursive); the last name segment is the key
          ssm:/path/name      one parameter
          sm:<secret-id>      a Secrets Manager secret whose SecretString is a JSON object {KEY: value}
                              (kind env), or any string (kind file)
  kind    env   merge KEY=value lines into the target .env: replace the keys it already has, append the
                rest, keep every other line and comment as it is
          file  write the value as the whole file (a PEM key, an OAuth client JSON)

Targets are written atomically with mode 0600. `--dry-run` prints which keys/files would change, never values.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_VALUE_RE = re.compile(r"^[A-Za-z0-9_./:@%+,=-]*$")


def aws(*args: str) -> str:
    proc = subprocess.run(["aws", *args, "--output", "json"], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise SystemExit(f"aws {' '.join(args[:2])} failed: {proc.stderr.strip()[-500:]}")
    return proc.stdout


def fetch(source: str, kind: str) -> dict[str, str] | str:
    if source.startswith("ssm:"):
        name = source[4:]
        if name.endswith("/"):
            params = json.loads(aws("ssm", "get-parameters-by-path", "--path", name,
                                    "--recursive", "--with-decryption"))["Parameters"]
            return {p["Name"].rsplit("/", 1)[1]: p["Value"] for p in params}
        value = json.loads(aws("ssm", "get-parameter", "--name", name, "--with-decryption"))["Parameter"]["Value"]
        return value if kind == "file" else {name.rsplit("/", 1)[1]: value}
    if source.startswith("sm:"):
        secret = json.loads(aws("secretsmanager", "get-secret-value", "--secret-id", source[3:]))["SecretString"]
        if kind == "file":
            return secret
        data = json.loads(secret)
        if not isinstance(data, dict):
            raise SystemExit(f"{source}: SecretString must be a JSON object for kind env")
        return {str(k): str(v) for k, v in data.items()}
    raise SystemExit(f"unknown source {source!r} (use ssm:... or sm:...)")


def env_value(value: str) -> str:
    """A value python-dotenv, docker compose and Quarkus all read back unchanged."""
    if _SAFE_VALUE_RE.match(value):
        return value
    if "'" not in value and "\n" not in value:
        return f"'{value}'"
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def merge_env(text: str, values: dict[str, str]) -> tuple[str, list[str]]:
    lines, done, changed = text.splitlines(), set(), []
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if m and m.group(1) in values and m.group(1) not in done:
            new = f"{m.group(1)}={env_value(values[m.group(1)])}"
            if new != line:
                lines[i] = new
                changed.append(m.group(1))
            done.add(m.group(1))
    added = [k for k in values if k not in done]
    if added:
        lines += ["", "# --- from AWS (deploy/sync_secrets.py) ---"] + [f"{k}={env_value(values[k])}" for k in added]
        changed += added
    return "\n".join(lines) + "\n", changed


def write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--map", type=Path, default=Path(os.environ.get("TALKBENCH_SECRETS_MAP", "/etc/talkbench/secrets.map")))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for n, raw in enumerate(a.map.read_text().splitlines(), 1):
        parts = shlex.split(raw, comments=True)
        if not parts:
            continue
        if len(parts) != 3 or parts[2] not in ("env", "file"):
            raise SystemExit(f"{a.map}:{n}: expected '<source> <target> env|file'")
        source, target, kind = parts[0], Path(parts[1]).expanduser(), parts[2]
        data = fetch(source, kind)
        if kind == "file":
            old = target.read_text() if target.is_file() else None
            if old != data:
                print(f"{target}: {'would write' if a.dry_run else 'written'} (from {source})")
                if not a.dry_run:
                    write_private(target, data)
            continue
        bad = [k for k in data if not _KEY_RE.match(k)]
        if bad:
            raise SystemExit(f"{source}: not usable as env keys: {bad}")
        old = target.read_text() if target.is_file() else ""
        new, changed = merge_env(old, data)
        if changed:
            print(f"{target}: {'would set' if a.dry_run else 'set'} {', '.join(sorted(changed))} (from {source})")
            if not a.dry_run:
                write_private(target, new)
        elif target.is_file() and not a.dry_run:
            target.chmod(0o600)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        sys.exit(str(e))
