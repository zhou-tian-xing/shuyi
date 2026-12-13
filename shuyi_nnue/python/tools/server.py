#!/usr/bin/env python3
"""SSH helper for the training server (read-only unless asked to write).

The server needs a password, so this uses paramiko rather than the repository's
key-based `training/remote.py`.  Nothing here touches remote state: it runs
commands and downloads files.

    python shuyi_nnue/python/tools/server.py run "nvidia-smi; nproc"
    python shuyi_nnue/python/tools/server.py pull /root/runs/x /local/path
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import paramiko

HOST = os.environ.get("SHUYI_SERVER_HOST", "223.109.239.11")
PORT = int(os.environ.get("SHUYI_SERVER_PORT", "26116"))
USER = os.environ.get("SHUYI_SERVER_USER", "root")
PASSWORD = os.environ.get("SHUYI_SERVER_PASSWORD", "eoth9Uqu")


def connect(attempts: int = 4) -> paramiko.SSHClient:
    """Open a session, retrying the banner race the server sometimes loses.

    Back-to-back pulls occasionally fail with "Error reading SSH protocol
    banner"; the same command works a few seconds later, so this is a transient
    accept-side hiccup rather than a credential problem.
    """
    last: Exception | None = None
    for attempt in range(attempts):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30,
                           banner_timeout=30, auth_timeout=30)
            return client
        except paramiko.SSHException as error:
            last = error
            client.close()
            print(f"  connect attempt {attempt + 1}/{attempts} failed: {error}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise SystemExit(f"could not reach {HOST}:{PORT}: {last}")


def run(client: paramiko.SSHClient, command: str, timeout: int = 600) -> tuple[int, str]:
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    code = stdout.channel.recv_exit_status()
    return code, out + (("\n[stderr]\n" + err) if err.strip() else "")


def sftp_pull(client: paramiko.SSHClient, remote: str, local: Path, resume: bool = True) -> None:
    sftp = client.open_sftp()
    size = sftp.stat(remote).st_size
    local.parent.mkdir(parents=True, exist_ok=True)
    have = local.stat().st_size if (resume and local.exists()) else 0
    if have == size:
        print(f"  {local.name}: complete ({size / 1e6:.1f} MB)")
        sftp.close()
        return
    if have > size:
        have = 0
    started = time.time()
    with sftp.open(remote, "rb") as src, open(local, "ab" if have else "wb") as dst:
        if have:
            src.seek(have)
            dst.truncate(have)
        chunk = 1 << 20
        done = have
        while True:
            data = src.read(chunk)
            if not data:
                break
            dst.write(data)
            done += len(data)
            if done % (64 << 20) < chunk:
                rate = done / max(1e-6, time.time() - started) / 1e6
                print(f"  {local.name}: {done / 1e6:.0f}/{size / 1e6:.0f} MB ({rate:.1f} MB/s)",
                      flush=True)
    sftp.close()
    print(f"  {local.name}: done ({size / 1e6:.1f} MB)")


def pull_compressed(client: paramiko.SSHClient, remote: str, local: Path,
                    level: int = 1) -> None:
    """Stream `zstd -c` of a remote file through the SSH channel into `local`.

    Shards are sparse by nature -- a 729-float policy vector is almost all zeros
    -- so they compress by 30x or more, which turns a slow link into a fast one.
    """
    local.parent.mkdir(parents=True, exist_ok=True)
    command = f"zstd -{level} -T1 -c {remote}"
    stdin, stdout, stderr = client.exec_command(command, timeout=None)
    size = None
    try:
        size = client.open_sftp().stat(remote).st_size
    except IOError:
        pass
    started = time.time()
    done = 0
    with open(local, "wb") as dst:
        while True:
            chunk = stdout.read(1 << 20)
            if not chunk:
                break
            dst.write(chunk)
            done += len(chunk)
            if size and done % (32 << 20) < (1 << 20):
                rate = done / max(1e-6, time.time() - started) / 1e6
                print(f"  {local.name}: {done / 1e6:.0f} MB compressed "
                      f"({rate:.1f} MB/s)", flush=True)
    code = stdout.channel.recv_exit_status()
    if code != 0:
        print(stderr.read().decode("utf-8", "replace"))
        raise SystemExit(f"zstd failed on {remote} (exit {code})")
    print(f"  {local.name}: {done / 1e6:.1f} MB compressed in "
          f"{time.time() - started:.0f}s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "pull", "pullz", "ls"))
    parser.add_argument("args", nargs="+")
    args = parser.parse_args()
    client = connect()
    try:
        if args.action == "run":
            code, out = run(client, " ".join(args.args))
            print(out)
            return code
        if args.action == "ls":
            code, out = run(client, "ls -la " + " ".join(args.args))
            print(out)
            return code
        if args.action == "pull":
            remote, local = args.args[0], Path(args.args[1])
            sftp_pull(client, remote, local)
            return 0
        if args.action == "pullz":
            remote, local = args.args[0], Path(args.args[1])
            pull_compressed(client, remote, local)
            return 0
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
