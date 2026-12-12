#!/usr/bin/env python3
"""SSH helper for the Shuyi training server.

  python training/ssh.py run "cmd"        # run a shell command, stream output
  python training/ssh.py runf script.sh   # run local script content
  python training/ssh.py put local remote [local remote ...]
  python training/ssh.py get remote local
"""
import codecs
import os
import sys
import time
from pathlib import Path

import paramiko

# Credentials come from the environment, never from this file: the box and its
# password change every session, and a password in the repository outlives both.
def connection_settings():
    config = Path.home() / ".shuyi_env"
    values = {}
    if config.is_file():
        for line in config.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and key.strip().startswith("SHUYI_"):
                values[key.strip()] = value.strip().strip("'\"")
    values.update({key: value for key, value in os.environ.items() if key.startswith("SHUYI_")})
    if not values.get("SHUYI_HOST") or not values.get("SHUYI_PASS"):
        raise SystemExit("set SHUYI_HOST and SHUYI_PASS in the environment or ~/.shuyi_env")
    return (values["SHUYI_HOST"], int(values.get("SHUYI_PORT", "22")),
            values.get("SHUYI_USER", "root"), values["SHUYI_PASS"])

LDPATH = ":".join(
    "/home/vipuser/miniconda3/lib/python3.12/site-packages/nvidia/" + p + "/lib"
    for p in ("cuda_cupti", "cuda_nvrtc", "cuda_runtime", "cublas", "cudnn", "cufft", "curand", "cusparse", "cusolver", "nvtx", "nvjitlink")
)


def connect(attempts=6):
    hostname, port, username, password = connection_settings()
    last = None
    for i in range(attempts):
        try:
            cli = paramiko.SSHClient()
            cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            cli.connect(hostname, port=port, username=username, password=password, timeout=20,
                        banner_timeout=30, auth_timeout=30)
            return cli
        except Exception as exc:  # noqa: BLE001 - retry transient banner failures
            cli.close()
            last = exc
            time.sleep(2 + 2 * i)
    raise last


def run(cmd, *, attempts=6, timeout=None, pty=True):
    with connect(attempts=attempts) as cli:
        with cli.get_transport().open_session() as chan:
            chan.settimeout(timeout)
            if pty:
                chan.get_pty()
            else:
                chan.set_combine_stderr(True)
            chan.exec_command(cmd)
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            while data := chan.recv(65536):
                sys.stdout.write(decoder.decode(data))
                sys.stdout.flush()
            sys.stdout.write(decoder.decode(b"", final=True))
            return chan.recv_exit_status()


TEXT_SUFFIXES = (".sh", ".py", ".md", ".txt", ".csv", ".ini", ".cmake")


def put(pairs):
    cli = connect()
    sftp = cli.open_sftp()
    for i in range(0, len(pairs), 2):
        local, remote = pairs[i], pairs[i + 1]
        d = os.path.dirname(remote)
        if d:
            try:
                sftp.stat(d)
            except OSError:
                run("mkdir -p " + d)
                sftp = cli.open_sftp()
        if remote.endswith(TEXT_SUFFIXES):
            # A Windows working copy is CRLF, and a CRLF shell script dies on the
            # Linux box with "set: pipefail: invalid option name" -- a failure that
            # looks like a code bug.  Text files go up as LF, always.
            data = open(local, "rb").read().replace(b"\r\n", b"\n")
            with sftp.open(remote, "wb") as handle:
                handle.write(data)
        else:
            sftp.put(local, remote)
        print(f"put {local} -> {remote}")
    sftp.close()
    cli.close()


def get(pairs):
    cli = connect()
    sftp = cli.open_sftp()
    for i in range(0, len(pairs), 2):
        remote, local = pairs[i], pairs[i + 1]
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        sftp.get(remote, local)
        print(f"get {remote} -> {local}")
    sftp.close()
    cli.close()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    mode = sys.argv[1]
    if mode == "run":
        return run("export LD_LIBRARY_PATH=" + LDPATH + "; " + sys.argv[2])
    if mode == "runf":
        return run("export LD_LIBRARY_PATH=" + LDPATH + "; " + open(sys.argv[2], encoding="utf-8").read())
    if mode == "put":
        put(sys.argv[2:])
        return 0
    if mode == "get":
        get(sys.argv[2:])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
