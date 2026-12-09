"""SSH helper without a host allowlist, for hosts outside the four-node reproduction fleet.

Same credential discipline as fleet.py: the password comes from MUSA_LAB_PASSWORD and is never
printed or written. Used to reach the machines the R74 work ran on (10.121.32.4, 10.121.33.91,
10.121.33.81) and to look for the project tree.

    python sshx.py run <host> <command>
    python sshx.py put <host> <local> <remote>
    python sshx.py get <host> <remote> <local>
"""
import os
import sys
import time

import paramiko

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

USER = os.environ.get("FLEET_SSH_USER", "mccxadmin")


def client_for(host: str) -> paramiko.SSHClient:
    password = os.environ.get("MUSA_LAB_PASSWORD")
    if not password:
        raise SystemExit("MUSA_LAB_PASSWORD environment variable is not set")
    last = None
    for attempt in range(1, 5):
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            cli.connect(host, username=USER, password=password, timeout=25,
                        allow_agent=False, look_for_keys=False)
            return cli
        except (paramiko.SSHException, OSError) as exc:
            last = exc
            cli.close()
            time.sleep(2 * attempt)
    raise SystemExit(f"{host}: SSH failed after retries: {type(last).__name__}: {last}")


def run(host: str, command: str, timeout: int = 3600) -> int:
    cli = client_for(host)
    try:
        _in, out, err = cli.exec_command(command, timeout=timeout, get_pty=True)
        text = out.read().decode("utf-8", "replace")
        errt = err.read().decode("utf-8", "replace")
        if text:
            sys.stdout.write(text)
        if errt:
            sys.stderr.write(errt)
        return out.channel.recv_exit_status()
    finally:
        cli.close()


def put(host: str, local: str, remote: str) -> int:
    cli = client_for(host)
    try:
        sftp = cli.open_sftp()
        sftp.put(local, remote)
        sftp.close()
        print(f"put {local} -> {host}:{remote}")
        return 0
    finally:
        cli.close()


def get(host: str, remote: str, local: str) -> int:
    cli = client_for(host)
    try:
        sftp = cli.open_sftp()
        sftp.get(remote, local)
        sftp.close()
        print(f"get {host}:{remote} -> {local}")
        return 0
    finally:
        cli.close()


def main(argv):
    if len(argv) < 4:
        raise SystemExit(__doc__)
    action, host = argv[1], argv[2]
    if action == "run":
        return run(host, " ".join(argv[3:]))
    if action == "put" and len(argv) >= 5:
        return put(host, argv[3], argv[4])
    if action == "get" and len(argv) >= 5:
        return get(host, argv[3], argv[4])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
