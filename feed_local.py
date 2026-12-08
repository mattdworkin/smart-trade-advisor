#!/usr/bin/env python3
"""Feed the day's local stock-screen results into PreRun's Neon database.

Pipeline (run AFTER ~/workspace/stock-screener/screen.py completes):
  1. Find the newest run in the screener results dir (by summary as_of).
  2. Stage it into ~/workspace/prerun/seed-data/: summary + pass CSV copied
     as-is; the full CSV is trimmed to tracked tickers only (the union of
     every *_pass.csv in seed-data, including today's) because app/seed.py
     only ever reads rows for tracked tickers.
  3. Reseed Neon by running app.initdb (defaults to --force) with
     DATABASE_URL read from ~/workspace/prerun/.env.local.
  4. Verify: the newest screen_runs row in Neon matches the staged run
     (date, universe, passed count) and the passing set matches the pass CSV.

Network note: this VM reaches the internet through an HTTP egress proxy
with fake-IP DNS, so raw Postgres TCP cannot connect directly. When a
proxy is present in the environment, this script opens a local CONNECT
tunnel to the Neon host and rewrites DATABASE_URL to point at the tunnel
(keeping the real host as the TLS SNI name via the `host` conninfo param).

Prints one FEED_OK / FEED_FAIL line. Exit code 0 on success, 1 on failure.
Never prints DATABASE_URL or proxy credentials.
"""

import base64
import csv
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

PRERUN = Path.home() / "workspace" / "prerun"
RESULTS = Path.home() / "workspace" / "stock-screener" / "results"
SEED_DATA = PRERUN / "seed-data"
ENV_FILE = PRERUN / ".env.local"
VENV_PY = PRERUN / ".venv" / "bin" / "python"


def fail(msg: str) -> "SystemExit":
    print(f"FEED_FAIL {msg}")
    return SystemExit(1)


def load_env() -> dict:
    if not ENV_FILE.exists():
        raise fail(f"missing {ENV_FILE}")
    env = dict(os.environ)
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    if not env.get("DATABASE_URL"):
        raise fail("DATABASE_URL not set in .env.local")
    return env


# --------------------------------------------------------------------------
# CONNECT tunnel through the HTTP egress proxy (only when a proxy is set)
# --------------------------------------------------------------------------

class Tunnel:
    def __init__(self, target_host: str, target_port: int, proxy_url: str):
        p = urlparse(proxy_url)
        self.proxy_host = p.hostname
        self.proxy_port = p.port or 3128
        auth = ""
        if p.username:
            raw = f"{p.username}:{p.password or ''}".encode()
            auth = "Proxy-Authorization: Basic " + base64.b64encode(raw).decode() + "\r\n"
        self.target = (target_host, target_port)
        self.auth = auth
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(16)
        self.port = self.listener.getsockname()[1]
        self._stop = False
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self._stop = True
        try:
            self.listener.close()
        except OSError:
            pass

    def _accept_loop(self):
        while not self._stop:
            try:
                self.listener.settimeout(0.5)
                client, _ = self.listener.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle, args=(client,), daemon=True).start()

    def _handle(self, client: socket.socket):
        try:
            upstream = socket.create_connection((self.proxy_host, self.proxy_port), timeout=30)
            host, port = self.target
            req = (f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                   f"{self.auth}\r\n").encode()
            upstream.sendall(req)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = upstream.recv(4096)
                if not chunk:
                    raise OSError("proxy closed during CONNECT")
                buf += chunk
            status = buf.split(b"\r\n", 1)[0].decode("latin-1")
            if " 200" not in status:
                raise OSError(f"proxy CONNECT refused: {status}")
            rest = buf.split(b"\r\n\r\n", 1)[1]
            if rest:
                client.sendall(rest)
            self._relay(client, upstream)
        except OSError:
            pass
        finally:
            for s in (client,):
                try:
                    s.close()
                except OSError:
                    pass

    @staticmethod
    def _relay(a: socket.socket, b: socket.socket):
        a.setblocking(False)
        b.setblocking(False)
        socks = [a, b]
        peer = {a: b, b: a}
        try:
            while True:
                readable, _, exceptional = select.select(socks, [], socks, 60)
                if exceptional or not readable:
                    break
                done = False
                for s in readable:
                    try:
                        data = s.recv(65536)
                    except OSError:
                        data = b""
                    if not data:
                        done = True
                        break
                    try:
                        peer[s].sendall(data)
                    except OSError:
                        done = True
                        break
                if done:
                    break
        finally:
            for s in socks:
                try:
                    s.close()
                except OSError:
                    pass


def tunneled_database_url(env: dict):
    """Yield (env_with_effective_DATABASE_URL, tunnel_or_None)."""
    url = env["DATABASE_URL"]
    proxy = env.get("https_proxy") or env.get("HTTPS_PROXY") or env.get("http_proxy")
    if not proxy:
        yield env, None
        return
    u = urlparse(url)
    target_host = u.hostname
    target_port = u.port or 5432
    tunnel = Tunnel(target_host, target_port, proxy).start()
    query = dict(parse_qsl(u.query))
    query.pop("channel_binding", None)
    query["host"] = target_host          # TLS SNI / cert name stays the Neon host
    query["hostaddr"] = "127.0.0.1"      # TCP target is the local tunnel
    netloc = ""
    if u.username:
        netloc = u.username
        if u.password:
            netloc += f":{u.password}"
        netloc += "@"
    netloc += f"127.0.0.1:{tunnel.port}"
    new_url = urlunparse((u.scheme, netloc, u.path, "", urlencode(query), ""))
    new_env = dict(env)
    new_env["DATABASE_URL"] = new_url
    try:
        yield new_env, tunnel
    finally:
        tunnel.close()


# --------------------------------------------------------------------------
# Feed steps
# --------------------------------------------------------------------------

def newest_run() -> str:
    summaries = sorted(RESULTS.glob("screen_*_summary.json"))
    if not summaries:
        raise fail(f"no screen summaries in {RESULTS}")
    return json.loads(summaries[-1].read_text())["as_of"]


def stage(run_date: str) -> dict:
    summary_src = RESULTS / f"screen_{run_date}_summary.json"
    pass_src = RESULTS / f"screen_{run_date}_pass.csv"
    full_src = RESULTS / f"screen_{run_date}.csv"
    for p in (summary_src, pass_src, full_src):
        if not p.exists():
            raise fail(f"missing screener output {p.name}")
    summary = json.loads(summary_src.read_text())
    if summary.get("as_of") != run_date:
        raise fail(f"summary as_of {summary.get('as_of')} != {run_date}")

    SEED_DATA.mkdir(exist_ok=True)
    shutil.copyfile(summary_src, SEED_DATA / summary_src.name)
    shutil.copyfile(pass_src, SEED_DATA / pass_src.name)

    tracked = set()
    for f in SEED_DATA.glob("screen_*_pass.csv"):
        for r in csv.DictReader(open(f)):
            tracked.add(r["ticker"])
    # Names to Review watchlist rows must survive the trim too, so the
    # seed can evaluate the pad against the latest run.
    sys.path.insert(0, str(PRERUN))
    from app.config import NAMES_TO_REVIEW
    tracked |= set(NAMES_TO_REVIEW)

    rows = list(csv.DictReader(open(full_src)))
    kept = [r for r in rows if r["ticker"] in tracked]
    with open(SEED_DATA / full_src.name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(kept)
    print(f"staged {run_date}: {len(kept)} tracked rows of {len(rows)}")
    return summary


def reseed(env: dict) -> None:
    r = subprocess.run(
        [str(VENV_PY), "-m", "app.initdb", "--results-dir", "seed-data"],
        cwd=PRERUN, env=env, capture_output=True, text=True, timeout=900,
    )
    tail = (r.stdout + r.stderr).strip().splitlines()
    for line in tail[-4:]:
        print("initdb:", line)
    if r.returncode != 0:
        raise fail(f"initdb exited {r.returncode}")


def verify(env: dict, run_date: str, summary: dict) -> None:
    code = (
        "import json, os\n"
        "from sqlalchemy import create_engine, text\n"
        "e = create_engine(os.environ['DATABASE_URL'])\n"
        "with e.connect() as c:\n"
        "    row = c.execute(text('SELECT run_date, universe_count, passed_count "
        "FROM screen_runs ORDER BY run_date DESC LIMIT 1')).fetchone()\n"
        "    passing = sorted(r[0] for r in c.execute(text("
        "\"SELECT ticker FROM ledger_entries WHERE status='passing'\")))\n"
        "print(json.dumps({'run_date': str(row[0]), 'universe': row[1], "
        "'passed': row[2], 'passing': passing}))\n"
    )
    r = subprocess.run([str(VENV_PY), "-c", code], env=env,
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise fail(f"verify query failed: {r.stderr.strip()[-200:]}")
    got = json.loads(r.stdout.strip())
    want_passing = sorted(
        r["ticker"] for r in csv.DictReader(open(SEED_DATA / f"screen_{run_date}_pass.csv"))
    )
    problems = []
    if got["run_date"] != run_date:
        problems.append(f"db run_date {got['run_date']} != {run_date}")
    if got["universe"] != summary.get("universe"):
        problems.append(f"db universe {got['universe']} != {summary.get('universe')}")
    if got["passed"] != summary.get("passed"):
        problems.append(f"db passed {got['passed']} != {summary.get('passed')}")
    if got["passing"] != want_passing:
        problems.append(f"db passing {got['passing']} != {want_passing}")
    if problems:
        raise fail("; ".join(problems))
    print(f"FEED_OK {run_date} universe={got['universe']} "
          f"passed={got['passed']} passing={','.join(got['passing'])}")


def main() -> int:
    env = load_env()
    run_date = sys.argv[1] if len(sys.argv) > 1 else newest_run()
    summary = stage(run_date)
    gen = tunneled_database_url(env)
    eff_env, _tunnel = next(gen)
    try:
        reseed(eff_env)
        verify(eff_env, run_date, summary)
    finally:
        try:
            next(gen)
        except StopIteration:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
