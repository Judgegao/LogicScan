"""Generate the functional summary and BSL for the call chains in LogicScan's call-chain DB.

Each distinct call chain (functions.source_hash) gets one LLM run; results go to the `descriptions` table of the same
DB, keyed by source_hash (join functions on source_hash to get a function's description). Re-running skips hashes that
already have a row; failed requests leave no row, so they are retried on the next run. The model and endpoint come
from LOGICSCAN_DESCRIBE_* in .env.

  .venv/bin/python LogicMiner/describe_call_chains.py --contracts 100
  .venv/bin/python LogicMiner/describe_call_chains.py --until 08:50   # stop starting new requests at 08:50 local time
"""
import argparse
import logging
import random
import signal
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from datetime import time as clock
from pathlib import Path

from describe import describe_function, logger

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS descriptions (
    source_hash TEXT PRIMARY KEY,    -- functions.source_hash: one row per distinct call chain
    function_name TEXT,
    description TEXT NOT NULL,
    dsl TEXT,                        -- NULL: BSL still failed to parse after the repair rounds
    created_at TEXT
);
-- Every function row with its call chain's description (rows sharing a source_hash share one description)
CREATE VIEW IF NOT EXISTS function_descriptions AS
SELECT f.id, f.address, f.function_name, f.signature, f.source_hash, d.description, d.dsl
FROM functions f JOIN descriptions d USING (source_hash);
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data/sourcify_call_chains.db")
    parser.add_argument("--contracts", type=int, help="only the functions of N randomly chosen contracts")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--until", type=clock.fromisoformat, help="HH:MM local time: no new requests after it")
    args = parser.parse_args()
    # `kill <pid>` stops like Ctrl+C (a nohup'd background job ignores SIGINT)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    until = None
    if args.until:
        until = datetime.combine(date.today(), args.until)
        if until <= datetime.now():
            until += timedelta(days=1)
        print(f"stopping new requests at {until:%Y-%m-%d %H:%M}", flush=True)
    log_file = REPO_ROOT / "log" / f"describe_call_chains_{datetime.now():%Y%m%d_%H%M%S}.log"
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)  # per-request usage lines go to the log file only
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler(log_file, encoding="utf-8"), console])

    conn = sqlite3.connect(args.db, check_same_thread=False)
    conn.executescript(SCHEMA)
    addresses = None
    if args.contracts:
        all_addresses = [a for (a,) in conn.execute("SELECT address FROM contracts ORDER BY address")]
        addresses = random.Random(0).sample(all_addresses, args.contracts)
    # One representative row per distinct call chain; its code is read when the request starts (all of it is ~1 GB)
    query = ("SELECT source_hash, MIN(id) FROM functions "
             "WHERE source_hash NOT IN (SELECT source_hash FROM descriptions)")
    if addresses:
        query += f" AND address IN ({','.join('?' * len(addresses))})"
    pending = dict(conn.execute(query + " GROUP BY source_hash", addresses or []))
    print(f"call chains to describe: {len(pending)}", flush=True)

    lock = threading.Lock()

    def work(source_hash, row_id):
        if until and datetime.now() >= until:
            return "stopped"
        with lock:
            name, code = conn.execute("SELECT function_name, call_chain FROM functions WHERE id = ?", (row_id,)).fetchone()
        description, dsl = describe_function(name, code)
        with lock, conn:
            conn.execute("INSERT OR REPLACE INTO descriptions VALUES (?,?,?,?,?)",
                         (source_hash, name, description, dsl,
                          datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return "ok" if dsl is not None else "invalid_bsl"

    counts = {"ok": 0, "invalid_bsl": 0, "error": 0, "stopped": 0}
    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(work, h, row_id): h for h, row_id in pending.items()}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    counts[future.result()] += 1
                except Exception as exc:  # no row written, so a re-run retries it
                    counts["error"] += 1
                    logger.error(f"{futures[future]}: {exc}")
                if (i % 1000 == 0 and not counts["stopped"]) or i == len(futures):
                    print(f"{datetime.now():%H:%M:%S} {i}/{len(futures)} {counts} {time.time() - start:.0f}s", flush=True)
        except KeyboardInterrupt:  # Ctrl+C: save the requests in flight, drop the queued ones
            pool.shutdown(cancel_futures=True)
            raise


if __name__ == "__main__":
    main()
