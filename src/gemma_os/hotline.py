"""Crash-safe outbound Red Phone queue. A lost send receipt never authorizes a replay."""
import os
import sqlite3
import time
from contextlib import closing, contextmanager

from .gates import StorageBoundaryGate


class DeliveryJournal:
    def __init__(self, cfg):
        self.cfg = cfg
        self.path = os.path.join(cfg.data_dir, "red_phone_dispatch.sqlite3")

    @contextmanager
    def connect(self):
        StorageBoundaryGate(self.cfg).assert_allowed_storage_path(self.path, "record Red Phone request")
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE IF NOT EXISTS dispatch (call_id TEXT PRIMARY KEY, caller TEXT, "
                       "target TEXT, fingerprint TEXT, wire_message TEXT, pane TEXT, state TEXT, "
                       "watch INTEGER, updated REAL)")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS active_call ON dispatch(caller,target,fingerprint) "
                       "WHERE state IN ('QUEUED','SENDING','UNCERTAIN','WAITING')")
            yield db

    def reserve(self, cid, caller, target, fingerprint, wire, pane, queued, watch):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT * FROM dispatch WHERE caller=? AND target=? AND fingerprint=? "
                               "AND state IN ('QUEUED','SENDING','UNCERTAIN','WAITING')",
                               (caller, target, fingerprint)).fetchone()
            if prior:
                return dict(prior)
            db.execute("INSERT INTO dispatch VALUES(?,?,?,?,?,?,?,?,?)",
                       (cid, caller, target, fingerprint, wire, pane, "QUEUED" if queued else "SENDING",
                        int(watch), time.time()))
            db.execute("DELETE FROM dispatch WHERE state='CLOSED' AND updated<?", (time.time() - 86400,))
            return None

    def claim(self, cid, pane):
        with self.connect() as db:
            return db.execute("UPDATE dispatch SET state='SENDING',pane=?,updated=? WHERE call_id=? "
                              "AND state='QUEUED'", (pane, time.time(), cid)).rowcount == 1

    def finish(self, cid, state):
        with self.connect() as db:
            db.execute("UPDATE dispatch SET state=?,updated=? WHERE call_id=? AND state!='CLOSED'",
                       (state, time.time(), cid))

    def pending(self):
        if not os.path.exists(self.path):
            return []
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM dispatch WHERE state!='CLOSED' ORDER BY updated")]
