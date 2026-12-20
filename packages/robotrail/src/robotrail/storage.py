"""Local run snapshots. Human judgments are independent of machine events."""
import json
import os
from pathlib import Path
import re
import sqlite3
import time


class Conflict(Exception):
    """A newer review exists."""


class Store:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get('ROBOTRAIL_HOME', 'logs/robotrail')).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            if db.execute('PRAGMA user_version').fetchone()[0] not in (0, 1):
                raise ValueError('Unsupported RoboTrail schema')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, started REAL NOT NULL, summary TEXT NOT NULL,
                    detail TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
                    label TEXT
                );
                CREATE INDEX IF NOT EXISTS newest ON runs(started DESC);
                PRAGMA user_version=1;
            ''')

    def connect(self):
        return sqlite3.connect(self.root / 'runs.sqlite3', timeout=3)

    def save(self, record):
        key = record['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', key):
            raise ValueError('Invalid run id')
        summary = {k: record[k] for k in ('id', 'task', 'robot', 'mode', 'started', 'ended', 'outcome')}
        detail = {k: record[k] for k in ('config', 'events', 'samples', 'media')}
        for field in ('debug', 'analysis'):
            if field in record:
                detail[field] = record[field]
        summary['motion'] = bool(record.get('debug', {}).get('visual', {}).get('motion'))
        summary['preview'] = next((i for i, item in enumerate(record['media']) if item['kind'] == 'image'), None)
        with self.connect() as db:
            db.execute('''INSERT INTO runs(id,started,summary,detail) VALUES (?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET summary=excluded.summary, detail=excluded.detail,
                revision=runs.revision+1 WHERE summary!=excluded.summary OR detail!=excluded.detail''',
                       (key, record['started'], json.dumps(summary, allow_nan=False), json.dumps(detail, allow_nan=False)))

    @staticmethod
    def _decode(summary, revision, label, detail=None):
        result = json.loads(summary)
        if detail:
            result.update(json.loads(detail))
        result['revision'] = revision
        result['label'] = json.loads(label) if label else dict(verdict='unreviewed', category='', notes='', updated=None)
        return result

    def list_runs(self):
        with self.connect() as db:
            return [self._decode(*row) for row in db.execute('SELECT summary,revision,label FROM runs ORDER BY started DESC')]

    def get(self, key):
        with self.connect() as db:
            row = db.execute('SELECT summary,revision,label,detail FROM runs WHERE id=?', (key,)).fetchone()
        if not row:
            raise KeyError(key)
        return self._decode(*row)

    def review(self, key, data):
        if not isinstance(data, dict) or set(data) != {'verdict', 'category', 'notes', 'updated'}:
            raise ValueError('Expected verdict, category, notes and updated')
        if data['verdict'] not in ('unreviewed', 'success', 'partial', 'failure'):
            raise ValueError('Invalid verdict')
        for field, limit in [('category', 64), ('notes', 2000)]:
            if not isinstance(data[field], str) or len(data[field]) > limit:
                raise ValueError(f'{field} must be text up to {limit} characters')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT label FROM runs WHERE id=?', (key,)).fetchone()
            if not row:
                raise KeyError(key)
            previous = json.loads(row[0])['updated'] if row[0] else None
            if data['updated'] != previous:
                raise Conflict('Review changed. Reload before editing.')
            label = dict(data, updated=max(time.time(), (previous or 0) + 0.000001))
            db.execute('UPDATE runs SET label=?,revision=revision+1 WHERE id=?', (json.dumps(label), key))
        return label
