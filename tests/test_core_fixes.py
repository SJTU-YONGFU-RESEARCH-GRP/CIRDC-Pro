"""Standalone unit tests for core engine, store, optional schema cache, and basic_worker fixes."""
from contextlib import nullcontext
from datetime import datetime
import json
from unittest.mock import Mock

import pytest

from cirdc import basic_worker, citations, patent_citations, references
from cirdc.config import Config
from cirdc.engine import Service
from cirdc.store import Store


def test_seed_fetch_prefetches_sync_cursors_once_and_skips_historic_checked(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 6, 1, tzinfo=tz)

    monkeypatch.setattr('cirdc.engine.datetime', Clock)
    config = Config(tmp_path, tmp_path / 'state')
    queries = []
    added = []

    store = Mock()
    store.execute.side_effect = lambda sql, params=(): (
        queries.append((sql, params)) or [{'path': 'articleInfo/Journals/10/2020.json'},
                                          {'path': 'articleInfo/Conferences/20/2001.json'}]
    )
    store.add_tasks.side_effect = lambda run_id, kind, items: added.extend((kind, k) for k, _ in items)

    service = Service(config, store=store, provider=Mock())
    service.indexes = lambda: {
        'Journals': {'10': {'start_year': '2020', 'end_year': '2026'}},
        'Conferences': {'20': {'titleHistory': [
            {'publicationNumber': '2001', 'year': '2020'},
            {'publicationNumber': '2002', 'year': '2025'},
        ]}},
    }
    service._seed_fetch('run-1', {'stage': 'metadata'}, {})
    assert len(queries) == 1
    assert 'FROM sync_cursors WHERE checked_at > CURRENT_TIMESTAMP - INTERVAL 7 DAY' in queries[0][0]
    keys = {key for _, key in added}
    assert 'articleInfo/Journals/10/2020.json' not in keys
    assert 'articleInfo/Journals/10/2025.json' in keys
    assert 'articleInfo/Conferences/20/2001.json' not in keys
    assert 'articleInfo/Conferences/20/2002.json' in keys

    queries.clear()
    service._seed_fetch('run-2', {'stage': 'metadata', 'publication': '10'}, {})
    assert len(queries) == 1
    assert queries[0][1] == ('articleInfo/%/10/%',)

    queries.clear()
    service._seed_fetch('run-3', {'stage': 'metadata', 'verify_all': True}, {})
    assert queries == []


def test_enrich_guards_missing_paper_and_non_dict_snapshot_rows(tmp_path):
    config = Config(tmp_path, tmp_path / 'state')
    relative = 'articleInfo/Journals/10/2026.json'
    path = config.destination(relative)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(['corrupt-row', None, {'articleNumber': '42', 'articleTitle': 'Paper'}]))

    store = Mock()
    store.paper.return_value = None
    service = Service(config, store=store, provider=Mock())
    with pytest.raises(ValueError, match='Selected paper is absent from the database'):
        service._enrich('run-1', {'number': '42'}, {})

    staged = []
    store.paper.return_value = {'number': '42', 'abstract_state': 'pending', 'keywords_state': 'pending'}
    store.execute.return_value = [{'path': relative}]
    store.stage_export.side_effect = lambda run_id, rel, values: staged.append((rel, values))
    service._enrich(
        'run-1',
        {'number': '42'},
        {},
        document=({'articleNumber': '42', 'abstract': 'Full text', 'keywords': {}},
                  {'abstract': 'complete', 'keywords': 'no_data'}),
    )
    assert len(staged) == 1
    assert staged[0][1][0] == 'corrupt-row'
    assert staged[0][1][2]['abstract'] == 'Full text'


def test_parallel_work_marks_missing_paper_failed_without_http(tmp_path):
    config = Config(tmp_path, tmp_path / 'state')
    tasks = [{'id': 7, 'kind': 'enrich', 'task_key': '99', 'payload': {'number': '99'}}]
    states = []
    http_calls = []

    store = Mock()
    store.next_task.side_effect = lambda run_id, kinds=None: (
        tasks.pop(0) if kinds == ['enrich'] and tasks else None
    )
    store.paper.return_value = None
    store.task_state.side_effect = lambda task_id, status, error=None: states.append((task_id, status, error))
    store.counts.return_value = {'failed': 1, 'total': 1, 'exports_pending': 0}
    store.execute.return_value = []

    provider = Mock()
    provider.document.side_effect = lambda number: http_calls.append(number)
    service = Service(config, store=store, provider=provider)
    service._parallel_work(
        'run-1',
        {'stage': 'enrich'},
        {'fetch_seeded': True, 'early_access_seeded': True, 'enrich_seeded': True},
        [False],
        workers=2,
    )
    assert http_calls == []
    assert any(status == 'failed' and 'Selected paper is absent' in (error or '') for _, status, error in states)


def test_store_update_document_single_write_and_single_index_changed():
    store = Store.__new__(Store)
    executed = []
    indexed = []
    saved = {'articleNumber': '101', 'articleTitle': 'Existing', 'abstract': '', 'keywords': {}}

    def fake_execute(sql, params=()):
        executed.append((sql, params))
        if sql.startswith('SELECT data FROM papers'):
            return [{'data': json.dumps(saved)}]
        return []

    store.execute = fake_execute
    store.index_changed = lambda numbers: indexed.append(list(numbers))

    short_ellipsis = 'v' * 400 + '...'
    store.update_document(
        {'articleNumber': '101', 'abstract': short_ellipsis, 'keywords': {}},
        {'abstract': 'complete', 'keywords': 'no_data'},
    )
    writes = [(sql, params) for sql, params in executed if sql.startswith('INSERT INTO papers')]
    assert len(executed) == 2
    assert len(writes) == 1
    assert writes[0][1][2:] == ('complete', 'no_data')
    assert json.loads(writes[0][1][1])['articleTitle'] == 'Existing'
    assert indexed == [['101']]

    # Existing complete abstract is preserved even if incoming states say no_data
    saved['abstract'] = 'Already complete abstract'
    executed.clear()
    indexed.clear()
    store.update_document({'articleNumber': '101', 'abstract': ''}, {'abstract': 'no_data', 'keywords': 'no_data'})
    writes = [(sql, params) for sql, params in executed if sql.startswith('INSERT INTO papers')]
    assert writes[0][1][2:] == ('complete', 'no_data')
    assert json.loads(writes[0][1][1])['abstract'] == 'Already complete abstract'
    assert indexed == [['101']]


def test_optional_schema_cache_and_ddl_invalidation():
    class FakeCursor:
        def __init__(self, log):
            self.log = log

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def execute(self, sql, params=()):
            self.log.append(sql)

        def fetchall(self):
            return []

    class FakeDB:
        def __init__(self, log):
            self.log = log

        def cursor(self):
            return FakeCursor(self.log)

    log = []
    store = Store.__new__(Store)
    store._schema_report = {'compatible': True}
    store._optional_schemas = {}
    store._initializing = False
    store.db = FakeDB(log)

    for module in (citations, references, patent_citations):
        store._optional_schemas[module.__name__] = True
        assert module.check(store) is True
        module.require(store)
    assert citations.available(store) is True
    assert log == []

    # force=True bypasses the cache
    assert citations.check(store, force=True) is False
    assert len(log) == 1

    # DDL clears _optional_schemas
    store._optional_schemas[citations.__name__] = True
    store._optional_schemas[references.__name__] = True
    store.execute('DROP TABLE IF EXISTS dummy_optional_check')
    assert store._optional_schemas == {}
    assert store._schema_report is None


def test_basic_worker_unlinks_corrupt_cache_and_uses_completion_outcome(tmp_path):
    config = Config(tmp_path, tmp_path / 'state')
    run_id = 'run-basic-1'
    cache_dir = config.state_dir / 'basic-network-cache' / run_id
    cache_dir.mkdir(parents=True)
    corrupt = cache_dir / '1.json'
    corrupt.write_text('{not valid json', encoding='utf-8')

    tasks = [{'id': 1, 'kind': 'fetch', 'task_key': 'p', 'payload': {'number': '10', 'year': 2026, 'path': 'articleInfo/Journals/10/2026.json'}}]
    run_updates = []
    task_states = []

    store = Mock()
    store.run.return_value = {
        'id': run_id,
        'params': {'stage': 'metadata', 'skip_import': True, 'workers': 1},
        'stats': {'import_seeded': True, 'catalog_seeded': True, 'fetch_seeded': True, 'early_access_seeded': True},
    }
    store.lock.side_effect = lambda role='worker': nullcontext()
    store.next_task.side_effect = lambda rid, kinds=None: (
        tasks.pop(0) if kinds == ['fetch'] and tasks else None
    )
    store.task_state.side_effect = lambda tid, st, err=None: task_states.append((tid, st, err))
    store.counts.return_value = {'failed': 1, 'exports_pending': 2, 'total': 1}
    store.set_run.side_effect = lambda rid, **kw: run_updates.append(kw)
    store.execute.return_value = []

    service = Service(config, store=store, provider=Mock())
    service._seed = lambda *a, **k: None
    service._seed_fetch = lambda *a, **k: None
    service._seed_early_access = lambda *a, **k: None
    service.flush_exports = lambda *a, **k: None

    basic_worker.work_metadata(service, run_id)

    assert not corrupt.exists()
    assert any(st == 'failed' for _, st, _ in task_states)
    final = [u for u in run_updates if 'status' in u][-1]
    assert final['status'] == 'blocked'
    assert 'unfinished_work' in final['error']
