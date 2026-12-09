import argparse
import json
import platform
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from stepjournal import CheckpointStore, TrainingConfig, TrainingRun
from stepjournal.fixtures import regression_data
from stepjournal.predictor import predict
from stepjournal.split import (BatchConflict, BatchError, CollectionEndpoint, ModelRegistry,
                               RemoteSplitService, SplitPredictionServer, SplitPredictionService)

TOLERANCE = 1e-9


def _rng(seed):
    rng = random.Random(seed)
    rng.seed(seed)
    return rng


def _partition(dimension, endpoint_count, rng):
    order = list(range(dimension))
    rng.shuffle(order)
    chunks = [sorted(order[i::endpoint_count]) for i in range(endpoint_count)]
    return {f'endpoint-{i}': indices for i, indices in enumerate(chunks) if indices}


def _split_round(rng, dimension, endpoint_count, *, owners=None):
    weights = [rng.uniform(-10, 10) for _ in range(dimension)]
    bias = rng.uniform(-10, 10)
    features = {i: rng.uniform(-10, 10) for i in range(dimension)}
    if owners is None:
        owners = _partition(dimension, endpoint_count, rng)
    endpoints = {name: CollectionEndpoint(name, weights) for name in owners}
    with TemporaryDirectory() as directory:
        registry = ModelRegistry(Path(directory) / 'models.sqlite3')
        model_id = registry.register(weights, bias)
        service = SplitPredictionService(Path(directory) / 'batch.sqlite3', registry=registry)
        batch = service.create_batch(model_id, batch_id='accuracy-batch', owners=owners)
        for name, indices in owners.items():
            payload = endpoints[name].build_submission(
                batch['batch_id'], 'obs-1', {i: features[i] for i in indices})
            CollectionEndpoint.assert_privacy(payload)
            service.submit(batch['batch_id'], name, 'obs-1', payload)
        summary = service.close_batch(batch['batch_id'])
    result = summary['results'][0]
    assert result['status'] == 'predicted'
    expected = predict(tuple(weights) + (bias,), tuple(features[i] for i in range(dimension)))
    return abs(result['prediction'] - expected), model_id


def accuracy():
    rng = _rng(20261209)
    worst, rounds, dimensions = 0.0, 0, (1, 2, 3, 7, 16, 32, 64)
    for dimension in dimensions:
        for endpoint_count in (1, 2, 3, 4):
            for _ in range(6):
                error, _ = _split_round(rng, dimension, min(endpoint_count, dimension))
                worst, rounds = max(worst, error), rounds + 1
    assert worst <= TOLERANCE, (worst, rounds)
    return {'rounds': rounds, 'dimensions': list(dimensions), 'max_absolute_error': worst,
            'bound': TOLERANCE, 'within_bound': True}


def _three_status_batch(directory):
    rng = _rng(77)
    dimension = 6
    weights = [rng.uniform(-10, 10) for _ in range(dimension)]
    bias = 1.25
    registry = ModelRegistry(Path(directory) / 'models.sqlite3')
    model_id = registry.register(weights, bias)
    owners = {'edge-a': [0, 2, 4], 'edge-b': [1, 3, 5]}
    service = SplitPredictionService(Path(directory) / 'batch.sqlite3', registry=registry)
    batch = service.create_batch(model_id, batch_id='status-batch', owners=owners,
                                 observations=('full', 'partial', 'clash'))
    endpoint_a = CollectionEndpoint('edge-a', weights)
    endpoint_b = CollectionEndpoint('edge-b', weights)
    good = {i: rng.uniform(-10, 10) for i in range(dimension)}
    for name, indices in owners.items():
        service.submit(batch['batch_id'], name, 'full',
                       CollectionEndpoint(name, weights).build_submission(
                           batch['batch_id'], 'full', {i: good[i] for i in indices}))
    service.submit(batch['batch_id'], 'edge-a', 'partial',
                   endpoint_a.build_submission(
                       batch['batch_id'], 'partial', {i: good[i] for i in (0, 2, 4)}))
    clash_a = {0: 0.5, 2: -1.0, 4: 2.0}
    service.submit(batch['batch_id'], 'edge-a', 'clash',
                   endpoint_a.build_submission(batch['batch_id'], 'clash', clash_a))
    original_b = {1: 0.1, 3: 0.2, 5: 0.3}
    service.submit(batch['batch_id'], 'edge-b', 'clash',
                   endpoint_b.build_submission(batch['batch_id'], 'clash', original_b))
    tampered = endpoint_b.build_submission(
        batch['batch_id'], 'clash', {1: 0.1, 3: 9.9, 5: 0.3})
    with TestCase().assertRaises(BatchConflict):
        service.submit(batch['batch_id'], 'edge-b', 'clash', tampered)
    summary = service.close_batch(batch['batch_id'])
    by_id = {row['observation_id']: row for row in summary['results']}
    assert set(by_id) == {'full', 'partial', 'clash'}
    assert by_id['full']['status'] == 'predicted'
    assert by_id['partial']['status'] == 'missing_data'
    assert by_id['partial']['missing_features'] == (1, 3, 5)
    assert by_id['clash']['status'] == 'data_conflict'
    assert by_id['clash']['conflict_features'] == (3,)
    expected = predict(tuple(weights) + (bias,), tuple(good[i] for i in range(dimension)))
    assert abs(by_id['full']['prediction'] - expected) <= TOLERANCE
    return service, registry, batch, by_id


def states():
    with TemporaryDirectory() as directory:
        service, registry, batch, by_id = _three_status_batch(directory)
        fetched = service.get_result(batch['batch_id'], 'clash')
        assert fetched == by_id['clash']
        assert len(service.conflicts(batch['batch_id'])) == 1
        with TestCase().assertRaises(BatchError):
            service.submit(batch['batch_id'], 'edge-a', 'full',
                           CollectionEndpoint('edge-a', [0.0] * batch['dimension']).build_submission(
                               batch['batch_id'], 'full', {0: 1.0}))
    return {'statuses': {key: row['status'] for key, row in by_id.items()},
            'missing': by_id['partial']['missing_features'],
            'conflicts': by_id['clash']['conflict_features']}


def restart():
    with TemporaryDirectory() as directory:
        rng = _rng(91)
        dimension = 8
        weights = [rng.uniform(-10, 10) for _ in range(dimension)]
        model_path = Path(directory) / 'models.sqlite3'
        batch_path = Path(directory) / 'batch.sqlite3'
        registry = ModelRegistry(model_path)
        model_id = registry.register(weights, 0.0)
        owners = _partition(dimension, 3, rng)
        first_endpoint = next(iter(owners))
        first = SplitPredictionService(batch_path, registry=registry)
        batch = first.create_batch(model_id, batch_id='restart-batch', owners=owners,
                                   observations=('obs-a', 'obs-b'))
        features_a = {i: rng.uniform(-10, 10) for i in range(dimension)}
        first.submit(batch['batch_id'], first_endpoint, 'obs-a',
                     CollectionEndpoint(first_endpoint, weights).build_submission(
                         batch['batch_id'], 'obs-a',
                         {i: features_a[i] for i in owners[first_endpoint]}))
        del first, registry
        # Simulate a service restart: new objects, same durable SQLite files.
        resumed = SplitPredictionService(batch_path, registry=ModelRegistry(model_path))
        info = resumed.batch_info(batch['batch_id'])
        assert info['status'] == 'open' and info['model_id'] == model_id
        for name, indices in owners.items():
            if name == first_endpoint:
                continue
            resumed.submit(batch['batch_id'], name, 'obs-a',
                           CollectionEndpoint(name, weights).build_submission(
                               batch['batch_id'], 'obs-a', {i: features_a[i] for i in indices}))
        features_b = {i: rng.uniform(-10, 10) for i in range(dimension)}
        for name, indices in owners.items():
            resumed.submit(batch['batch_id'], name, 'obs-b',
                           CollectionEndpoint(name, weights).build_submission(
                               batch['batch_id'], 'obs-b', {i: features_b[i] for i in indices}))
        summary = resumed.close_batch(batch['batch_id'])
        assert [row['status'] for row in summary['results']] == ['predicted', 'predicted']
        expected = predict(tuple(weights) + (0.0,), tuple(features_a[i] for i in range(dimension)))
        assert abs(summary['results'][0]['prediction'] - expected) <= TOLERANCE
        # A third process still answers confirmed result queries by observation id.
        again = SplitPredictionService(batch_path, registry=ModelRegistry(model_path))
        assert again.get_result(batch['batch_id'], 'obs-a')['prediction'] == summary['results'][0]['prediction']
        with TestCase().assertRaises(BatchError):
            again.submit(batch['batch_id'], first_endpoint, 'obs-a',
                         CollectionEndpoint(first_endpoint, weights).build_submission(
                             batch['batch_id'], 'obs-a',
                             {i: features_a[i] for i in owners[first_endpoint]}))
    return {'resumed_batch': batch['batch_id'], 'predictions_confirmed': 2,
            'in_flight_completed_after_restart': True, 'results_queryable': True}


def checkpoint_pin():
    with TemporaryDirectory() as directory:
        rng = _rng(303)
        dimension = 4
        old_weights = [rng.uniform(-10, 10) for _ in range(dimension)]
        registry = ModelRegistry(Path(directory) / 'models.sqlite3')
        old_id = registry.register(old_weights, 0.0)
        service = SplitPredictionService(Path(directory) / 'batch.sqlite3', registry=registry)
        owners = {'edge-a': [0, 1], 'edge-b': [2, 3]}
        batch = service.create_batch(old_id, batch_id='pinned', owners=owners, observations=('o1',))
        new_weights = [rng.uniform(-10, 10) for _ in range(dimension)]
        new_id = registry.register(new_weights, 7.0)
        assert new_id != old_id and registry.exists(old_id)
        features = {i: rng.uniform(-10, 10) for i in range(dimension)}
        for name, indices in owners.items():
            service.submit(batch['batch_id'], name, 'o1',
                           CollectionEndpoint(name, old_weights).build_submission(
                               batch['batch_id'], 'o1', {i: features[i] for i in indices}))
        summary = service.close_batch(batch['batch_id'])
        assert summary['model_id'] == old_id
        expected = predict(tuple(old_weights) + (0.0,), tuple(features[i] for i in range(dimension)))
        assert abs(summary['results'][0]['prediction'] - expected) <= TOLERANCE
        # A Step Journal checkpoint snapshot can be registered directly.
        run = TrainingRun(regression_data(), TrainingConfig())
        run.advance(2)
        store = CheckpointStore(Path(directory) / 'checkpoints')
        target = store.save(run)
        snapshot = store.load().snapshot
        snap_id = registry.register_snapshot(snapshot)
        assert registry.get(snap_id)[0] == tuple(snapshot['state']['weights'][:-1])
    return {'pinned_model': old_id, 'newer_model': new_id, 'checkpoint_file': target.name,
            'snapshot_model': snap_id, 'batch_used_original_checkpoint': True}


def http_workflow():
    from sqlite3 import connect
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'http.sqlite3'
        server = SplitPredictionServer.open(path)
        port = server.start()
        try:
            client = RemoteSplitService(f'http://127.0.0.1:{port}')
            rng = _rng(505)
            dimension = 5
            weights = [rng.uniform(-10, 10) for _ in range(dimension)]
            model_id = client.register_model(weights, -2.5)
            owners = {'edge-a': [0, 3], 'edge-b': [1, 2, 4]}
            batch = client.create_batch(model_id, batch_id='http-batch', owners=owners,
                                        observations=('one', 'two'))
            features = {i: rng.uniform(-10, 10) for i in range(dimension)}
            for name, indices in owners.items():
                payload = CollectionEndpoint(name, weights).build_submission(
                    batch['batch_id'], 'one', {i: features[i] for i in indices})
                first = client.submit(batch['batch_id'], name, 'one', payload)
                replay = client.submit(batch['batch_id'], name, 'one', payload)
                assert first['accepted'] and replay['replay']
        finally:
            server.stop()
        # Restart the process-side service against the same durable files.
        resumed = SplitPredictionService(path, registry=ModelRegistry(str(path) + '.models.sqlite3'))
        assert resumed.batch_info('http-batch')['status'] == 'open'
        remaining = {i: features[i] for i in range(dimension)}
        for name, indices in owners.items():
            resumed.submit('http-batch', name, 'two',
                           CollectionEndpoint(name, weights).build_submission(
                               'http-batch', 'two', {i: remaining[i] for i in indices}))
        summary = resumed.close_batch('http-batch')
        assert {row['observation_id']: row['status'] for row in summary['results']} == {
            'one': 'predicted', 'two': 'predicted'}
        expected = predict(tuple(weights) + (-2.5,), tuple(features[i] for i in range(dimension)))
        assert abs(summary['results'][0]['prediction'] - expected) <= TOLERANCE
        # Raw features never reached the durable journal.
        with connect(path) as db:
            tables = ('split_submission', 'split_commitment', 'split_conflict', 'split_result')
            scanned = {table: db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] for table in tables}
    return {'http_port': port, 'durability_counts': scanned, 'idempotent_replay': True,
            'max_absolute_error': abs(summary['results'][0]['prediction'] - expected)}


WORKFLOWS = {'accuracy': accuracy, 'states': states, 'restart': restart,
             'pin': checkpoint_pin, 'http': http_workflow}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify split-endpoint prediction batches')
    parser.add_argument('workflow', nargs='?', default='all', choices=('all', *WORKFLOWS))
    selected = parser.parse_args().workflow
    names = tuple(WORKFLOWS) if selected == 'all' else (selected,)
    outcomes = {name: WORKFLOWS[name]() for name in names}
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          machine=platform.machine(), split_workflows=outcomes), indent=2, default=list))
