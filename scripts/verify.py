import argparse
import json
import platform

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from stepjournal import CheckpointStore, Dataset, TrainingConfig, TrainingRun, UnavailableCheckpoint
from stepjournal.fixtures import regression_data
from stepjournal.json_codec import encode


def update():
    run = TrainingRun(regression_data())
    before = run.advance(0)
    old_weights = run.state.weights
    partial = run.advance(2)
    assert run.state.weights == old_weights and partial.pending_examples == 6
    after = run.advance(28)
    assert after.updates == 10 and after.pending_examples == 0 and after.mse < before.mse / 4
    return {'initial_mse': before.mse, 'final_mse': after.mse, 'updates': after.updates, 'pending_examples_before_update': 6}


def resume():
    data, config = regression_data(), TrainingConfig()
    continuous = TrainingRun(data, config)
    continuous.advance(30)
    interrupted = TrainingRun(data, config)
    interrupted.advance(5)
    saved_state = interrupted.state
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        store.save(interrupted)
        recovered = store.load()
        restored = TrainingRun.resume(data, config, recovered.snapshot)
        assert restored.state == saved_state and restored.state.pending.examples == 6
        restored.advance(25)
        assert encode(restored.snapshot()) == encode(continuous.snapshot())
        expect(ValueError, lambda: TrainingRun.resume(data, TrainingConfig(seed=23), recovered.snapshot))
        other_data = Dataset(tuple(reversed(data.samples)))
        expect(ValueError, lambda: TrainingRun.resume(other_data, config, recovered.snapshot))
    return {'resumed_at': recovered.sequence, 'final': asdict(restored.advance(0)), 'identical_snapshot': True}


def recover():
    data, config = regression_data(), TrainingConfig()
    run = TrainingRun(data, config)
    continuous = TrainingRun(data, config)
    continuous.advance(19)
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory)
        run.advance(4)
        first = store.save(run)
        run.advance(3)
        broken = store.save(run)
        raw = broken.read_bytes()
        broken.write_bytes(raw.replace(b'"batches":7', b'"batches":8', 1))
        (Path(directory) / '.pending-interrupted').write_bytes(raw[:24])
        recovered = store.load(lambda payload: TrainingRun.resume(data, config, payload))
        assert recovered.sequence == 4 and recovered.skipped[0][0] == 7
        restored = TrainingRun.resume(data, config, recovered.snapshot)
        restored.advance(15)
        assert encode(restored.snapshot()) == encode(continuous.snapshot())
        first.write_bytes(b'corrupt')
        error = expect(UnavailableCheckpoint, store.load)
        assert len(error.skipped) == 2
        return {'fallback': recovered.sequence, 'skipped': recovered.skipped, 'bitwise_equal_after_replay': True}


def retain():
    run = TrainingRun(regression_data())
    with TemporaryDirectory() as directory:
        store = CheckpointStore(directory, keep=2)
        paths = []
        for _ in range(4):
            run.advance(1)
            paths.append(store.save(run))
        expect(ValueError, lambda: store.save(run))
        assert not any(path.exists() for path in paths[:2]) and all(path.exists() for path in paths[2:])
        assert store.load().sequence == 4
        return {'retained': [path.name for path in paths if path.exists()], 'duplicate_rejected': True}


def trace():
    data, config = regression_data(), TrainingConfig()
    original = TrainingRun(data, config)
    progress = original.advance(4)
    restored = TrainingRun.resume(data, config, original.snapshot())
    assert progress.epoch == 1 and progress.offset == 3 and original.order == restored.order
    for _ in range(12):
        assert original.advance(1) == restored.advance(1)
        assert original.order == restored.order
    bad = restored.snapshot()
    bad['cursor']['indices'] = [0] * len(data.samples)
    expect(ValueError, lambda: TrainingRun.resume(data, config, bad))
    return {'crossed_epoch': progress.epoch, 'verified_batches_after_restart': 12, 'invalid_cursor_rejected': True}


WORKFLOWS = {'update': update, 'resume': resume, 'recover': recover, 'retain': retain, 'trace': trace}


def expect(error, operation):
    try:
        operation()
    except error as exc:
        return exc
    raise AssertionError(f'expected {error.__name__}')


def main():
    parser = argparse.ArgumentParser(description='Run bounded sample workflows against the production API')
    parser.add_argument('workflow', nargs='?', default='all', choices=('all', *WORKFLOWS))
    choice = parser.parse_args().workflow
    selected = WORKFLOWS if choice == 'all' else {choice: WORKFLOWS[choice]}
    report = {name: operation() for name, operation in selected.items()}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(),
                      'machine': platform.machine(), 'workflows': report}, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
