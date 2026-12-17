#!/usr/bin/env python3
"""Pull trained models, completed evaluations and the 512-visit leaderboard over SSH."""

import argparse
import hashlib
import json
import re
import shlex
import tempfile
from pathlib import Path, PurePosixPath

import ssh
from check_server import DEFAULT_RUN
from leaderboard import REPO, read_table
from leaderboard_import import atomic_write


REMOTE_ROOT = '/root/shuyi_v6'
TABLE = Path('runs/leaderboard/matches_512.csv')
LEDGER = TABLE.with_suffix('.csv.sources.json')
MARKDOWN = TABLE.with_name('leaderboard.md')
TRAIN_FILES = ('selfplay.log', 'train.log', 'train_metrics.csv', 'train_summary.json')
GEN_FILES = (*TRAIN_FILES, 'arena_vs_parent.log', 'arena_vs_parent.json')
MODEL_NAME = re.compile(r'([\w.-]+)-s\d+-d\d+')


def local_histories(run_name, records):
    """Partition a named training lineage by the architecture of each model."""
    root = Path('runs/training')
    original = root / run_name
    first_model = MODEL_NAME.fullmatch(records[0]['model'].removesuffix('.bin'))
    prefix = first_model[1] + '-' if first_model else ''
    suffix = run_name[len(prefix):] if prefix and run_name.startswith(prefix) else ''
    histories = {original: []}
    destinations = []
    for record in records:
        model = MODEL_NAME.fullmatch(record['model'].removesuffix('.bin'))
        directory = root / f'{model[1]}-{suffix}' if model and suffix else original
        histories.setdefault(directory, []).append(record)
        destinations.append(directory)
    return histories, destinations


def relocate_generation(client, sftp, remote_weight, old_dir, target_dir):
    """Recover a generation previously synced into the original local folder."""
    relative_weight = Path('models') / remote_weight.name
    if not (old_dir / relative_weight).is_file():
        return
    pull_weight(client, sftp, remote_weight, old_dir / relative_weight)
    if target_dir.exists():
        raise ValueError(f'generation exists in both {old_dir} and {target_dir}')
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    old_dir.rename(target_dir)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def pull_weight(client, sftp, source, target):
    source = str(source)
    _, output, _ = client.exec_command(f'sha256sum -- {shlex.quote(source)}', timeout=30)
    fields = output.read().decode('utf-8').split()
    if output.channel.recv_exit_status() or not fields:
        raise ValueError(f'cannot hash {source}')
    expected = fields[0]
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f'local model differs from server: {target}')
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        sftp.get(source, str(staged), max_concurrent_prefetch_requests=32)
        if digest(staged) != expected:
            raise ValueError(f'model checksum mismatch: {source}')
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    return True


def sync(client, sftp, run):
    def read(path):
        try:
            with sftp.open(str(path), 'rb') as handle:
                return handle.read().decode('utf-8')
        except FileNotFoundError as error:
            raise FileNotFoundError(str(path)) from error

    def shared(path):
        return PurePosixPath(REMOTE_ROOT) / path.as_posix()

    def read_history():
        try:
            return read(remote_history)
        except FileNotFoundError:
            return ''

    run = PurePosixPath(run)
    original = Path('runs/training') / run.name
    remote_history = run / 'generations.jsonl'
    entries = sftp.listdir(str(run))
    generations = sorted(name for name in entries
                         if re.fullmatch(r'gen_\d+', name))
    trial_generations = sorted(name for name in entries
                               if re.fullmatch(r'gen_\d+a', name))
    history_data = read_history()
    # The chain appends a record only after the arena and leaderboard finish.
    # An incomplete last line can be observed while the chain appends it.
    history_lines = [line for line in history_data.splitlines(keepends=True)
                     if line.endswith('\n') and line.strip()]
    records = [json.loads(line) for line in history_lines]
    completed = {record['gen'] for record in records}
    pending = []
    for gen in generations:
        if gen in completed:
            continue
        try:
            names = sftp.listdir(str(run / gen / 'models'))
        except FileNotFoundError:
            continue
        weights = sorted(name for name in names
                         if name.endswith('.bin') and MODEL_NAME.fullmatch(name[:-4]))
        if len(weights) > 1:
            raise ValueError(f'multiple named models in {run / gen / "models"}')
        if weights:
            pending.append({'gen': gen, 'model': weights[0][:-4]})

    board_data, ledger_data, markdown = (read(shared(path)) for path in (TABLE, LEDGER, MARKDOWN))
    histories, destinations = local_histories(run.name, records) if records else ({}, [])
    synced = set()
    for directory, expected in histories.items():
        history = REPO / directory / remote_history.name
        if not history.exists():
            continue
        local = [json.loads(line) for line in history.read_text(encoding='utf-8').splitlines()
                 if line.strip()]
        # Old versions stored the entire lineage in the original folder.
        legacy = directory == original and local == records[:len(local)]
        if not legacy and local != expected[:len(local)]:
            raise ValueError(f'local generation history differs from the server: {history}')
        synced.update((directory, record['gen']) for record in local)
    sources = json.loads(ledger_data)['sources']
    if (REPO / LEDGER).exists():
        local_sources = json.loads((REPO / LEDGER).read_text(encoding='utf-8'))['sources']
        for key, value in local_sources.items():
            if sources.get(key, sources.get('/root/shuyi/' + key)) != value:
                raise ValueError(f'local match source differs from the server: {key}')
    with tempfile.TemporaryDirectory() as directory:
        staged = Path(directory) / TABLE.name
        staged.write_text(board_data, encoding='utf-8', newline='')
        names, cells = read_table(staged)
    if (REPO / TABLE).exists():
        _, local_cells = read_table(REPO / TABLE)
        if any(cells.get(pair) != result for pair, result in local_cells.items()):
            raise ValueError('local leaderboard has results missing or different on the server')
    if not re.search(rf'^## 512 visits .*[,，]\s*{len(names)} ', markdown, re.MULTILINE):
        raise ValueError('leaderboard publication is in progress; run sync again shortly')

    updated = {}
    downloaded = 0
    for record, local_run in zip(records, destinations):
        gen = record['gen']
        if not re.fullmatch(r'gen_\d+', gen):
            continue
        model = record['model'].removesuffix('.bin')
        parent = record['parent'].removesuffix('.bin')
        if any(not re.fullmatch(r'[\w.-]+', name) for name in (model, parent)):
            raise ValueError(f'invalid model name in {gen}')
        target_dir = local_run / gen
        weight = target_dir / 'models' / f'{model}.bin'
        report = Path('runs/eval/v512') / f'{model}__{parent}.json'
        misplaced = local_run != original and (REPO / original / gen / 'models' / weight.name).is_file()
        if (not misplaced and (local_run, gen) in synced
                and ((REPO / weight).exists() or (gen == 'gen_000' and 'note' in record))):
            continue  # Legacy entries were already archived under their original names.
        source = sources.get('/root/shuyi/' + report.as_posix(), sources.get(report.as_posix()))
        if source is None:
            continue  # Older entries may only have a historical leaderboard record.
        report_data = read(shared(report))
        result = json.loads(report_data)
        row = [model, parent, result['a_wins'], result['draws'], result['b_wins']]
        if ((result['a'], result['b']) != (model, parent) or source['pairs'] != [row]
                or cells.get((model, parent)) != tuple(row[2:])):
            raise ValueError(f'leaderboard and report disagree for {gen}')
        remote_weight = run / gen / 'models' / weight.name
        if misplaced:
            relocate_generation(client, sftp, remote_weight, REPO / original / gen,
                                REPO / target_dir)
        if misplaced or not (REPO / weight).exists() or not (REPO / report).exists():
            if not misplaced:
                downloaded += pull_weight(client, sftp, remote_weight, REPO / weight)
            updated[report] = report_data
            for filename in GEN_FILES:
                try:
                    updated[target_dir / filename] = read(run / gen / filename)
                except FileNotFoundError:
                    continue

    # Experimental side branches (for example gen_002a) have their own model
    # and arena report, while their games and training data reuse the baseline
    # generation. They belong in the training archive and published ladder but
    # deliberately do not appear in generations.jsonl.
    baseline_by_gen = {record['gen']: record for record in records}
    published_trials = []
    for trial_name in trial_generations:
        match = re.fullmatch(r'(gen_\d+)a', trial_name)
        if not match:
            continue
        baseline = baseline_by_gen.get(match.group(1))
        if baseline is None:
            continue
        trial = run / trial_name
        local_trial = original / trial_name
        try:
            model_files = sftp.listdir(str(trial / 'models'))
        except FileNotFoundError:
            continue
        for filename in model_files:
            if not filename.endswith('.bin') or not MODEL_NAME.fullmatch(filename[:-4]):
                continue
            model = filename[:-4]
            parent = baseline['model'].removesuffix('.bin')
            report = Path('runs/eval/v512') / f'{model}__{parent}.json'
            source = sources.get('/root/shuyi/' + report.as_posix(), sources.get(report.as_posix()))
            if source is None:
                continue
            report_data = read(shared(report))
            result = json.loads(report_data)
            row = [model, parent, result['a_wins'], result['draws'], result['b_wins']]
            if ((result['a'], result['b']) != (model, parent) or source['pairs'] != [row]
                    or cells.get((model, parent)) != tuple(row[2:])):
                raise ValueError(f'leaderboard and report disagree for {trial_name}')
            weight = local_trial / 'models' / filename
            downloaded += pull_weight(client, sftp, trial / 'models' / filename,
                                      REPO / weight)
            updated[report] = report_data
            for remote_name, local_name in (
                    ('train.log', 'train.log'), ('train_metrics.csv', 'train_metrics.csv'),
                    ('arena.log', 'arena.log')):
                try:
                    updated[local_trial / local_name] = read(trial / remote_name)
                except FileNotFoundError:
                    continue
            updated[local_trial / f'arena_vs_{baseline["gen"]}.json'] = report_data
            published_trials.append(trial_name)

    files = {TABLE: board_data, LEDGER: ledger_data, MARKDOWN: markdown}
    if read_history() != history_data or any(read(shared(path)) != data
                                                    for path, data in files.items()):
        raise ValueError('server published new results during sync; run sync again')
    lines_by_directory = {directory: [] for directory in histories}
    for directory, line in zip(destinations, history_lines):
        lines_by_directory[directory].append(line)
    for directory, lines in lines_by_directory.items():
        files[directory / remote_history.name] = ''.join(lines)
    if pending:
        _, pending_destinations = local_histories(run.name, records + pending)
        for record, local_run in zip(pending, pending_destinations[len(records):]):
            gen = record['gen']
            filename = record['model'] + '.bin'
            target_dir = local_run / gen
            downloaded += pull_weight(client, sftp, run / gen / 'models' / filename,
                                      REPO / target_dir / 'models' / filename)
            for filename in TRAIN_FILES:
                try:
                    updated[target_dir / filename] = read(run / gen / filename)
                except FileNotFoundError:
                    continue
    for path, data in (updated | files).items():
        target = REPO / path
        if not target.exists() or target.read_bytes() != data.encode('utf-8'):
            atomic_write(target, data)
    publication = records[-1]['gen'] if records else 'none yet'
    awaiting = ', '.join(record['gen'] for record in pending) or 'none'
    print(f'Evaluated through: {publication}. Awaiting evaluation: {awaiting}. '
          f'New models: {downloaded}. Players: {len(names)}.')
    if published_trials:
        print(f'Published trials: {", ".join(published_trials)}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=DEFAULT_RUN, help='server-side run directory')
    args = parser.parse_args()
    try:
        with ssh.connect(attempts=3) as client, client.open_sftp() as sftp:
            sync(client, sftp, args.run)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Sync failed: {error}\n')


if __name__ == '__main__':
    main()
