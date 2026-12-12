#!/usr/bin/env python3
"""Pull completed training results and the 512-visit leaderboard over SSH."""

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
GEN_FILES = ('selfplay.log', 'train.log', 'train_metrics.csv',
             'arena_vs_parent.log', 'arena_vs_parent.json')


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

    run = PurePosixPath(run)
    local_run = Path('runs/training') / run.name
    history = local_run / 'generations.jsonl'
    board_data, ledger_data, markdown = (read(shared(path)) for path in (TABLE, LEDGER, MARKDOWN))
    history_data = read(run / history.name)
    records = [json.loads(line) for line in history_data.splitlines() if line.strip()]
    synced = set()
    if (REPO / history).exists():
        local = [json.loads(line) for line in (REPO / history).read_text(encoding='utf-8').splitlines()
                 if line.strip()]
        if local != records[:len(local)]:
            raise ValueError('local generation history differs from the server')
        synced = {record['gen'] for record in local}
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
    for record in records:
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
        if gen in synced and ((REPO / weight).exists() or gen == 'gen_000'):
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
        if not (REPO / weight).exists() or not (REPO / report).exists():
            downloaded += pull_weight(client, sftp, run / gen / 'models' / weight.name,
                                      REPO / weight)
            updated[report] = report_data
            for filename in GEN_FILES:
                try:
                    updated[target_dir / filename] = read(run / gen / filename)
                except FileNotFoundError:
                    continue

    files = {history: history_data, TABLE: board_data, LEDGER: ledger_data, MARKDOWN: markdown}
    if any(read(run / path.name if path == history else shared(path)) != data
           for path, data in files.items()):
        raise ValueError('server published new results during sync; run sync again')
    for path, data in (updated | files).items():
        target = REPO / path
        if not target.exists() or target.read_bytes() != data.encode('utf-8'):
            atomic_write(target, data)
    print(f'Synced through {records[-1]["gen"]}. New models: {downloaded}. Players: {len(names)}.')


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
