#!/usr/bin/env python3
"""Complete a self-play run from its saved SYSELF7 batches and merge the result."""

import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from train_model import MAGIC7, V7_DTYPE


def read_batch(path):
    with path.open('rb') as handle:
        header = handle.read(20)
    if len(header) < 20 or header[:8] != MAGIC7:
        raise ValueError(f'invalid SYSELF7 header: {path}')
    version, rows = struct.unpack_from('<II', header, 8)
    if version != 7 or not rows or path.stat().st_size != 20 + rows * V7_DTYPE.itemsize:
        raise ValueError(f'incomplete SYSELF7 shard: {path}')
    data = np.memmap(path, mode='r', dtype=V7_DTYPE, offset=20, shape=(rows,))
    return header, data, np.unique(data['game'])


def collect(directory, name, total, batch_size):
    full = directory / f'{name}.bin'
    if full.exists():
        try:
            header, data, ids = read_batch(full)
        except ValueError as error:
            print(f'Skipping {error}', flush=True)
        else:
            if not np.array_equal(ids, np.arange(total)):
                raise ValueError(f'unexpected game IDs in {full}')
            return [(header, data)], total
    seen = set()
    shards = []
    for path in sorted(directory.glob(f'{name}.part*.bin')):
        try:
            header, data, ids = read_batch(path)
        except ValueError as error:
            print(f'Skipping {error}', flush=True)
            continue
        start = int(re.search(r'\.part(\d+)\.bin$', path.name)[1]) * batch_size
        stop = min(total, start + batch_size)
        if not np.array_equal(ids, np.arange(start, stop)) or seen.intersection(ids):
            raise ValueError(f'unexpected game IDs in {path}')
        seen.update(ids.tolist())
        shards.append((header, data))
    return shards, len(seen)


def merge(output, groups):
    shards = [shard for group, _ in groups for shard in group]
    header = shards[0][0]
    if any(other[16:] != header[16:] for other, _ in shards):
        raise ValueError('incompatible shard rules')
    rows = sum(len(data) for _, data in shards)
    staged = output.with_suffix('.merge.tmp')
    offset = 0
    with staged.open('wb') as handle:
        handle.write(header[:12] + struct.pack('<I', rows) + header[16:])
        for group, _ in groups:
            last = -1
            for _, data in group:
                for start in range(0, len(data), 8192):
                    block = data[start:start + 8192].copy()
                    last = max(last, int(block['game'].max()))
                    block['game'] += offset
                    block.tofile(handle)
            offset += last + 1
    staged.replace(output)


def main(command):
    def index(option):
        return command.index(option) + 1

    total = int(command[index('--games')])
    batch_size = int(command[index('--batch-games')])
    output = Path(command[index('--out')])
    attempts = output.parent / 'continuation'
    attempts.mkdir(exist_ok=True)
    if output.exists():
        return 0
    groups = [collect(output.parent, output.stem, total, batch_size)]
    prior_attempts = sorted(attempts.glob('attempt-*'))
    for attempt in prior_attempts:
        count_file = attempt / 'games.txt'
        if not count_file.is_file():
            continue  # Interrupted before the child was started.
        requested = int(count_file.read_text())
        groups.append(collect(attempt, output.stem, requested, batch_size))
    kept = sum(count for _, count in groups)
    if not 0 < kept <= total:
        raise ValueError(f'expected saved games, found {kept}/{total}')
    print(f'continuation preserved={kept}/{total}, remaining={total - kept}', flush=True)
    if kept < total:
        count = total - kept
        attempt_number = len(prior_attempts) + 1
        attempt = attempts / f'attempt-{attempt_number:04d}'
        attempt.mkdir()
        staged = attempt / 'games.tmp'
        staged.write_text(str(count))
        staged.replace(attempt / 'games.txt')
        command[index('--games')] = str(count)
        command[index('--out')] = str(attempt / output.name)
        command[index('--seed')] = str(int(command[index('--seed')]) + 104729 * attempt_number)
        status = subprocess.run(command, check=False).returncode
        if status:
            return status
        groups.append(collect(attempt, output.stem, count, batch_size))
    if sum(count for _, count in groups) != total:
        raise ValueError('self-play did not produce all requested games')
    merge(output, groups)
    print(f'continuation merged {total} games into {output}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
