import csv, io, math, subprocess

# Floating-point cross-checks can differ in their last digits across processors.
allowed = {
    'results/block.csv': {'observed'},
    'shared-inputs/results/replay.csv': {'centers_max', 'boundary_max'},
}
changed = subprocess.check_output(['git', 'diff', '--name-only', '-z']).decode().split('\0')
changed = [p for p in changed if p]
for path in changed:
    if path not in allowed:
        subprocess.run(['git', 'diff', '--', path])
        raise SystemExit(f'Unexpected change: {path}')
    before = subprocess.check_output(['git', 'show', f':{path}']).decode()
    with open(path, newline='', encoding='utf-8') as f:
        after = f.read()
    a = list(csv.DictReader(io.StringIO(before)))
    b = list(csv.DictReader(io.StringIO(after)))
    ah = next(csv.reader(io.StringIO(before)))
    bh = next(csv.reader(io.StringIO(after)))
    assert ah == bh and len(a) == len(b), path
    for old, new in zip(a, b):
        assert old.keys() == new.keys(), path
        for key in old:
            if old[key] == new[key]:
                continue
            assert key in allowed[path], (path, key, old[key], new[key])
            assert math.isclose(float(old[key]), float(new[key]), rel_tol=1e-12, abs_tol=1e-12), (path, key, old[key], new[key])
    print(f'{path}: only negligible floating-point differences')
    subprocess.run(['git', 'checkout', '--', path], check=True)
status = subprocess.check_output(['git', 'status', '--porcelain']).decode()
if status:
    print(status)
    raise SystemExit('Unexpected working tree changes')
