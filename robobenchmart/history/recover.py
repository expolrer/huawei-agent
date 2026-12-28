"""List and reconstruct archived RoboBenchMart Python sources using the standard library."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = HERE / 'versions'


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def source(rel):
    path = (ROOT / rel).resolve()
    if ROOT not in path.parents or path.suffix != '.py':
        raise ValueError(rel)
    return path.read_text(encoding='utf-8')


def versions(path):
    doc = json.loads(path.read_text(encoding='utf-8'))
    previous = source(doc['base'])
    code = doc['sha256']
    if digest(previous) != code:
        raise ValueError(f"{doc['base']} changed. Use the matching archive revision.")
    for item in doc['versions']:
        if 'file' in item:
            body = source(item['file'])
        else:
            if item['from'] != code:
                raise ValueError(f'Incorrect predecessor in {path}')
            lines = previous.splitlines(keepends=True)
            for start, length, replacement in reversed(item['edits']):
                if not (0 <= start <= start + length <= len(lines)):
                    raise ValueError(f'Invalid edit in {path}')
                lines[start:start + length] = [replacement]
            body = ''.join(lines)
            previous = body
            code = item['sha256']
        if digest(body) != item['sha256']:
            raise ValueError(f"Corrupt snapshot {item['sha256']} in {path}")
        yield item, body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', nargs='?', help='e.g. short_bottle_trial96.py')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--sha', help='at least 8 leading characters of the published SHA-256')
    parser.add_argument('--output', type=Path, help='new path outside this archive')
    args = parser.parse_args()
    if args.verify:
        paths = sorted(HISTORY.glob('*.py.json'))
        if not paths:
            parser.error('No snapshots found')
        count = recovered = 0
        for path in paths:
            for item, _ in versions(path):
                count += 1
                recovered += 'edits' in item
        print(f'Verified {count} snapshots across {len(paths)} modules, including {recovered} additional versions.')
        return
    if not args.module or Path(args.module).name != args.module:
        parser.error('Specify a module name or --verify')
    path = HISTORY / (args.module + '.json')
    if not path.is_file():
        parser.error('Module not present in versions')
    matches = []
    for item, body in versions(path):
        if not args.sha:
            print(item['sha256'], json.dumps(item['observed'], ensure_ascii=False))
        elif item['sha256'].startswith(args.sha):
            matches.append(body)
    if args.sha:
        if len(args.sha) < 8 or len(matches) != 1 or not args.output:
            parser.error('Provide an unambiguous --sha prefix and a new --output path')
        if ROOT in args.output.resolve().parents:
            parser.error('Choose a path outside the archive')
        with args.output.open('xb') as stream:
            stream.write(matches[0].encode('utf-8'))


if __name__ == '__main__':
    main()
