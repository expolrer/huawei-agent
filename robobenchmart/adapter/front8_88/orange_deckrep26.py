"""Repeat the seated orange development cohort in fresh processes, never as holdout."""
from pathlib import Path
import hashlib

base = Path('depthO26.OqJj8ny4/orange_deckbase26.py').read_bytes()
assert __debug__ and hashlib.sha256(base).hexdigest() == '89ce286996c7b5fa12dbccec6b58df36b5606610dda2aeb7b06d46b068e5c0ef'
report = Path('orange_deckbase26/results.json').read_bytes()
assert hashlib.sha256(report).hexdigest() == '5546087d4ff3838eac50bd007538921ad5b76340fd6cdbb7c1913a8efbec8c1a'
source = base.replace(b'orange_deckbase26', b'orange_deckrep26')
exec(compile(source, __file__, 'exec'))
