"""Read back the pilot against the source before starting the formal experiment."""
import json
from pathlib import Path
import os

from common import is_equiv, last_boxed, read_jsonl
from rewrite_matched import bounds

root = Path(__file__).resolve().parent
ordered = sorted((r for r in read_jsonl(Path(os.environ["MATCH_PROJECT"]) / "data/problems.jsonl")
                  if r["split"] == "pool"), key=lambda r: r['tokens']['short'])
refs = [ordered[(2*i+1)*len(ordered)//32] for i in range(16)]
rows = [r for f in sorted((root / 'pilot').glob('*.jsonl')) for r in read_jsonl(f)]
assert [r['id'] for r in rows] == [r['id'] for r in refs]
kept = []
for r, ref in zip(rows, refs):
    if r['rewrite'] is None:
        continue
    low, high = bounds(ref)
    assert low <= r['tokens'] <= high and is_equiv(ref['answer'], last_boxed(r['rewrite']))
    assert r['target'] == ref['tokens']['short'] and r['attempts'][-1]['finished']
    kept.append(r)
print(json.dumps(dict(n=len(rows), accepted=len(kept), tokens=sum(r['tokens'] for r in kept),
     target=sum(r['target'] for r in kept))), flush=True)
if len(kept) < len(refs) // 2:
    raise RuntimeError("Fewer than half the pilot items matched. Review length feedback before scaling.")
