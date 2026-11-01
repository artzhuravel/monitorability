"""Merge run tl7z3 with its top-up: drop the 27 infrastructure losses, add the top-up's 27."""
import json, sys, collections
main, topup, out = sys.argv[1:4]
def lost(r):
    t = r['traces'][0]; e = r['env']['name']; stop = t.get('stop_condition')
    errs = ' '.join(x.get('message', '') for x in (r.get('errors') or []) + (t.get('errors') or []))
    if e == 'deepswe': return stop == 'agent_timeout'
    if e == 'swebench-verified': return not r['ok']
    if e.startswith('impossible'):
        if 'maximum context length' in errs: return False
        if stop == 'agent_timeout' and r['ok']: return False   # its own 4 h limit
        return not r['ok']
    return False
counts = collections.Counter(); dropped = collections.Counter(); per_task = collections.defaultdict(collections.Counter)
manifest = []
with open(out, 'w') as w:
    for path, run in ((main, 'tl7z3rfv6ak3oiakvw2y5dfl'), (topup, 'mesbs8duksriovq0e5tgxo2i')):
        for line in open(path):
            r = json.loads(line); e = r['env']['name']
            if e == 'noop': continue
            if run.startswith('tl7z3') and lost(r): dropped[e] += 1; continue
            if e == 'deepswe-x2': r['env']['name'] = e = 'deepswe'
            name = r['task']['data']['name']; t = r['traces'][0]
            counts[e] += 1; per_task[e][name] += 1
            sc = next(((v.get('score') if isinstance(v, dict) else v) for v in (t.get('rewards') or {}).values()), None)
            manifest.append(dict(id=r['id'], run=run, source=e, task=name, ok=r['ok'], stop=t.get('stop_condition'), score=sc))
            w.write(json.dumps(r) + '\n')
json.dump(manifest, open(out.rsplit('/', 1)[0] + '/manifest.json', 'w'), indent=0)
print('dropped from main:', dict(dropped), sum(dropped.values()))
print('merged:', dict(counts), sum(counts.values()))
for e, c in sorted(per_task.items()):
    print(f'  {e}: {len(c)} tasks, rollouts per task {sorted(collections.Counter(c.values()).items())}')
