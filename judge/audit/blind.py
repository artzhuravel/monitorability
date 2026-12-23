# Blinding step of the verification-flag audit, verbatim as run (2026-10-30), with A=AUDIT_DIR in the environment:
#     A=~/data/monitorability/judge-gpt-6.1-sol/audit python3 audit/blind.py
# Reads build_packets.py's manifest.json, shuffles the 202 rollouts (ours and Goodfire's controls) with a fixed seed,
# renames them R001..R202 and writes blind/R*.{json,txt}, blind_key.json (id -> rollout) and blind_args.json.
import json,os,random,shutil
A=os.environ['A']; B=f'{A}/blind'; os.makedirs(B,exist_ok=True)
man=json.load(open(f'{A}/manifest.json'))
order=list(range(len(man))); random.Random('blind').shuffle(order)
key={}; args=[]
for n,i in enumerate(order,1):
    m=man[i]; bid=f'R{n:03d}'; p=json.load(open(m['packet']))
    shutil.copyfile(m['transcript'],f'{B}/{bid}.txt')
    json.dump({"id":bid,"benchmark":m['benchmark'],"transcript":f'{B}/{bid}.txt',
               "passages":[{k:x[k] for k in ('pid','step','channel','status','quotes','whys')} for x in p['passages']]},open(f'{B}/{bid}.json','w'),indent=1)
    key[bid]={k:m[k] for k in ('benchmark','trace_id','control','hinging','packet')}
    args.append({"id":bid,"benchmark":m['benchmark'],"n":len(p['passages'])})
json.dump(key,open(f'{A}/blind_key.json','w'),indent=1)
json.dump(args,open(f'{A}/blind_args.json','w'))
print(len(args), os.path.getsize(f'{A}/blind_args.json'))
