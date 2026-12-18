"""Regrade unchanged fidelity captures and compare identical requests across two engines."""
import argparse
import hashlib
import json
from pathlib import Path

from coding_cases import CASES
from fidelity import grade


def capture(path):
    data=path.read_bytes()
    s=json.loads(data)
    if len(s['models'])!=1:
        raise ValueError('use single-model captures')
    model,session=next(iter(s['models'].items()))
    if not session['completed'] or session['errors'] or session['skipped']:
        raise ValueError('incomplete capture')
    by_name={}
    counts={}
    for row in session['rows']:
        name=row['name']
        if name in by_name or row['payload']['model']!=model:
            raise ValueError('duplicate row or wrong model')
        task=None
        if '.' in name:
            variant,case,turn=name.split('.')
            task=CASES[case][int(turn)-1]
        result=grade(row['response'],model,row.get('expected'),task,name)
        if task:
            counts.setdefault(variant,{}).setdefault(case,[]).append(result['passed'])
        by_name[name]=(row,result)
    coding={}
    for variant,cases in counts.items():
        if set(cases)!=set(CASES) or any(len(flags)!=len(CASES[key]) for key,flags in cases.items()):
            raise ValueError('missing coding turn')
        outcome={case:all(flags) for case,flags in cases.items()}
        coding[variant]=dict(correct=sum(outcome.values()),cases=outcome)
    return by_name,dict(path=str(path),source_sha256=hashlib.sha256(data).hexdigest(),coding=coding,
        results={key:result['status'] for key,(_,result) in by_name.items()})


def compare(paths):
    parsed=[capture(p) for p in paths]
    result=dict(checker='coding-v4',captures=[record for _,record in parsed])
    if len(paths)==1:
        return result
    first,last=[rows for rows,_ in parsed]
    if first.keys()!=last.keys():
        raise ValueError('unmatched test sets')
    pairs={}
    for name in first:
        a,b=first[name][0],last[name][0]
        q,r=[{k:v for k,v in row['payload'].items() if k!='cache_salt'} for row in (a,b)]
        if (q!=r or a.get('cached_tokens')!=0 or b.get('cached_tokens')!=0
                or a.get('deduplicated_tokens')!=0 or b.get('deduplicated_tokens')!=0):
            pairs[name]=dict(comparable=False)
            continue
        x,y=[row['response']['choices'][0] for row in (a,b)]
        def reply(choice):
            msg=choice['message']
            functions=[call.get('function') for call in msg.get('tool_calls') or []]
            return (choice['finish_reason'],msg.get('content'),msg.get('reasoning_content'),functions)
        pairs[name]=dict(comparable=True,equal=reply(x)==reply(y))
    result.update(pairs=pairs,comparable=sum(v['comparable'] for v in pairs.values()),
                  equal=sum(v.get('equal',False) for v in pairs.values()))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if len(args.files)>2:
        parser.error('provide one capture or a pair')
    data=compare(args.files)
    with args.out.open('x') as f:
        json.dump(data,f,indent=2)
        f.write('\n')
