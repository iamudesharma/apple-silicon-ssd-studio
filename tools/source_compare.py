"""Pool source-review results and check that changing the budget did not change the prompts."""
import argparse
import json
from pathlib import Path
import re

from compare import check
from context_bench import POLICY_NUMBERS
from context_report import report
from workload_report import expert_host_steps, validated


def review_numbers(first):
    # Report a secondary score that tolerates enclosing emphasis. Keep the original
    # exact first-line check even if these three values are correct.
    match=re.fullmatch(r'(\*\*|`|)(\d+ *, *\d+ *, *\d+)\1',first.strip())
    return bool(match and match[2].replace(' ','')==POLICY_NUMBERS)


def compare(paths):
    baseline=None
    comparisons=[]
    for path in paths:
        capture=validated(path)
        check(capture.get('source_review') and capture.get('completed'),'missing source review')
        rows=capture['runs']
        signature=[(r['planned_tokens'],r['payload']) for r in rows]
        if baseline is None:
            baseline=signature
        check(signature==baseline,'source prompts or sampling changed')
        data=report(path)
        rates=list(data['rows'].values())
        steps=sum(r['decode_steps'] for r in rates)
        seconds=sum(r['decode_steps']/r['generation_tps'] for r in rates)
        duration=sum(r['wall_s'] for r in rates)
        for record,item in zip(rows,rates):
            item.update(numbers_correct=review_numbers(item['first_line']),
                        pressure_after=record['after']['memory_pressure'],
                        thermal_after=record['after']['thermal_state'],
                        slots_after=record['after']['streamed_experts']['slots'])
        data.update(decode_steps=steps,pooled_generation_tps=steps/seconds,
                    output_per_wall_s=sum(r['output_tokens'] for r in rates)/duration,
                    decode_s=seconds,wall_s=duration,
                    decode_expert_host_per_step=expert_host_steps(rows),
                    exact_first_lines=sum(r['exact'] for r in rates),
                    numbers_correct=sum(r['numbers_correct'] for r in rates),
                    length_limited=sum(r['finish_reason']=='length' for r in rates))
        comparisons.append(data)
    return comparisons


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('captures',nargs='+',type=Path)
    print(json.dumps(compare(p.parse_args().captures),indent=2))
