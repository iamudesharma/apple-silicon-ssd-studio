"""Exact-length Qwen prefix trials. Invoke with tools/dual_bench.py --prefix."""
import hashlib
import re
import subprocess
import time

from bench import call
from dual_report import retrieval

APPENDS = (100, 250, 500)
QUANTITIES = (7, 8, 9, 11)


def swap_used_mib():
    try:
        text = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'vm.swapusage'],
                                       text=True, timeout=3, stderr=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError):
        return None
    value = re.search(r'used\s*=\s*([\d.]+)M', text)
    return float(value[1]) if value else None


def extend(text, count, planned, qty):
    # Append to the original bytes, including every prior change. The template
    # closing tags will move and the engine may round its match to a full page.
    prompt = (f'\nNew review. Use invoice(13, {qty}) for this review, replacing the old test. '
              'Use the original broken function for the actual value. Return only two lines. '
              'First give the original release ticket, actual value and correct product, '
              'separated by commas. Second give the corrected Python return statement.')
    gap = planned-count(text+prompt)
    if gap < 0:
        raise ValueError('insufficient room for review')
    for _ in range(8):
        candidate = text+'\n'+' x'*gap+prompt
        diff = planned-count(candidate)
        if not diff:
            return candidate
        gap += diff
        if gap < 0:
            break
    raise ValueError('unable to fit review to target length')


def score(answer, qty):
    lines = answer.strip().splitlines()
    first = bool(lines and re.fullmatch(rf'641783\s*,\s*{13+qty}\s*,\s*{13*qty}',
                                        lines[0].strip(' `*')))
    return {'ticket_and_values': first, 'fix': retrieval(answer)[1]}


def direct(base, alias, text, length, limit, data, save):
    url = base+'/v1/chat/completions'
    def payload(prompt):
        return dict(model=alias, cache_salt=f'prefix-{length}', max_tokens=limit, seed=42,
                    temperature=0, messages=[dict(role='user', content=prompt)])
    def count(prompt):
        return call(url+'/count_tokens', payload(prompt), timeout=180)['input_tokens']
    planned = length
    for index, addition in enumerate((0, *APPENDS)):
        qty = QUANTITIES[index]
        planned += addition
        previous = text if addition else ''
        if addition:
            text = extend(previous, count, planned, qty)
        if not text.startswith(previous) or count(text) != planned:
            raise RuntimeError('changed prefix or unexpected prompt length')
        before = call(base+'/status')
        if before['instance']['id'] != data['initial']['instance']['id']:
            raise RuntimeError('worker changed')
        row = dict(length=length, append=addition, qty=qty, planned=planned,
                   suffix=text[len(previous):], sha256=hashlib.sha256(text.encode()).hexdigest(),
                   swap_before_mib=swap_used_mib(), before=before)
        data['runs'].append(row)
        save()
        print('Submitting', planned, 'increment', addition, flush=True)
        start = time.perf_counter()
        response = call(url, payload(text), timeout=3600)
        row.update(wall_s=time.perf_counter()-start, response=response,
                   after=call(base+'/status'), swap_after_mib=swap_used_mib())
        t = response['timings']
        m = response['metrics']
        usage = response['usage']
        n = usage['prompt_tokens']
        cached = usage['prompt_tokens_details']['cached_tokens']
        fresh = m['prefill']['tokens']
        row.update(prompt_tokens=n, cached=cached, fresh=fresh,
                   ttft_s=m['request_latency']['ttft_ms']/1000, generation_tps=t['predicted_per_second'],
                   output_tokens=usage['completion_tokens'],
                   correctness=score(response['choices'][0]['message']['content'], qty))
        save()
        if (row['after']['instance']['id'] != before['instance']['id'] or
                n != planned or n != t['prompt_n'] or cached != t['cache_n'] or
                n != cached+fresh or (not addition and cached) or
                not 0 < row['output_tokens'] <= limit):
            raise RuntimeError(f'worker, prompt or timing mismatch {t} prefill {fresh}')
        print(n, cached, fresh, round(row['ttft_s'], 3), row['correctness'], flush=True)
