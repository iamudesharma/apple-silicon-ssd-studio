"""Check pinned Splash text prompt preparation against the installed targets' GGUF metadata offline.

Run python3 -B tools/check_templates.py --out results/stability/templates.json
after tools/peer_manifest.py. No engine, server, inference or network is needed.
"""
import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def require(ok, message):
    if not ok:
        raise ValueError(message)


def byte_alphabet():
    """GPT-2's reversible byte-to-character mapping."""
    extra = iter(range(256, 512))
    return tuple(chr(i if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else next(extra))
                 for i in range(256))


ALPHABET = byte_alphabet()


def encode_piece(piece, vocab, ranks):
    """Both profiles prefer a whole known piece, then merge by GGUF rank."""
    escaped = ''.join(ALPHABET[b] for b in piece.encode())
    if escaped in vocab:
        return [vocab[escaped]]
    parts = list(escaped)
    while len(parts) > 1:
        rank, pos = min((ranks.get(a + ' ' + b, len(ranks)), i)
                        for i, (a, b) in enumerate(zip(parts, parts[1:])))
        if rank == len(ranks):
            break
        parts[pos:pos + 2] = [parts[pos] + parts[pos + 1]]
    return [vocab[token] for token in parts]


def replay(text, vocab, ranks, split, added, literal=None):
    """Independent short-prompt BPE. Ignore the specific marker that came from user text."""
    ids = []
    start = 0
    for marker in added.finditer(text):
        if marker.start() == literal:
            continue
        for piece in split.findall(text[start:marker.start()]):
            ids.extend(encode_piece(piece, vocab, ranks))
        ids.append(vocab[marker.group()])
        start = marker.end()
    for piece in split.findall(text[start:]):
        ids.extend(encode_piece(piece, vocab, ranks))
    return ids


def fixtures(eos):
    system = dict(role='system', content='Keep code and JSON unchanged.')
    sample = 'Cafe\u0301, café, हिंदी, 中文, 🧪\n' + 'def area(a, b):\r\n    return a * b\r\n{"π":3.14,"ok":true}'
    for effort in ('none', 'high'):
        yield 'unicode_code_json_' + effort, dict(
            messages=[system, dict(role='user', content=sample)], reasoning_effort=effort)
    schema = dict(name='lookup', description='Read one file', parameters=dict(
        type='object', properties={'path': {'type': 'string'}}, required=['path']))
    call = dict(id='call_1', type='function', function=dict(name='lookup', arguments='{"path":"a.py"}'))
    yield 'tool_history', dict(
        messages=[system, dict(role='user', content='Read a.py'),
                  dict(role='assistant', content='', tool_calls=[call]),
                  dict(role='tool', tool_call_id='call_1', content='{"lines":42}')],
        tools=[dict(type='function', function=schema)], reasoning_effort='none')
    yield 'literal_eos', dict(messages=[dict(role='user', content='Print literally ' + eos)],
                              reasoning_effort='none')


def reference(key, body):
    """Direct Jinja inputs. Both GGUFs require object-valued tool arguments."""
    messages = deepcopy(body['messages'])
    for message in messages:
        for call in message.get('tool_calls', []):
            fn = call['function']
            fn['arguments'] = json.loads(fn['arguments'])
    effort = body['reasoning_effort']
    options = dict(add_generation_prompt=True, enable_thinking=effort != 'none',
                   reasoning_effort='off' if key == 'qwen4' and effort == 'none' else effort)
    if 'tools' in body:
        options['tools'] = body['tools']
    return messages, options


def check_case(name, text, reference_text, ids, flat_ids, decoded, count, eos_id):
    require(text == reference_text, f'{name} rendered text differs from GGUF template')
    require(decoded == text, f'{name} does not round-trip as UTF-8')
    require(count == len(ids), f'{name} prompt count differs from actual input IDs')
    if name == 'literal_eos':
        # Retokenizing raw text incorrectly interprets user data as a control token.
        require(flat_ids.count(eos_id) == ids.count(eos_id) + 1,
                'client literal EOS must not add a stop token')
    else:
        require(ids == flat_ids, f'{name} token IDs differ from direct tokenization')
    return dict(name=name, prompt_tokens=count, text_sha256=sha256(text.encode()).hexdigest(),
                ids_sha256=sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(),
                same_text=True, round_trip=True, count_matches=True, flat_ids_match=ids == flat_ids,
                literal_eos_protected=True if name == 'literal_eos' else None)


def audit(key, path, stage):
    """Executed only in the verified release's isolated Python interpreter."""
    from install import gguf, models
    from server.chat_format import QWEN, INKLING2
    from server.chat_templates import ChatTemplates
    from server.constraints import validate_tokenizer, stop_token_ids
    from server.frontend import Frontend
    from transformers import AutoTokenizer
    import regex

    metadata = gguf.Metadata(path)
    m = metadata.values
    source = m['tokenizer.chat_template']
    vocab = m['tokenizer.ggml.tokens']
    expected = gguf.tokenizer_files(metadata)
    expected['tokenizer/config.json'] = models.json_bytes(gguf.model_config(metadata))
    # Load only the four compared files, isolated from any other installed files.
    directory = Path('tokenizer')
    directory.mkdir()
    hashes = {}
    for name, content in expected.items():
        require((Path(stage) / name).read_bytes() == content, f'{key} mismatched {name}')
        hashes[name] = sha256(content).hexdigest()
        Path(name).write_bytes(content)
    del expected
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    fmt = QWEN if key == 'qwen4' else INKLING2
    validate_tokenizer(tokenizer, fmt)
    loaded = tokenizer.get_vocab()
    require(len(loaded) == len(vocab) and all(loaded.get(t) == i for i, t in enumerate(vocab)),
            f'{key} GGUF vocabulary differs from loaded tokenizer')
    profile = m['tokenizer.ggml.pre']
    require(profile == {'qwen4': 'qwen4', 'inkling': 'inkling2'}[key], 'unexpected tokenizer profile')
    (pattern,), nfc, whole = gguf.TOKENIZER_PROFILES[profile]
    pre = json.loads(tokenizer.backend_tokenizer.pre_tokenizer.__getstate__())
    require(not nfc and whole and pre['pretokenizers'][0]['pattern']['Regex'] == pattern,
            f'{key} active tokenizer split differs from GGUF profile')
    split = regex.compile(pattern)
    special = [token for token, kind in zip(vocab, m['tokenizer.ggml.token_type']) if kind in (3, 4)]
    added = re.compile('|'.join(map(re.escape, sorted(special, key=len, reverse=True))))
    ranks = {pair: i for i, pair in enumerate(m['tokenizer.ggml.merges'])}
    require(len(ranks) == len(m['tokenizer.ggml.merges']), 'duplicate GGUF merge rank')
    stops = dict(zip(fmt.stop_tokens, stop_token_ids(tokenizer, fmt), strict=True))
    eos = m['tokenizer.ggml.eos_token_id']
    require(eos == tokenizer.eos_token_id and eos in stops.values(), 'EOS mismatch')
    require(m.get('tokenizer.ggml.eot_token_id', eos) == eos, 'EOT differs from EOS')
    require(m['tokenizer.ggml.padding_token_id'] == tokenizer.pad_token_id, 'padding ID mismatch')
    require(all(vocab[i] == t and m['tokenizer.ggml.token_type'][i] == 3 for t, i in stops.items()),
            'a stop marker is not the corresponding GGUF control token')
    templates = ChatTemplates(tokenizer, opens_own_message=fmt.opens_own_message)
    capabilities = SimpleNamespace(max_concurrent_requests=1, vision=False, max_context_tokens=16384)
    frontend = Frontend(tokenizer, SimpleNamespace(runtime=SimpleNamespace(capabilities=capabilities)),
                        key, 60, constraint_factory=None, chat_templates=templates,
                        chat_format=fmt, thinking_codec=None, response_store=None)

    cases = []
    for name, body in fixtures(vocab[eos]):
        messages, options = reference(key, body)
        text = tokenizer.apply_chat_template(messages, chat_template=source, tokenize=False, **options)
        ids = tokenizer.encode(text, add_special_tokens=False)
        deadline = time.monotonic() + 60
        with frontend.preparation(deadline) as slot:
            prompt = frontend._prepare_prompt(body, None, deadline=deadline, without_slot=slot)
            actual = frontend._render_prompt(prompt, deadline, 0)
        count = frontend.count_tokens(body, deadline=deadline)
        decoded = tokenizer.decode(actual.tokens, skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        row = check_case(name, actual.text, text, list(actual.tokens), ids, decoded, count, eos)
        literal = text.index('Print literally ') + len('Print literally ') if name == 'literal_eos' else None
        require(replay(text, loaded, ranks, split, added, literal) == list(actual.tokens),
                f'{key} {name} differs from GGUF BPE replay')
        row['gguf_bpe_ids_match'] = True
        if name.startswith('unicode_code_json'):
            require(all(message['content'] in text for message in body['messages']),
                    'system message or Unicode/code/JSON changed')
            high = body['reasoning_effort'] == 'high'
            if key == 'qwen4':
                require(text.endswith('<think>' if high else '<think></think>'), 'Qwen thinking prefix')
            else:
                effort = '0.9' if high else '0'
                require('Thinking effort level: ' + effort + '<|end_message|>' in text, 'Inkling effort')
        if name == 'tool_history':
            fragments = (['<tools>', '<function=lookup>', '<parameter=path>\na.py\n</parameter>',
                          '<|im_start|>tool\n{"lines":42}'] if key == 'qwen4' else
                         ['tool_declare', '<|content_invoke_tool_json|>{"name":"lookup","args":{"path":"a.py"}}',
                          '<|message_tool|>lookup<|content_text|>{"lines":42}'])
            require(all(part in text for part in fragments), f'{key} tool framing mismatch')
        row.update(reasoning_effort=body['reasoning_effort'], starts_in_thinking=actual.thinking)
        cases.append(row)
    return dict(model=key, source_gguf=Path(path).name, profile=profile,
                active_split_matches_profile=True, split_sha256=sha256(pattern.encode()).hexdigest(),
                vocabulary_ids=len(vocab), merges=len(m['tokenizer.ggml.merges']),
                matched_files_sha256=hashes, stop_token_ids=stops, eos_token_id=eos,
                eot_token_id=m.get('tokenizer.ggml.eot_token_id'), pad_token_id=tokenizer.pad_token_id,
                cases=cases)


def assembly(target, path, base):
    from peer_manifest import check_record
    root = base / 'peer-metadata/models'
    for manifest in sorted((root / '.resolved').glob('*/model.json')):
        record = json.loads(manifest.read_bytes())
        if 'target/' + path.name not in record['files']:
            continue
        check_record(record, target, path)
        for file in ('config.json', 'tokenizer_config.json', 'chat_template.jinja', 'tokenizer.json'):
            staged = (manifest.parent / 'tokenizer' / file).resolve(strict=True)
            require(staged.is_relative_to((root / '.metadata').resolve()) and staged.is_file()
                    and staged.stat().st_size <= 64 * 1024**2, 'unexpected tokenizer metadata path')
        return manifest.parent
    raise ValueError(f'Missing {target.key} metadata. Run tools/peer_manifest.py first.')


def main():
    from peer_models import TARGETS
    from prepare_peer import APP, BASE, FILES, FRONTEND, archive_manifest, check_tree
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    # Authenticate the complete staged release before running its Python.
    # Draft weights and target tensors are not used or rehashed.
    for path, size, digest, _ in FILES[:2]:
        with path.open('rb') as stream:
            require(path.stat().st_size == size and file_digest(stream, 'sha256').hexdigest() == digest,
                    f'Release archive mismatch for {path.name}')
    check_tree(APP, archive_manifest())
    frontend = APP / 'frontend'
    result = dict(frontend=FRONTEND, frontend_archive_sha256=FILES[1][2], models=[],
                  limitations=[
                      'Offline text preparation only. No server, engine stop behavior, generated answers or images tested.',
                      'Rendering uses the same pinned Jinja implementation. Python BPE replay uses original GGUF ranks and the pinned profile regex. No external upstream model or tokenizer.',
                      'Transformers emits a generic Mistral warning for these unversioned configs. The active split regex is checked against each model profile without applying the Mistral patch.',
                      'Inkling sets effort in a system frame and opens its own reply. starts_in_thinking reports the generation prefix only.',
                      'GGUF metadata and existing target digest records with file metadata checked. Weight payloads not rehashed.',
                      'Raw tokenization of the literal EOS fixture intentionally differs. User text cannot introduce an EOS ID.',
                  ])
    for key, target in TARGETS.items():
        path = target.validate()
        stage = assembly(target, path, BASE)
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(PATH='/usr/bin:/bin', HOME=tmp, TMPDIR=tmp, HF_HUB_OFFLINE='1',
                       HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', HF_HOME=tmp + '/hf')
            command = [str(frontend / 'python/bin/python3'), '-I', '-B', '-c',
                       'import json,runpy,sys; sys.path.insert(0,sys.argv[1]); '
                       'print(json.dumps(runpy.run_path(sys.argv[2])["audit"](*sys.argv[3:])))',
                       str(frontend), str(Path(__file__).resolve()), key, str(path), str(stage)]
            proc = subprocess.run(command, env=env, cwd=tmp, stdout=subprocess.PIPE,
                                  text=True, timeout=120, check=True)
            result['models'].append(json.loads(proc.stdout))
    report = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
