# Coding qualification method

[release_coding.py](../../tools/release_coding.py) adds nine independent tasks to the existing four-case evaluation. The two suites have different prompts and denominators. Report both separately. This small sample measures behavior on these inputs only.

## Reproduction

Use Python 3.11 or later with SQLite and the existing local server. The following commands write new captures and refuse to overwrite existing ones. Run one model at a time. For guarded live qualification use the repository's [reliability runner](../../tools/reliability.py) with phase `coding` or `native-coding`. The direct client below assumes the guarded worker is already running.

```sh
python3 -B -Werror::ResourceWarning tests/test_release_coding.py -v
python3 -B tools/release_coding.py --base http://127.0.0.1:8080 --model qwen4 --out qwen-coding.json
python3 -B tools/release_coding.py --base http://127.0.0.1:8080 --model inkling --out inkling-coding.json
```

Request settings use temperature 0, seed 42 and a fixed completion limit per task. As in [bench.py](../../tools/bench.py), answer-only requests set the Inkling thinking budget to zero. Qwen uses its server's existing default. Each independent prompt receives a fresh salt. Only the tool follow-up shares a salt within the run. Independent requests with reported reuse fail measurement. The fixed `release-coding-v1` prompt digest is `3b5852db2c854de9ec19ceba0ef1216e6f0a20ecfda8ef1dfadb635135683771`. The [host tests](../../tests/test_release_coding.py) pin that digest and exercise reference answers, grading failures, tool history and adverse inputs.

## Grading

| Case | Required behavior |
| --- | --- |
| streak | Find the longest contiguous strictly increasing run in eight integer lists. |
| overlap_debug | Repair half-open interval intersection on seven inputs including disjoint and empty intervals. |
| typescript | Return a typed capacity function that clamps arithmetic to both bounds. Pass eight calls. |
| sql_totals | Return sorted account totals, preserving duplicate payments and accounts with no paid rows. |
| sql_debug | Select the latest successful run per job, excluding jobs with only failures. |
| two_file_fix | Supply exactly two Python source strings in JSON. Check both functions on six carts each. The second receives known correct line totals so each defect is independently visible. |
| trace | Return the exact printed line, including separators and no added text. |
| structured | Return the exact field set, types and event values as JSON without duplicate keys. |
| tool_debug | Stream one correctly typed lookup without commentary. Use the original call ID and the supplied log result to answer with the exact file and line. Both turns must pass. |

The Python tasks use the existing [bounded interpreter](../../tools/coding_cases.py). TypeScript uses a restricted typed signature and an arithmetic interpreter with safe integer bounds. Neither interpreter executes unrestricted generated source. TypeScript coverage excludes compilation and general runtime behavior. Each SQL query runs against two fresh in-memory SQLite datasets under a read-only authorizer, table and function allowlists, query and result limits, and a VM instruction budget. Sorted rows and types must match exactly. A solution outside the supported subset can fail the checks despite being valid in a full language runtime. Inspect the retained response, checks and failure reason before attributing a defect.

The two-file repair uses virtual files. The tool test reassembles the SSE call and returns an in-memory fixture only after matching the exact typed arguments. Model-selected paths and commands are never executed. Real workspace edits, client latency and OpenCode orchestration need separate integration evidence.

## Reading captures

Each capture stores the payload, response, reported counts, timings and grade after each turn. SSE rows also retain raw event text. A model earns a point only for a complete, correct case. Wrong choices, extra text on exact tasks, truncation and unsupported solutions do not earn points. `completed` means collection reached the end. Inspect `errors` and any `aborted` marker before quoting a score. Transport errors and HTTP 5xx stop collection. A prompt-time proxy in `ttft_source` cannot establish client-visible latency.

For two qualified native Qwen captures from the reliability runner, use the two directories containing `session.json` and `coding.json`. Run both with `--no-cache-prompt`, once with serial verification and once with DFlash2. Keep weights, context, KV settings, binary and memory profile fixed.

```sh
python3 -B tools/release_coding.py --compare SERIAL_DIR DFLASH_DIR --out parity.json
```

The comparison checks clean shutdown, session metadata, distinct salts, frozen requests, tool history, streamed reply reconstruction, recomputed grades, prompt counts and zero cached tokens even on the tool follow-up. Launch arguments must agree except for the port and DFlash2 toggle. One arm must run serially with no draft activity. The other must launch with DFlash2 and report actual proposals and verification steps on at least one turn. Check `drafted_turns` against `requests` to see how many responses exercised verification.

The comparison stores source hashes. It compares request payloads, full choices including reasoning and finish reasons, and usage. Only random salts and validated tool IDs are normalized in those fields. Response transport metadata and timings are outside output equality. A different request history makes `comparable` false. Unequal results yield a nonzero exit after writing the comparison. Invalid captures are rejected.

Identical wrong answers in matched runs establish a shared failure on those prompts. They cannot isolate quantization, prompt design, template behavior or a shared implementation defect. Different outputs warrant investigation even with equal pass counts. This check covers API-level parity, with no claim of logit, recurrent-state or all-token equivalence.
