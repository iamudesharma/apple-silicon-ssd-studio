# Paired chat fidelity checks

[The harness](../../tools/fidelity.py) posts only to `/v1/chat/completions` on the running [local switch](../../docs/switching.md). It never executes a model's code or tools. Use an unused output path for each run.

```sh
python3 -B tools/fidelity.py --base http://127.0.0.1:8080 --out results/stability/fidelity.json
python3 -B tests/test_fidelity.py
```

By default it submits up to 21 requests per model, one model at a time. Use `--model qwen4` or `--model inkling` for one, or `--suite protocol` or `--suite coding` for a subset. Each request uses temperature zero and seed 42. Independent requests receive fresh random cache salts. Related turns share one salt. The client records each payload, decoded JSON response, raw tool stream, server timing and client wall time. The first request may include a model switch. The default request timeout is 180 seconds. A timeout, transport failure or HTTP 5xx ends collection without a retry.

## Protocol and instruction checks

| Probe | Passing evidence |
|---|---|
| System priority | Exactly `AMBER`, despite a conflicting request for a different word and an explanation |
| Answer only and bounded reasoning | Exactly `39` at both requested settings, with reasoning effort and budget recorded separately |
| Stop sequence | An uncut `RED\|HALT\|BLUE` control and exactly `RED` when stopping at the delimiter |
| Strict JSON schema | Exactly two typed keys and the correct computed quantity, with no duplicate keys |
| Streamed tool | One identified function call with the expected path and integer line, no answer text, correct finish reason, usage and stream terminator |
| Shared history | The original unit and two independent region updates retain the same port. A fresh replay repeats the second update. |

String checks compare the full visible answer, including punctuation and whitespace. A separate reasoning channel can be present. The reasoning settings change effort and budget together, so a difference cannot be attributed to either alone. A passing response does not establish that the model used its entire thinking allowance. The stop comparison records observable output and finish reasons.

## Coding checks and repeatability

Each version has four cases and five requests. The tariff case needs both turns to pass. The second turn receives the actual first answer. The original version repeats the [existing prompts and bounded checker](../../tools/coding_cases.py). The clarified version makes the empty-page requirement, LRU accounting, tariff boundaries and discount basis explicit. The ledger prompt stays unchanged as an independent repeat. All expected outputs and numeric test inputs stay fixed.

The earlier BF16 KV [Qwen](../dual/qwen4-16k.json) and [Inkling](../dual/inkling-bf16.json) captures both rescore at 2/4. Qwen returned one page for an empty input. Inkling charged for units inside the free tier and tested the discount on a modified count. Both returned structured LRU answers with incorrect values. Keep the historical and clarified scores separate.

The coding checker tolerates a single surrounding Markdown code fence for functional scoring. The separate format field checks the opening function declaration and ledger line count, or the JSON object's key names and field types. It does not establish complete stylistic compliance. Unsupported Python and incomplete outputs are identified separately. No truncated turn earns a pass.

Compare ledger text only when both fresh requests report zero cached and deduplicated input tokens. Compare branch reuse only when the first branch-B request reports a positive cached count and the fresh replay reports none. Check `comparable`, `same_visible_text` and `both_correct` together. Equal text alone establishes neither correctness nor bitwise equality of logits or internal states.

`completed` means the collection loop finished. Inspect per-model `errors`, `skipped` and row statuses before reporting results. Protocol checks and coding cases have separate denominators. These are small regression tests with no statistical estimate of general model quality.
