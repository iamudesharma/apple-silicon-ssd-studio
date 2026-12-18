"""Optional single-worker Inkling timing probe. No release or trial files are edited.

Use --check-inputs before --build. Use --run followed by run_peer.py arguments
to collect a short isolated trace, then --summarize LOG. See results/qualification/inkling.md.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import prepare_inkling_trial as trial


ROOT = trial.peer.BASE / 'inkling-diagnostic-1chunk'
BASE_ID = '08d76890cd17425d228270c982537de9e3f0f58a86195e482827b135e0a70671'
one_chunk_sources = trial.patched_sources
MARKER = 'INKPROBE1 '
FIELDS = ('sequence phase loads routed misses evictions repeated repeat_misses rereads staged '
          'demand_bytes source_bytes demand_ns await_ns retire_ns wall_ns gpu_ns draft_ns '
          'target_ns commit_ns gaps_ns split_ns rows accepted retained').split()
OPTIONAL = {'draft_ns', 'target_ns', 'commit_ns', 'gaps_ns', 'split_ns'}


def insert(files, name, anchor, replacement):
    name = 'runtime/' + name
    if files[name].count(anchor.encode()) != 1:
        raise ValueError(f'Ambiguous or missing probe site in {name}')
    files[name] = files[name].replace(anchor.encode(), replacement.encode())


def diagnostic_sources():
    files, units, source_id = one_chunk_sources()
    if source_id != BASE_ID or trial.identity(files) != BASE_ID:
        raise ValueError('Expected the pinned one-chunk source')

    # Only inspect timestamps already available in finishCommand. No new
    # submissions, waits, command splits, shader changes or profiling mode.
    insert(files, 'metal/MetalBackend.hpp', 'struct CommandTiming {', '''struct CommandTiming {
  double probeDraft = -1, probeTarget = -1, probeCommit = -1, probeGaps = -1, probeSplit = -1;''')
    backend = 'metal/MetalBackend.mm'
    insert(files, backend, 'std::vector<id<MTLCommandBuffer>> leadingCommands;',
           'size_t draftBuffers = 0;\n    std::vector<id<MTLCommandBuffer>> leadingCommands;')
    insert(files, backend, '''if (ahead) {
                        leading.push_back(command);''', '''if (ahead) {
                        leading.push_back(command);
                        ticketState->draftBuffers = leading.size();''')
    insert(files, backend, 'std::vector<double> buffers;\n            for (id<MTLCommandBuffer> buffer : leadingCommands) {',
           '''if (draftBuffers && draftBuffers <= leadingCommands.size()) {
                id<MTLCommandBuffer> lastDraft = leadingCommands[draftBuffers - 1];
                id<MTLCommandBuffer> firstTarget = draftBuffers == leadingCommands.size()
                    ? command : leadingCommands[draftBuffers];
                if (gpuStart > 0 && lastDraft.GPUEndTime >= gpuStart &&
                    firstTarget.GPUStartTime > 0 && command.GPUEndTime >= firstTarget.GPUStartTime) {
                    timing.probeDraft = lastDraft.GPUEndTime - gpuStart;
                    timing.probeTarget = command.GPUEndTime - firstTarget.GPUStartTime;
                    timing.probeSplit = std::max(0.0, firstTarget.GPUStartTime - lastDraft.GPUEndTime);
                }
            }
            double end = gpuStart, gaps = 0;
            bool valid = gpuStart > 0;
            std::vector<double> buffers;
            for (id<MTLCommandBuffer> buffer : leadingCommands) {
                valid &= buffer.GPUStartTime > 0 && buffer.GPUEndTime >= buffer.GPUStartTime;
                gaps += std::max(0.0, buffer.GPUStartTime - end);
                end = std::max(end, buffer.GPUEndTime);''')
    insert(files, backend, 'buffers.push_back(command.GPUEndTime - command.GPUStartTime);',
           '''if (valid && command.GPUStartTime > 0 && command.GPUEndTime >= command.GPUStartTime)
                timing.probeGaps = gaps + std::max(0.0, command.GPUStartTime - end);
            buffers.push_back(command.GPUEndTime - command.GPUStartTime);''')

    # WorkCount spans one command, including every stage of a constrained
    # ticket. Commands do not overlap. Keep the probe local to the store.
    runtime = 'model/Runtime.cpp'
    insert(files, runtime, 'weightReadBytes_(store ? store->readBytes() : 0) {}',
           '''weightReadBytes_(store ? store->readBytes() : 0) {
    if (store_) store_->startProbe();
  }''')
    insert(files, runtime, 'CommandWork realize() {', 'CommandWork realize(const CommandTiming &timing) {')
    insert(files, runtime, 'work.weightReadBytes = store_ ? store_->readBytes() - weightReadBytes_ : 0;',
           '''work.weightReadBytes = store_ ? store_->readBytes() - weightReadBytes_ : 0;
    if (store_) store_->endProbe(timing, work.weightReadBytes);''')
    insert(files, runtime, 'work_ = count_.realize();\n    // Work', 'work_ = count_.realize(timing);\n    // Work')
    insert(files, runtime, 'work_ = count_.realize();', 'work_ = count_.realize(timing_);')
    insert(files, runtime, 'commits = commits && lanes[lane].failure.empty() && unreadable[lane].empty();',
           '''commits = commits && lanes[lane].failure.empty() && unreadable[lane].empty();
    if (commits && items.size() == 1 && model.expertStore())
      model.expertStore()->probeRows(lanes[0].rows.rows, lanes[0].accepted, lanes[0].retained);''')
    insert(files, runtime, 'void addTiming(CommandTiming value) noexcept {',
           '''void addTiming(CommandTiming value) noexcept {
      if (stage_ == Stage::Draft) timing_.probeDraft = value.gpuSeconds;
      if (stage_ == Stage::TargetForward) timing_.probeTarget = value.gpuSeconds;
      if (stage_ == Stage::Commit) timing_.probeCommit = value.gpuSeconds;''')

    insert(files, 'model/ExpertStore.hpp', '[[nodiscard]] ExpertStoreStats stats() const;',
           '''[[nodiscard]] ExpertStoreStats stats() const;
  void startProbe() const;
  void probeRows(uint32_t rows, uint32_t accepted, uint32_t retained) const;
  void endProbe(const metal::CommandTiming &timing, uint64_t sourceBytes) const;''')
    store = 'model/ExpertStore.cpp'
    insert(files, store, '#include <array>', '#include <array>\n#include <bitset>\n#include <cmath>')
    insert(files, store, 'struct ExpertStore::Impl {', '''struct ExpertStore::Impl {
  uint64_t probeSequence = 0;
  struct Probe {
    std::array<std::bitset<128>, 24> seen{}, missing{};
    uint64_t loads = 0, routed = 0, misses = 0, evictions = 0, staged = 0;
    uint64_t repeated = 0, repeatMisses = 0, rereads = 0;
    uint64_t demandBytes = 0, demandNs = 0, awaitNs = 0, retireNs = 0;
    uint32_t rows = 0, accepted = 0, retained = 0;
    bool decode = false;
    void visit(uint32_t block, uint32_t expert, bool miss) noexcept {
      ++routed;
      misses += miss;
      // A repeated route is the same physical block and expert in this
      // command. Only decode runs one verified forward per command here.
      if (!decode || block < 6 || block >= 18 || expert >= 128) return;
      repeated += seen[block][expert];
      repeatMisses += seen[block][expert] && miss;
      rereads += missing[block][expert] && miss;
      seen[block][expert] = true;
      if (miss) missing[block][expert] = true;
    }
  } probe;''')
    insert(files, store, 'route(index, partTiles, rows, use);', '''probe.decode = loadUse == LoadUse::Decode;
      ++probe.loads;
      route(index, partTiles, rows, use);''')
    insert(files, store, '++use.routed;', '++use.routed;\n      probe.visit(index, expert, block.slot[expert] == kNoSlot);')
    insert(files, store, 'evict(size, slot);\n    size.ownerBlock[slot] = index;',
           '''probe.evictions += size.ownerBlock[slot] != kNoSlot;
    evict(size, slot);
    size.ownerBlock[slot] = index;''')
    insert(files, store, 'while (routed && reading(rest)) std::this_thread::yield();',
           '''if (routed && reading(rest)) {
        const auto start = AwakeClock::now();
        do { std::this_thread::yield(); } while (reading(rest));
        probe.awaitNs += (AwakeClock::now() - start).count();
      }''')
    insert(files, store, 'std::atomic<uint64_t> bytes = 0;',
           'std::atomic<uint64_t> bytes = 0;\n  const auto start = AwakeClock::now();')
    insert(files, store, 'use.readBytes += bytes;', '''if (!now.pieces.empty()) probe.demandNs += (AwakeClock::now() - start).count();
  probe.demandBytes += bytes;
  probe.staged += staged.size();
  use.readBytes += bytes;''')
    insert(files, store, 'readers->stop(*ahead.batch);\n    const std::vector<Piece>',
           '''const auto start = AwakeClock::now();
    readers->stop(*ahead.batch);
    probe.retireNs += (AwakeClock::now() - start).count();
    const std::vector<Piece>''')
    insert(files, store, 'ExpertStore::~ExpertStore() = default;', '''ExpertStore::~ExpertStore() = default;

void ExpertStore::startProbe() const {
  std::lock_guard lock(impl_->mutex);
  impl_->probe = {};
}

void ExpertStore::probeRows(uint32_t rows, uint32_t accepted, uint32_t retained) const {
  std::lock_guard lock(impl_->mutex);
  impl_->probe.rows = rows;
  impl_->probe.accepted = accepted;
  impl_->probe.retained = retained;
}

void ExpertStore::endProbe(const metal::CommandTiming &t, uint64_t sourceBytes) const {
  Impl::Probe p;
  uint64_t sequence;
  {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->probe.loads || impl_->probeSequence > 2048) return;
    sequence = ++impl_->probeSequence;
    p = impl_->probe;
  }
  if (sequence > 2048) return logLine("INKPROBE1 capped");
  const auto ns = [](double s) -> int64_t {
    return s >= 0 && s < 1e8 ? std::llround(s * 1e9) : -1;
  };
  logLine("INKPROBE1 ", sequence, ' ', p.decode ? (t.probeCommit < 0 ? "decode" : "constrained") : "prefill",
          ' ', p.loads, ' ', p.routed, ' ', p.misses, ' ', p.evictions, ' ', p.repeated, ' ', p.repeatMisses,
          ' ', p.rereads, ' ', p.staged, ' ', p.demandBytes, ' ', sourceBytes, ' ', p.demandNs, ' ', p.awaitNs,
          ' ', p.retireNs, ' ', ns(t.wallSeconds), ' ', ns(t.gpuSeconds), ' ', ns(t.probeDraft),
          ' ', ns(t.probeTarget), ' ', ns(t.probeCommit), ' ', ns(t.probeGaps), ' ', ns(t.probeSplit),
          ' ', p.rows, ' ', p.accepted, ' ', p.retained);
}''')
    return files, units, trial.identity(files)


def summarize(lines, *, warmup=None):
    """Validate the full sequence. Bound warmup by the verified pre-request counters."""
    groups = {}
    remaining = {name: dict(zip(('loads','routed','misses'),
                                (warmup[name][k] for k in ('loads','routed','read'))))
                 for name in ('prefill','decode')} if warmup is not None else {}
    startup_bytes = sum(warmup[name]['read_bytes'] for name in remaining)
    expected = 1
    for line in lines:
        if MARKER not in line:
            continue
        record = line.partition(MARKER)[2].split()
        if record == ['capped']:
            raise ValueError('Probe limit reached, repeat with a shorter run')
        row = {k: (v if k == 'phase' else int(v)) for k, v in zip(FIELDS, record, strict=True)}
        phase = row.pop('phase')
        if phase not in ('prefill', 'decode', 'constrained') or row.pop('sequence') != expected:
            raise ValueError('Missing command, worker restart or invalid phase')
        expected += 1
        if any(v < (-1 if k in OPTIONAL else 0) for k, v in row.items()):
            raise ValueError('Invalid counter or timestamp')
        if not (row['loads'] and row['evictions'] <= row['misses'] == row['staged'] <= row['routed']
                and row['rereads'] <= row['repeat_misses'] <= min(row['repeated'], row['misses'])
                and row['repeated'] <= row['routed'] and row['demand_bytes'] <= row['source_bytes']):
            raise ValueError('Inconsistent expert counters')
        if phase != 'prefill' and (row['loads'] != 47 or not 0 < row['retained'] <= row['rows']
                                   or row['accepted'] > row['retained'] or row['accepted'] >= row['rows']):
            raise ValueError('Unexpected decode counts for the pinned IQ2_XXS target')
        if any(counts['loads'] for counts in remaining.values()):
            counts=remaining['prefill' if phase=='prefill' else 'decode']
            for key in counts:
                counts[key]-=row[key]
            startup_bytes-=row['source_bytes']
            if min(counts.values())<0 or startup_bytes<0:
                raise ValueError('Probe warmup does not match first request snapshot')
            continue
        group = groups.setdefault(phase, dict(commands=0))
        group['commands'] += 1
        for key, value in row.items():
            total = group.get(key, 0)
            group[key] = None if total is None or value == -1 else total + value
    if startup_bytes or any(any(counts.values()) for counts in remaining.values()):
        raise ValueError('Unaccounted warmup counters')
    if not groups:
        raise ValueError('No completed probe records')
    for group in groups.values():
        for k in tuple(group):
            if k.endswith('_ns'):
                n = group.pop(k)
                group[k[:-3] + '_ms_per_command'] = None if n is None else n / (group['commands'] * 1e6)
    return groups


def reconcile(groups, runs):
    """Check all activity in a dedicated worker against dual_bench.request snapshots."""
    from inkling_profile import phase, delta
    total_bytes = 0
    tokens = 0
    for name in ('prefill', 'decode'):
        observed = [group for label, group in groups.items() if (name == 'prefill') == (label == 'prefill')]
        for row in runs:
            start = row['before']['streamed_experts'][name]
            end = row['after']['streamed_experts'][name]
            for key in ('loads', 'routed', 'read', 'read_bytes'):
                if delta(start, end, key) is None:
                    raise ValueError('Missing or reset request counters')
            total_bytes += delta(start, end, 'read_bytes')
            if name == 'decode':
                tokens += phase(row, name)['tokens']
        for field, key in [('loads', 'loads'), ('routed', 'routed'), ('misses', 'read')]:
            actual = sum(group[field] for group in observed)
            expected = sum(delta(r['before'], r['after'], f'streamed_experts.{name}.{key}') for r in runs)
            if actual != expected:
                raise ValueError(f'{name} {field} do not match request snapshots')
    if not tokens or sum(g['source_bytes'] for g in groups.values()) != total_bytes:
        raise ValueError('Missing emitted tokens or expert bytes do not reconcile')
    return dict(requests=len(runs), emitted_decode_tokens=tokens, expert_source_bytes=total_bytes)


def require_short_trial(args):
    if (args.model != 'inkling' or not args.inkling_trial_sha256 or args.persistent_cache or args.disk_gib
            or args.allow_untested_context or args.ctx > 16384):
        raise ValueError('Use a pinned Inkling probe, up to 16384 context and no persistent cache or overrides')


def main():
    # Only this standalone interpreter selects the diagnostic root and source.
    # Reuse all build checks, hash checks, launch admission and worker supervision.
    original_root, original_sources = trial.TRIAL, trial.patched_sources
    try:
        trial.TRIAL = ROOT
        trial.patched_sources = diagnostic_sources
        return cli()
    finally:
        trial.TRIAL, trial.patched_sources = original_root, original_sources


def cli():
    if sys.argv[1:2] == ['--run']:
        import run_peer
        sys.argv.pop(1)
        args = run_peer.options()
        require_short_trial(args)
        return run_peer.run(args)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build', action='store_true')
    mode.add_argument('--check-inputs', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--summarize', type=Path)
    parser.add_argument('--requests', type=Path, help='reconcile a trace with dual_bench request rows')
    parser.add_argument('--expected-sha256')
    args = parser.parse_args()
    if args.check_only != bool(args.expected_sha256):
        parser.error('--check-only and --expected-sha256 must be used together')
    if args.requests and not args.summarize:
        parser.error('--requests requires --summarize')
    if args.summarize:
        runs = None
        if args.requests:
            capture=json.loads(args.requests.read_text())
            runs=capture['runs']
            if not runs or capture.get('completed') is False or capture.get('guard'):
                raise ValueError('Incomplete request capture')
        with args.summarize.open(errors='replace') as stream:
            groups = summarize(stream,warmup=runs[0]['before']['streamed_experts'] if runs else None)
        if runs:
            groups['checked'] = reconcile(groups, runs)
        print(json.dumps(groups, indent=2))
        return
    if args.check_inputs:
        _, units, source_id = diagnostic_sources()
        trial.check_toolchain()
        trial.release_assets()
        print(f'Verified diagnostic source {source_id}, {len(units)} host units and pinned release assets')
        return
    if args.build and not os.path.lexists(ROOT):
        import budgets
        if budgets.pressure_high() or (budgets.available_mib() or 0) < 3072:
            raise ValueError('Wait for normal pressure and 3072 MiB reclaimable to compile')
    root = trial.build(1) if args.build else trial.verify_trial(args.expected_sha256)
    print(root)
    print((root / 'TRIAL.json').read_text(), end='')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
