"""Replay a single server's Qwen4 top-eight routes, using logical read counts.

Prompt requests populate the same cache. During decode the predictor runs after
each route, including the final layer. Every predicted read is charged and is
optimistically assumed complete by the next layer. No timing is simulated.
"""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path


# The three packed matrices each have 4096 blocks of 256 weights. Format
# sizes come from GGML's IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS definitions.
PACKED = tuple(4096 * (a + b + c) for a, b, c in
               [(66, 66, 74)] * 24 + [(74, 74, 82)] * 8 + [(82, 82, 98)] * 8)
SLOT = tuple((n + 16383) & ~16383 for n in PACKED)
STRIDE = max(SLOT)
POLICIES = ('lru', 'slru', 'lfu')
PREDICTORS = ('none', 'top1', 'affinity')


def records(path):
    """Encode the layer into the high bits of each expert key."""
    expected = 0
    steps = 0
    with path.open(errors='replace') as stream:
        for line_number, line in enumerate(stream, 1):
            _, marker, rest = line.partition('q4_route ')
            if not marker:
                continue
            fields = rest.split()
            location = f'{path}:{line_number}'
            if len(fields) != 10 or fields[0] not in ('p', 'd'):
                raise ValueError(f'{location} malformed route')
            layer, *ids = map(int, fields[1:])
            if not (0 <= layer < 40 and len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 256):
                raise ValueError(f'{location} invalid expert selection')
            if fields[0] == 'd':
                if layer != expected:
                    raise ValueError(f'{location} expected decode layer {expected}, got {layer}')
                expected = (layer + 1) % 40
                steps += layer == 39
            elif expected:
                raise ValueError(f'{location} prefill interrupted decode at layer {expected}')
            yield fields[0], layer, tuple(layer * 256 + i for i in ids)
    if expected or not steps:
        raise ValueError(f'{path} missing or incomplete decode')


def predictions(rows):
    """Train from previous observations. Prefill aligns only the last row
    in each layer with the last row of the preceding layer.
    """
    last = [()] * 40
    top = {}
    associations = {}
    prev = ()
    for i, (phase, layer, keys) in enumerate(rows):
        if phase == 'p' and i + 1 < len(rows) and rows[i + 1][:2] == ('p', layer):
            yield {}
            continue
        if layer and prev and prev[0] // 256 == layer - 1:
            top[prev[0]] = keys
            for key in prev:
                associations[key] = keys
        last[layer] = keys
        prev = keys
        if phase == 'p':
            yield {}
            continue
        # Top-1 transition with last-route fallback. Affinity combines the
        # latest successors of all eight keys, giving earlier ranks more votes.
        prior = last[(layer + 1) % 40]
        votes = Counter()
        for i0, key in enumerate(keys):
            for i1, candidate in enumerate(associations.get(key, ())):
                votes[candidate] += (8 - i0) * (8 - i1)
        yield {'none': (), 'top1': top.get(keys[0], prior),
               'affinity': tuple(k for k, _ in votes.most_common(8)) or prior}


class Cache:
    """Evict the oldest unpinned entry of the lowest active tier.

    SLRU protects repeat demand hits up to 80% of the byte limit.
    LFU ranks by historical demand count capped at 16, with recency ties.
    Predictions never promote an existing entry.
    """
    def __init__(self, cap_mib, policy):
        self.cap = cap_mib * 2**20 // STRIDE * STRIDE
        if self.cap < 16 * STRIDE:
            raise ValueError('simulation needs room for a route and a prediction')
        self.policy = policy
        self.tiers = [OrderedDict() for _ in range(17)]
        self.level = {}
        self.freq = Counter()
        self.pending = set()
        self.used = self.peak = self.protected = 0

    def remove(self, key):
        level = self.level.pop(key)
        del self.tiers[level][key]
        self.pending.discard(key)
        self.used -= SLOT[key // 256]
        if self.policy == 'slru' and level == 1:
            self.protected -= SLOT[key // 256]

    def touch(self, key, pinned, speculative=False):
        hit = key in self.level
        if speculative and hit:
            return
        promote = hit and key not in self.pending
        if hit:
            self.remove(key)
        size = SLOT[key // 256]
        while self.used + size > self.cap:
            victim = next(k for tier in self.tiers for k in tier if k not in pinned)
            self.remove(victim)
        level = 0
        if speculative:
            self.pending.add(key)
        elif self.policy == 'lfu':
            self.freq[key] = min(16, self.freq[key] + 1)
            level = self.freq[key]
        elif self.policy == 'slru' and promote:
            level = 1
            self.protected += size
            while self.protected > self.cap * 4 // 5:
                old, _ = self.tiers[1].popitem(last=False)
                self.protected -= SLOT[old // 256]
                self.level[old] = 0
                self.tiers[0][old] = None
        self.tiers[level][key] = None
        self.level[key] = level
        self.used += size
        self.peak = max(self.peak, self.used)


def simulate(rows, guesses, cap_mib, policy, predictor):
    cache = Cache(cap_mib, policy)
    hits = full = routes = demand = predicted = issued = useful = pairs = 0
    blocked = False
    for (phase, layer, keys), guesses_here in zip(rows, guesses, strict=True):
        pinned = set(keys)
        if phase == 'd':
            routes += 1
            ready = sum(k in cache.level for k in keys)
            hits += ready
            full += ready == 8
            useful += sum(k in cache.pending for k in keys)
            demand += (8 - ready) * PACKED[layer]
            # Best possible disjoint pair count for this hit pattern, before
            # scheduling guards, GPU table snapshot timing or host overhead.
            blocked = ready == 8 and layer < 39 and not blocked
            pairs += blocked
        for key in keys:
            cache.touch(key, pinned)
        if phase == 'd':
            selected = guesses_here[predictor]
            pinned.update(selected)
            for key in selected:
                if key not in cache.level:
                    predicted += PACKED[key // 256]
                    issued += 1
                    cache.touch(key, pinned, speculative=True)
    return dict(cache_mib=cap_mib, cap_bytes=cache.cap, peak_bytes=cache.peak,
                policy=policy, predictor=predictor, decode_steps=routes // 40,
                ready_hits=hits, ready_ratio=hits / (8 * routes), full_hits=full,
                full_ratio=full / routes, ideal_waits_per_step=41 - pairs / (routes // 40),
                demand_bytes=demand, predicted_bytes=predicted,
                total_bytes=demand + predicted, predictions=issued, used_predictions=useful)


def replay(path, caps, policies, predictors):
    rows = list(records(path))
    guesses = list(predictions(rows))
    seen = set()
    cold = cold_routes = cold_bytes = routes = 0
    for phase, layer, keys in rows:
        if phase == 'd':
            missing = sum(k not in seen for k in keys)
            cold += missing
            cold_bytes += missing * PACKED[layer]
            cold_routes += missing > 0
            routes += 1
        seen.update(keys)
    return dict(log=str(path), packed_bytes=[PACKED[i] for i in (0, 24, 32)],
                slot_bytes=[SLOT[i] for i in (0, 24, 32)], prefill_routes=len(rows) - routes,
                decode_routes=routes, first_uses=cold, first_use_bytes=cold_bytes,
                history_only_ready_ceiling=1 - cold / (8 * routes),
                history_only_full_ceiling=1 - cold_routes / routes,
                runs=[simulate(rows, guesses, cap, policy, predictor)
                      for cap in caps for policy in policies for predictor in predictors])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--cache-mib', nargs='+', type=int, default=[2048, 3072, 4096])
    parser.add_argument('--policy', nargs='+', choices=POLICIES, default=POLICIES)
    parser.add_argument('--predictor', nargs='+', choices=PREDICTORS, default=PREDICTORS)
    args = parser.parse_args()
    print(json.dumps(replay(args.log, args.cache_mib, args.policy, args.predictor), indent=2))
