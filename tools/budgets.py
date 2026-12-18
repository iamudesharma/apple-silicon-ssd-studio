"""Resolve the launcher memory settings before creating a native process."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tomllib


MIB = 1 << 20
# Floor decimal GB to whole MiB so rounding can never raise the process cap.
LIMITS = {'low': 8_000_000_000 // MIB, 'balanced': 10_000_000_000 // MIB,
          'performance': 12_000_000_000 // MIB, 'maximum': 13_000_000_000 // MIB}
MAX_MIB = LIMITS['maximum']
PROFILES = (*LIMITS, 'automatic')
OS_RESERVE_MIB = 1024


def reclaimable_mib(report):
    """Match the native free + reclaimable file-backed page estimate."""
    size = re.search(r'page size of (\d+) bytes', report)
    counts = dict(re.findall(r'^([^:\n]+):\s*(\d+)\.?(?:[ \t]*$)', report, re.M))
    if not size:
        return None
    try:
        file_pages = min(int(counts['File-backed pages']),
                         int(counts['Pages inactive']) + int(counts['Pages speculative']))
        return (int(counts['Pages free']) + file_pages) * int(size[1]) // MIB
    except KeyError:
        return None


def available_mib():
    try:
        report = subprocess.check_output(['/usr/bin/vm_stat'], text=True, timeout=3,
                                         stderr=subprocess.DEVNULL, env={'LC_ALL': 'C'})
        return reclaimable_mib(report)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def automatic(available):
    # Choose once at launch. Native cache adjustment tracks subsequent pressure
    # and can reject startup when even the minimum complete route cannot fit.
    if available is not None:
        for name, limit in reversed(LIMITS.items()):
            if limit + OS_RESERVE_MIB <= available:
                return name
    return 'low'


def pressure_high():
    """Back off at startup when macOS reports warning or critical pressure."""
    try:
        level=subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'],
                                      text=True,timeout=2,stderr=subprocess.DEVNULL)
        return int(level)>1
    except (OSError,subprocess.SubprocessError,ValueError):
        return False  # availability remains the conservative fallback


def load_config(path):
    if path is None:
        return {}
    try:
        with path.open('rb') as source:
            data = tomllib.load(source)
    except (OSError, ValueError) as error:
        raise ValueError(f'cannot read {path}: {error}') from error
    if set(data) != {'memory'} or not isinstance(data['memory'], dict):
        raise ValueError(f'{path} must contain a [memory] table')
    settings = data['memory']
    unknown = settings.keys() - {'profile', 'memory_mib', 'cache_mib', 'metal_mib'}
    if unknown:
        raise ValueError(f'unknown [memory] settings in {path}: {sorted(unknown)}')
    for key in ('memory_mib', 'cache_mib', 'metal_mib'):
        if key in settings and type(settings[key]) is not int:
            raise ValueError(f'{key} in {path} must be a whole number of MiB')
    return settings


def checked_mib(key, value, minimum):
    try:
        number = int(value)
        if minimum <= number <= MAX_MIB:
            return number
    except (TypeError, ValueError):
        pass
    raise ValueError(f'{key} must be {minimum}..{MAX_MIB} MiB')


def configure(args, env):
    if args.config is None and 'Q4_CONFIG' in env:
        args.config = Path(env['Q4_CONFIG'])
    config = load_config(args.config)
    # A profile and a direct process limit are two ways to choose the same
    # budget. An explicit CLI choice replaces both lower-priority settings.
    sources = [(args.memory_profile, args.memory_mib),
               (env.get('Q4_MEMORY_PROFILE'), env.get('Q4_MEMORY_MIB')),
               (config.get('profile'), config.get('memory_mib'))]
    profile, limit = next(((name, size) for name, size in sources
                           if name is not None or size is not None), ('balanced', None))
    if profile is not None and profile not in PROFILES:
        raise ValueError(f'memory profile must be one of {", ".join(PROFILES)}')
    if limit is not None:
        limit = checked_mib('memory_mib', limit, 512)
    args.requested_memory_mib = limit
    if profile == 'automatic':
        args.available_mib = available_mib()
        selected = 'low' if pressure_high() else automatic(args.available_mib)
    else:
        selected = profile
    if selected is not None:
        limit = LIMITS[selected] if limit is None else min(limit, LIMITS[selected])
    resolved = next((name for name, size in LIMITS.items() if size == limit), 'custom')
    args.memory_profile = profile or resolved
    args.resolved_memory_profile = resolved
    args.memory_mib = limit

    # Keep the historical benchmark cap for explicit low-memory runs. Above
    # that point allow the additional space to be used for expert residency.
    default_cache = 4096 if limit<=LIMITS['low'] else limit-2560
    cache = args.cache_mib
    if cache is None:
        cache = env.get('Q4_CACHE_MIB', config.get('cache_mib', default_cache))
    args.cache_mib = min(limit, checked_mib('cache_mib', cache, 1))
    if hasattr(args, 'metal_mib') and args.metal_mib is None:
        metal = env.get('Q4_METAL_MIB', config.get('metal_mib'))
        if metal is not None:
            args.metal_mib = checked_mib('metal_mib', metal, 1)


class LauncherParser(argparse.ArgumentParser):
    """Also used by bench.py and check_opencode.py so captures use effective MiB."""

    def parse_args(self, args=None, namespace=None):
        options = super().parse_args(args, namespace)
        try:
            configure(options, os.environ)
        except ValueError as error:
            self.error(str(error))
        return options
