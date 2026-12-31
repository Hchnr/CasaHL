"""Environment-side adapter for HexaFuture's fixed RoboCasa kitchen comparison.

Protocol source and reset conventions
https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robocasa

Supply that revision's local protocol.py. Only its two literal tables are
read. Keep this metadata, task names and seeds outside the policy. Use a
separate process per environment because RoboCasa also uses global NumPy RNGs.
"""
import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np


@dataclass(frozen=True)
class FixedKitchens:
    kitchens: tuple
    unbuildable: dict
    source_sha256: str

    def create_options(self):
        """Keyword arguments for robocasa.utils.env_utils.create_env."""
        # split='pretrain' would replace the explicit kitchen list.
        return dict(split=None, obj_instance_split='pretrain',
                    layout_and_style_ids=list(self.kitchens), randomize_cameras=False)

    def select(self, task, seed, exclude_layouts=(), exclude_styles=()):
        """Resolve scene exclusions within the same learning/validation/test group."""
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('expected a nonnegative uint32 seed')
        slot = seed % 50
        group = self.kitchens[:10] if slot < 10 else (
            self.kitchens[10:20] if slot < 20 else self.kitchens[20:])
        start = group.index(self.kitchens[slot])
        choices = group[start:] + group[:start]
        banned = {entry[:2] for entry in self.unbuildable.get(task, ())
                  if len(entry) == 2 or entry[2] == seed}
        while choices and choices[0] in banned:
            choices = choices[1:]
        # Task classes can exclude layouts and styles independently.
        layout = next((x for x, _ in choices if x not in exclude_layouts), None)
        style = next((y for _, y in choices if y not in exclude_styles), None)
        if layout is None or style is None:
            raise ValueError(f'no compatible fixed kitchen for {task}, seed {seed}')
        return layout, style

    def reset(self, env, task, seed):
        pair = self.select(task, seed, env.EXCLUDE_LAYOUTS, env.EXCLUDE_STYLES)
        env.layout_and_style_ids = [pair]
        env.seed = seed
        env.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        if env.sim is not None and env.hard_reset and not env.deterministic_reset:
            env._destroy_sim()

        # Some builders create independent generators during reset. Supply a
        # deterministic stream for those calls and preserve explicit seeds.
        children = np.random.SeedSequence([seed, 0x5EED])
        factory = np.random.default_rng

        def generator(seed=None):
            return factory(children.spawn(1)[0] if seed is None else seed)

        with patch.object(np.random, 'default_rng', generator):
            observation = env.reset()
        if (env.layout_id, env.style_id) != pair:
            raise ValueError('reset selected an unexpected kitchen')
        return observation


def load_protocol(path):
    """Extract local protocol constants without importing or executing the file."""
    source = Path(path).read_bytes()
    if len(source) > 1_000_000:
        raise ValueError('protocol file too large')
    tables = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        else:
            continue
        if isinstance(target, ast.Name) and target.id in ('PRETRAIN50', 'UNBUILDABLE'):
            if target.id in tables:
                raise ValueError(f'duplicate protocol table: {target.id}')
            tables[target.id] = ast.literal_eval(node.value)
    kitchens, blocked = tables.get('PRETRAIN50'), tables.get('UNBUILDABLE')
    if (not isinstance(kitchens, tuple) or len(kitchens) != 50
            or not all(isinstance(pair, tuple) and len(pair) == 2
                       and all(type(i) is int and 11 <= i <= 60 for i in pair)
                       for pair in kitchens) or len(set(kitchens)) != 50):
        raise ValueError('expected 50 distinct pretraining kitchen pairs')
    if not isinstance(blocked, dict):
        raise ValueError('expected UNBUILDABLE task mapping')
    for name, entries in blocked.items():
        if (not isinstance(name, str) or not isinstance(entries, tuple)
                or not all(isinstance(item, tuple) and len(item) in (2, 3)
                           and all(type(i) is int and i >= 0 for i in item)
                           and item[:2] in kitchens for item in entries)):
            raise ValueError('invalid UNBUILDABLE entry')
    return FixedKitchens(kitchens, blocked, hashlib.sha256(source).hexdigest())
