"""Typed parameter specs and stage freezing (SEIG ordering: later stages cannot edit earlier ones)."""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Param:
    name: str
    type: str = 'float'          # float | int | choice
    lo: float = 0.0
    hi: float = 1.0
    default: object = 0.5
    region: str = ''
    choices: tuple = ()

    def clamp(self, v):
        if self.type == 'choice':
            return v if v in self.choices else self.default
        v = float(np.clip(float(v), self.lo, self.hi))
        return int(round(v)) if self.type == 'int' else v


@dataclass
class StageSpec:
    stage: str
    params: list
    frozen: dict = field(default_factory=dict)   # upstream stage name -> result hash

    @classmethod
    def from_json(cls, data):
        if isinstance(data, (str, Path)):
            data = json.loads(Path(data).read_text())
        ps = [Param(**{**p, 'choices': tuple(p.get('choices', ()))}) for p in data['params']]
        names = [p.name for p in ps]
        if len(set(names)) != len(names):
            raise ValueError('duplicate parameter names')
        return cls(data['stage'], ps, dict(data.get('frozen', {})))

    def to_json(self):
        return {'stage': self.stage, 'params': [asdict(p) for p in self.params], 'frozen': self.frozen}

    @property
    def names(self):
        return [p.name for p in self.params]

    @property
    def continuous(self):
        return [p for p in self.params if p.type != 'choice']

    def defaults(self):
        return {p.name: p.default for p in self.params}

    def validate(self, values, base=None):
        """Clamp a (partial) proposal; reject parameters this stage does not own."""
        extra = set(values) - set(self.names)
        if extra:
            raise KeyError(f'stage {self.stage} cannot edit {sorted(extra)}')
        out = dict(base or self.defaults())
        by = {p.name: p for p in self.params}
        for k, v in values.items():
            out[k] = by[k].clamp(v)
        return out

    def to_unit(self, values):
        return np.array([(float(values[p.name]) - p.lo) / (p.hi - p.lo) for p in self.continuous])

    def from_unit(self, x, base=None):
        vals = dict(base or self.defaults())
        for p, u in zip(self.continuous, np.clip(x, 0, 1)):
            vals[p.name] = p.clamp(p.lo + u * (p.hi - p.lo))
        return vals


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def check_frozen(spec, upstream_hashes):
    """Fail if an upstream stage changed after this stage was started."""
    for k, h in spec.frozen.items():
        if upstream_hashes.get(k) != h:
            raise RuntimeError(f'upstream stage {k} changed ({h} -> {upstream_hashes.get(k)}); rerun {spec.stage}')
