"""Fixed enrollment features held as columns.

The acceptance architecture stores the ``p`` fixed features as disjoint
column groups owned by real OS processes (see :mod:`survival.distributed`).
This module only defines the columnar representation, the deterministic
partition and small loaders; it never participates in the training exchange
protocol itself.
"""

import json
import math


class FeatureColumns:
    """Immutable columnar feature table aligned to a subject id order.

    ``columns[j]`` is the j-th feature as a tuple of floats, one entry per
    subject in ``ids`` order.  Raw columns stay in this object (and hence in
    the owner process that receives a group); the coordinator only ever
    receives per-subject partial linear predictors.
    """

    __slots__ = ('ids', 'columns')

    def __init__(self, ids, columns):
        ids = tuple(str(i) for i in ids)
        cols = tuple(tuple(float(v) for v in col) for col in columns)
        if not ids:
            raise ValueError('empty feature table')
        n = len(ids)
        if not cols or any(len(c) != n for c in cols):
            raise ValueError('each feature column must have one value per id')
        if any(not math.isfinite(v) for c in cols for v in c):
            raise ValueError('non-finite feature value')
        object.__setattr__(self, 'ids', ids)
        object.__setattr__(self, 'columns', cols)

    def __setattr__(self, name, value):
        raise AttributeError('FeatureColumns is immutable')

    @property
    def n(self):
        return len(self.ids)

    @property
    def p(self):
        return len(self.columns)

    def row(self, i):
        return tuple(col[i] for col in self.columns)

    def rows(self):
        return tuple(self.row(i) for i in range(self.n))

    def group(self, indices):
        """Return ``(indices, columns)`` for a subset of global columns."""
        indices = tuple(int(j) for j in indices)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError('bad column indices')
        if any(j < 0 or j >= self.p for j in indices):
            raise ValueError('column index out of range')
        return ColumnGroup(indices, tuple(self.columns[j] for j in indices))

    def partition(self, n_owners):
        """Deterministic contiguous column partition across ``n_owners``."""
        if n_owners < 1 or n_owners > self.p:
            raise ValueError('owner count must be in [1, feature count]')
        groups = []
        base, extra = divmod(self.p, n_owners)
        start = 0
        for o in range(n_owners):
            width = base + (1 if o < extra else 0)
            indices = tuple(range(start, start + width))
            groups.append(self.group(indices))
            start += width
        return tuple(groups)

    @classmethod
    def from_rows(cls, ids, feature_rows):
        """Build from row-wise feature vectors (same order as ids)."""
        rows = tuple(tuple(r) for r in feature_rows)
        if not rows:
            raise ValueError('no feature rows')
        p = len(rows[0])
        if any(len(r) != p for r in rows):
            raise ValueError('ragged feature rows')
        return cls(ids, tuple(tuple(r[j] for r in rows) for j in range(p)))

    @classmethod
    def from_ndjson(cls, path, feature_prefix='x'):
        """Load NDJSON with ``id`` and either ``features`` list or ``x0..x7``."""
        ids = []
        rows = []
        with open(path, 'rb') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line.decode('utf-8'))
                if 'features' in obj:
                    x = tuple(obj['features'])
                else:
                    keys = sorted((k for k in obj if k.startswith(feature_prefix)
                               and k[len(feature_prefix):].isdigit()),
                              key=lambda k: int(k[len(feature_prefix):]))
                    x = tuple(obj[k] for k in keys)
                ids.append(obj['id'])
                rows.append(x)
        return cls.from_rows(ids, rows)


class ColumnGroup:
    """A disjoint subset of feature columns held by one owner process."""

    __slots__ = ('indices', 'columns', 'owner_id')

    def __init__(self, indices, columns, owner_id=None):
        self.indices = tuple(indices)
        self.columns = tuple(tuple(float(v) for v in c) for c in columns)
        self.owner_id = owner_id if owner_id is not None else 'owner-%d' % (
            hash(self.indices) & 0xffff)
        if not self.indices or len(self.columns) != len(self.indices):
            raise ValueError('column group shape mismatch')
        n = len(self.columns[0])
        if any(len(c) != n for c in self.columns):
            raise ValueError('ragged owner columns')

    @property
    def width(self):
        return len(self.indices)

    @property
    def n(self):
        return len(self.columns[0])

    def partial_linear(self, beta_slice):
        """Local contribution ``u_i = sum_{local j} beta_j * x_{ij}``.

        This is the only feature-derived quantity an owner sends out: a
        per-subject intermediate, never the raw columns.
        """
        if len(beta_slice) != self.width:
            raise ValueError('beta slice width mismatch')
        n = self.n
        out = [0.0] * n
        for bj, col in zip(beta_slice, self.columns):
            if bj != 0.0:
                for i in range(n):
                    out[i] += bj * col[i]
        return tuple(out)

    def local_gradient(self, weighted_score):
        """``g_j = sum_i x_{ij} * wh_i`` for each local column."""
        if len(weighted_score) != self.n:
            raise ValueError('score length mismatch')
        return tuple(math.fsum(col[i] * weighted_score[i] for i in range(self.n))
                     for col in self.columns)
