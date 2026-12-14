"""Vector POD on whole connected 3D welds and straight filament components."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from itertools import product
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import svd
from finite import GRID, OUT, mesh
from simulate import HALF_HEIGHT, PITCH
from weld_pod import layout

ROOT = OUT / "volume"
HEIGHT = 12 * HALF_HEIGHT


@dataclass
class Piece:
    key: str
    owner: int
    xyz: np.ndarray
    dofs: np.ndarray
    signs: np.ndarray
    nodes: np.ndarray


def canonical(x, nodes, name, owner, axis):
    axes = np.array([axis, 1 - axis, 2])
    p = x[nodes][:, axes]
    p -= 0.5 * (p.max(0) + p.min(0))
    # Bring opposite clipped edges into a common frame.
    signs = np.ones(3)
    for a in range(2):
        if p[:, a].mean() < -1e-8:
            signs[a] = -1
    p = np.round(p * signs, 10)
    ii = np.lexsort(p.T[::-1])
    key = name + "_" + str(len(nodes))
    if name == "weld":
        key += "_" + str(round(np.ptp(p[:, 2]) / (2 * HALF_HEIGHT)))
        lower = p[p[:, 2] < p[:, 2].min() + 1e-7]
        key += "_" + str(round(np.ptp(lower[:, 0]) * 1e5))
    return Piece(
        key,
        owner,
        p[ii],
        (3 * nodes[ii, None] + axes).ravel(),
        np.tile(signs, len(ii)),
        nodes[ii],
    )


@lru_cache(None)
def collection(n, specific=False):
    x, e, _, _ = mesh(n)
    owner, kinds, label, _ = layout(n)
    layer = np.floor(x[e, 2].mean(1) / (2 * HALF_HEIGHT)).astype(int)
    items = []
    cut = np.zeros((2, len(x)), int)
    for k, h in enumerate(kinds):
        subset = owner == k
        nodes = np.unique(e[subset])
        cut[int(h), nodes] = k
        axis = layer[subset].min() % 2
        items.append(canonical(x, nodes, "weld" if h else "straight", k, axis))
    ports = np.where(label == 3)[0]
    for a, b in np.unique(cut[:, ports].T, axis=0):
        nodes = ports[(cut[0, ports] == a) & (cut[1, ports] == b)]
        axis = layer[owner == a].min() % 2
        assert np.ptp(x[nodes, axis]) < 1e-9
        items.append(canonical(x, nodes, "face", -1, axis))
    if specific:
        for p in items:
            ply = round(x[p.nodes, 2].min() / (2 * HALF_HEIGHT))
            p.key += f"_ply{ply + 1}"
    return items


def orth(A, tol=1e-10):
    q, s, _ = svd(A, full_matrices=False, check_finite=False)
    return q[:, s > tol]


def affine(p):
    return orth(np.kron(np.column_stack([np.ones(len(p)), p]), np.eye(3)))


def transforms(part):
    p = part.xyz
    dictionary = {tuple(v): i for i, v in enumerate(p)}
    for sign in product(
        [1, -1],
        [1, -1],
        [1, -1] if part.key.startswith("straight") and "_ply" not in part.key else [1],
    ):
        if part.owner < 0 and sign[0] < 0:
            continue
        order = [dictionary.get(tuple(v), -1) for v in p * sign]
        if min(order) >= 0:
            yield (
                (3 * np.array(order)[:, None] + np.arange(3)).ravel(),
                np.tile(sign, len(p)),
            )


def coupon(
    n, six_stop=0.5, lift4_stop=None, lift6_stop=None, *, guarded=(), four_stop=0.5
):
    if n not in (2, 4, 6):
        raise ValueError("Only 2, 4 and 6 pitch coupons are allowed in training")

    def snapshots(folder, stop, after):
        meta = json.loads((folder / "history.json").read_text())
        if meta.get("grid", "original") != GRID or meta["pitches"] != n:
            raise ValueError("Coupon and target meshes differ")
        steps = [i for i, r in enumerate(meta["states"]) if after < r["strain"] <= stop]
        if not steps or meta["states"][steps[-1]]["strain"] != stop:
            raise ValueError(
                f"Missing converged {n}-pitch coupon at strain {stop} in {folder}"
            )
        return [np.load(folder / f"u{i:03d}.npy").ravel() for i in steps]

    folder = OUT / "train" if n == 2 else ROOT / f"coupon{n}"
    if n in guarded:
        folder = ROOT / f"guarded{n}"
    stop = {2: 0.5, 4: float(four_stop), 6: float(six_stop)}[n]
    batch = snapshots(folder, stop, 0.0)
    lift = {4: lift4_stop, 6: lift6_stop}.get(n)
    if lift is not None:
        batch.extend(snapshots(ROOT / f"lift{n}", float(lift), 0.225))
    return np.stack(batch, axis=1)


def train(
    sizes,
    specific=False,
    six_stop=0.5,
    lift4_stop=None,
    lift6_stop=None,
    *,
    guarded=(),
    four_stop=0.5,
):
    if not set(guarded).issubset(set(sizes) & {4, 6}):
        raise ValueError(
            "Guarded training requires the corresponding 4 or 6 pitch sample"
        )
    batches = defaultdict(list)
    templates = {}
    for n in sizes:
        n = int(n)
        U = coupon(
            n, six_stop, lift4_stop, lift6_stop, guarded=guarded, four_stop=four_stop
        )
        for p in collection(n, specific):
            templates.setdefault(p.key, p)
            assert np.array_equal(templates[p.key].xyz, p.xyz), p.key
            batches[p.key].append(p.signs[:, None] * U[p.dofs])
    basis = {"specific": np.array(specific), "grid": np.array(GRID)}
    if len(guarded):
        basis["guarded"] = np.array(guarded)
    if four_stop != 0.5:
        basis["four_stop"] = np.array(four_stop)
    if 6 in sizes:
        basis["six_stop"] = np.array(six_stop)
    for n, stop in [(4, lift4_stop), (6, lift6_stop)]:
        if stop is not None:
            if n not in sizes:
                raise ValueError("Include the corresponding base coupon")
            basis[f"lift{n}_stop"] = np.array(stop)
    for key, part in templates.items():
        count = len(batches[key])
        snapshots = np.concatenate(batches.pop(key), axis=1)
        X = np.concatenate(
            [s[:, None] * snapshots[i] for i, s in transforms(part)], axis=1
        )
        Q = affine(part.xyz)
        # All three components at ALL nodes enter one matrix.
        V, s, _ = svd(X - Q @ (Q.T @ X), full_matrices=False, check_finite=False)
        rank = int(np.sum(s > max(1e-11, 1e-10 * s[0])))
        basis[key] = V[:, :rank]
        basis[key + "_xyz"] = part.xyz
        basis[key + "_singular"] = s
        basis[key + "_dimensions"] = np.array([count, X.shape[1], Q.shape[1]])
    return basis


@dataclass
class Block:
    piece: Piece
    dofs: np.ndarray
    vectors: np.ndarray
    offset: int
    explicit: int


def family_name(key, xyz):
    """Identify short spans by length so their rank is invariant to refinement."""
    family = key.split("_")[0]
    if family == "straight" and np.ptp(xyz[:, 0]) < PITCH / 2:
        return "short"
    return family


def build(n, basis, ranks, platen=True, skin=False):
    """Restrict the volume modes at common cuts. A vector face space supplies the trace."""
    if str(basis.get("grid", "original")) != GRID:
        raise ValueError("Training basis does not match WOODPILE_GRID")
    x, e, _, _ = mesh(n)
    label = layout(n)[2]
    fixed = np.zeros_like(x, dtype=bool)
    fixed[:, :2] = abs(x[:, :2]) < 1e-10
    crown = np.zeros_like(fixed)
    if platen:
        crown[:, 2] = (x[:, 2] < 1e-9) | (x[:, 2] > HEIGHT - 1e-9)
    if skin:
        from finite import FACES

        faces = e[:, FACES].reshape(-1, 4)
        _, ix, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
        )
        exterior = faces[ix[counts == 1]]
        exterior = exterior[~np.any(np.all(x[exterior, :2] < 1e-10, axis=1), axis=1)]
        surface = np.unique(exterior)
        z = x[surface, 2]
        crown[surface, 2] |= (z <= 2 * HALF_HEIGHT + 1e-8) | (
            z >= HEIGHT - 2 * HALF_HEIGHT - 1e-8
        )
    blocks = []
    col = 0
    cache = {}
    for part in collection(n, bool(basis.get("specific", False))):
        key = part.key
        family = key.split("_")[0]
        assert np.array_equal(basis[key + "_xyz"], part.xyz), key
        d = part.dofs
        free = ~fixed.ravel()[d]
        if part.owner >= 0:
            free &= label[d // 3] != 3
        explicit = crown.ravel()[d] & free
        learn = free & ~explicit
        tag = (key, free.tobytes(), explicit.tobytes())
        if tag not in cache:
            k = ranks[family]
            if family_name(key, part.xyz) == "short":
                k = ranks.get("short", k)
            if family == "weld" and len(part.xyz) < 110:
                k = ranks.get("edge", k)
            k = ranks.get(key, k)
            A = np.column_stack([affine(part.xyz), basis[key][:, :k]])
            Q = orth(A[learn], 1e-8)
            N = np.zeros((len(d), Q.shape[1] + int(explicit.sum())))
            N[learn, : Q.shape[1]] = Q
            N[explicit, Q.shape[1] :] = np.eye(explicit.sum())
            cache[tag] = (
                np.eye(int(free.sum())) if N.shape[1] == free.sum() else N[free]
            )
        B = part.signs[free, None] * cache[tag]
        blocks.append(Block(part, d[free], B, col, int(explicit.sum())))
        col += B.shape[1]
    return assemble_blocks(blocks, fixed)


def assemble_blocks(blocks, fixed):
    """Assemble a conforming trial matrix from disjoint vector blocks."""
    col = sum(b.vectors.shape[1] for b in blocks)
    rows = []
    cols = []
    values = []
    for b in blocks:
        i, j = np.nonzero(abs(b.vectors) > 1e-13)
        rows.append(b.dofs[i])
        cols.append(b.offset + j)
        values.append(b.vectors[i, j])
    np.testing.assert_array_equal(
        np.sort(np.concatenate([b.dofs for b in blocks])),
        np.flatnonzero(~fixed.ravel()),
    )
    T = sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(fixed.size, col),
    )
    return T, blocks


def describe(blocks):
    result = defaultdict(list)
    for b in blocks:
        result[b.piece.key].append([len(b.dofs), b.vectors.shape[1], b.explicit])
    return {
        key: dict(
            instances=len(vals),
            free=int(np.sum(vals, axis=0)[0]),
            retained=int(np.sum(vals, axis=0)[1]),
            explicit=int(np.sum(vals, axis=0)[2]),
            minimum=min(t[1] for t in vals),
            maximum=max(t[1] for t in vals),
        )
        for key, vals in result.items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2, 4, 6])
    parser.add_argument("--output", type=Path, default=ROOT / "bases.npz")
    parser.add_argument("--specific", action="store_true")
    parser.add_argument(
        "--guarded-sizes", type=int, nargs="+", default=[], choices=[4, 6]
    )
    parser.add_argument("--four-stop", type=float, default=0.5)
    parser.add_argument(
        "--six-stop",
        type=float,
        default=0.5,
        help="Final accepted strain included for the six-pitch coupon",
    )
    for n in (4, 6):
        parser.add_argument(
            f"--lift{n}-stop",
            type=float,
            help=f"Include the second {n} pitch branch through this strain",
        )
    a = parser.parse_args()
    data = train(
        a.sizes,
        a.specific,
        a.six_stop,
        a.lift4_stop,
        a.lift6_stop,
        guarded=a.guarded_sizes,
        four_stop=a.four_stop,
    )
    T, blocks = build(8, data, dict(weld=40, straight=24, face=10, short=12))
    print(T.shape, T.nnz)
    for key, m in sorted(describe(blocks).items()):
        print(
            key,
            data[key].shape,
            data[key + "_dimensions"],
            m["instances"],
            m["retained"],
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, **data, sizes=a.sizes)
