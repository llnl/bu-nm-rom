"""Positive component empirical quadrature with exact brick volumes and reference stiffness."""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from volume_pod import ROOT, affine, collection, coupon
from weld_pod import layout
from finite import GRID, mesh
from simulate import Solid
from solid import LAM, MU

PARITY = np.array([0, 1, 1, 0, 1, 0, 0, 1])


def mapping(n, part, e, owners):
    ids = np.flatnonzero(owners == part.owner)
    local = np.searchsorted(np.sort(part.nodes), e[ids])
    v = np.argsort(part.nodes)[local]
    idx = np.lexsort(np.sort(v, axis=1).T[::-1])
    v = v[idx]
    # The corner of smallest canonical node ID fixes the parity under reflections.
    parity = PARITY[np.argmin(v, axis=1)]
    return ids[idx], v, parity


def accumulate(basis):
    """Each column is a whole brick's change in modal nonlinear force history."""
    gram = defaultdict(float)
    scale = defaultdict(float)
    connectivity = {}
    for n in basis["sizes"]:
        n = int(n)
        x, e, _, _ = mesh(n)
        body = Solid(x, e)
        U = coupon(
            n,
            basis.get("six_stop", 0.5),
            basis.get("lift4_stop"),
            basis.get("lift6_stop"),
            guarded=basis.get("guarded", ()),
            four_stop=basis.get("four_stop", 0.5),
        ).T.reshape(-1, len(x), 3)
        owner = layout(n)[0]
        for p in collection(n, bool(basis.get("specific", False))):
            if p.owner < 0:
                continue
            ids, v, parity = mapping(n, p, e, owner)
            key = p.key
            connectivity.setdefault(key, np.sort(v, axis=1))
            np.testing.assert_array_equal(connectivity[key], np.sort(v, axis=1))
            # Include affine modes and leading 3D POD virtual displacements.
            B = np.column_stack((affine(p.xyz), basis[key][:, :48]))
            axis = p.dofs[:3] % 3
            R = (B.reshape(len(p.nodes), 3, -1) * p.signs[:3][None, :, None])[
                :, np.argsort(axis)
            ]
            V = R[v].reshape(len(ids), 24, -1)
            h = np.einsum("seai,eqaj->seqij", U[:, e[ids]], body.G[ids])
            F = h + np.eye(3)
            jac = np.linalg.det(F)
            assert jac.min() > 0
            stress = MU * F + (LAM * np.log(jac) - MU)[..., None, None] * np.linalg.inv(
                F
            ).swapaxes(-1, -2)
            linear = MU * (h + h.swapaxes(-1, -2)) + LAM * np.trace(
                h, axis1=-1, axis2=-2
            )[..., None, None] * np.eye(3)
            w = body.w[ids]
            # A signed perturbation of the eight-point rule. One direction
            # removes the four even points, the other removes the odd ones.
            sign = 1 - 2 * (parity[:, None] != PARITY)
            sign = sign - np.sum(w * sign, axis=1, keepdims=True) / w.sum(
                1, keepdims=True
            )
            f = np.einsum("eq,seqij,eqaj->seqai", w, stress - linear, body.G[ids])
            full = f.sum(2).transpose(1, 0, 2, 3).reshape(len(ids), len(U), 24) @ V
            defect = (
                np.einsum("seqai,eq->esai", f, sign).reshape(len(ids), len(U), 24) @ V
            )
            scale[key] += np.linalg.norm(full.sum(0)) ** 2
            D = defect.reshape(len(ids), -1)
            # Symmetric weights for these curved bricks follow from the
            # axial tensor product. Retain both alternatives for generality.
            high = 1 / abs(sign.min(1))
            low = -1 / sign.max(1)
            A = np.vstack((D * high[:, None], D * low[:, None]))
            gram[key] += A @ A.T
    return gram, scale, connectivity


def select(G, fraction):
    m = len(G) // 2
    choice = np.zeros(m, np.int8)
    allowed = np.ones(2 * m, bool)
    score = np.diag(G).copy()
    err = 0.0
    for _ in range(int(round(fraction * m))):
        j = np.argmin(np.where(allowed, score, np.inf))
        choice[j % m] = 1 if j < m else -1
        err += score[j]
        score += 2 * G[j]
        allowed[j % m :: m] = False
    return choice, np.sqrt(max(err, 0.0))


def fit(basis, fw, fs):
    if str(basis.get("grid", "original")) != GRID:
        raise ValueError("Basis and quadrature meshes differ")
    gram, scale, connectivity = accumulate(basis)
    rules = {"specific": np.array(bool(basis.get("specific", False)))}
    if GRID != "original":
        rules["grid"] = np.array(GRID)
    info = {}
    for key, G in gram.items():
        rule, err = select(G, fw if key.startswith("weld") else fs)
        rules[key] = rule
        rules[key + "_mesh"] = connectivity[key]
        info[key] = dict(
            kept=int(8 * len(rule) - 4 * np.count_nonzero(rule)),
            total=8 * len(rule),
            force_defect=float(err / np.sqrt(scale[key])),
        )
    return rules, info


def apply(n, rules):
    if str(rules.get("grid", "original")) != GRID:
        raise ValueError("Quadrature does not match WOODPILE_GRID")
    x, e, _, _ = mesh(n)
    owner = layout(n)[0]
    mask = np.zeros((len(e), 8))
    for p in collection(n, bool(rules.get("specific", False))):
        if p.owner < 0:
            continue
        ids, v, parity = mapping(n, p, e, owner)
        np.testing.assert_array_equal(np.sort(v, axis=1), rules[p.key + "_mesh"])
        mask[ids] = 1 + rules[p.key][:, None] * (1 - 2 * (parity[:, None] != PARITY))
    assert (mask.sum(1) == 8).all() and mask.min() >= 0
    return mask


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=Path, default=ROOT / "bases.npz")
    parser.add_argument("--weld", type=float, default=0.33)
    parser.add_argument("--straight", type=float, default=0.65)
    parser.add_argument("--output", type=Path, default=ROOT / "eqp.npz")
    a = parser.parse_args()
    if not (0 <= a.weld <= 1 and 0 <= a.straight <= 1):
        parser.error("Fractions must be between zero and one.")
    rules, info = fit(dict(np.load(a.basis)), a.weld, a.straight)
    mask = apply(8, rules)
    print(np.count_nonzero(mask), mask.size)
    print(json.dumps(info, indent=1))
    np.savez_compressed(a.output, **rules)
    a.output.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
