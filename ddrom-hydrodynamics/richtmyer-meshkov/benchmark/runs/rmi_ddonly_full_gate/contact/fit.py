"""Fit periodic transverse subspaces on the designated eight donor parents only."""
import json
from pathlib import Path
import numpy as np
from donors import digest, write

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "rmi_dg_fine_20261225" / "donors"
N = 96

def fit():
    data = json.loads((DATA / "manifest.json").read_text())
    eigen = np.zeros(N//2+1)
    train = [p for p in data["parents"] if p["split"] == "train"]
    for p in train:
        path = DATA / p["path"]
        if digest(path) != p["trajectory_sha256"]:
            raise ValueError(path)
        q = np.load(path)["states"][:, :N]
        # Cyclic transverse shifts of all five conservative channels give
        # a circulant covariance, diagonal in the real Fourier POD basis.
        z = np.fft.rfft(q-q.mean(1,keepdims=True), axis=1, norm="ortho")
        eigen += (abs(z)**2).sum(axis=(0,2,3)) / N
    order = np.argsort(-eigen[1:-1])+1
    assert len(train) == 8
    write(ROOT / "transverse.json", {"manifest_sha256": digest(DATA / "manifest.json"),
          "source_sha256": digest(Path(__file__)), "train": [p["id"] for p in train],
          "cyclic_shifts": N, "covariance_spectrum": eigen.tolist(), "ordered_pairs": order.tolist()})
    print(order[:12])

def matrices(m):
    """Interpolate on five fine DG rows. Test exactly in transverse POD."""
    info=json.loads((ROOT/"transverse.json").read_text())
    assert m==5
    ks=info["ordered_pairs"][:2]
    assert ks==[1,2]
    theta=(2*np.pi/N)*np.outer(np.arange(N),ks)
    v=np.column_stack((np.ones(N),np.sqrt(2)*np.cos(theta),np.sqrt(2)*np.sin(theta)))
    idx=np.array([0,19,38,58,77])
    A=v[idx]
    inv=np.linalg.inv(A)
    w=inv[0]
    decode=v@inv
    test=A@v.T/N
    plus=decode[idx+1]-decode[idx]
    minus=decode[(idx-1)%N]-decode[idx]
    D=np.vstack((plus,minus))
    np.testing.assert_allclose(decode[idx],np.eye(5),atol=1e-14)
    np.testing.assert_allclose(test@decode,np.eye(5),atol=1e-14)
    np.testing.assert_allclose(w@test,1./N,atol=1e-14)
    np.testing.assert_allclose(w@minus,0,atol=1e-14)
    assert min(w)>0
    sensor=np.concatenate((v[:,[2,4]].T.reshape(-1)*np.sqrt(2)/N,inv[[2,4]].reshape(-1)*np.sqrt(2)*m/N,w*m))
    return [np.ascontiguousarray(a,np.float32) for a in (decode,test,D,sensor)]
