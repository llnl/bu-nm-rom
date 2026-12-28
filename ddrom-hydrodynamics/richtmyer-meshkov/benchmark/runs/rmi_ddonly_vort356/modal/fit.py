"""Cyclic donor POD of order m at uniformly phased trigonometric knots."""
from pathlib import Path
import numpy as np
import json

def matrices(m):
    info=json.loads((Path(__file__).resolve().parent/'transverse.json').read_text())
    ks=info["ordered_pairs"][:(m-1)//2]
    assert m%2==1 and ks==list(range(1,len(ks)+1))
    def basis(y):
        theta=2*np.pi/96*np.outer(y,ks)
        return np.column_stack((np.ones(len(y)),np.sqrt(2)*np.cos(theta),np.sqrt(2)*np.sin(theta)))
    v=basis(np.arange(96))
    idx=np.arange(m)*96/m
    a=basis(idx)
    inv=np.linalg.inv(a)
    decode=v@inv
    test=a@v.T/96
    plus=basis(idx+1)@inv-np.eye(m)
    minus=basis(idx-1)@inv-np.eye(m)
    np.testing.assert_allclose(test@decode,np.eye(m),atol=1.e-14)
    np.testing.assert_allclose(inv[0],np.ones(m)/m,atol=1.e-14)
    np.testing.assert_allclose(minus.sum(0),0,atol=2.e-14)
    sensor=np.concatenate((v[:,[1,1+len(ks)]].T.reshape(-1)*np.sqrt(2)/96,
                           inv[[1,1+len(ks)]].reshape(-1)*np.sqrt(2)*m/96))
    return [np.ascontiguousarray(z,np.float32) for z in (decode,test,np.vstack([plus,minus]),sensor)]
