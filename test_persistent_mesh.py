from pathlib import Path
import numpy as np
from naksha import core
import numpy as np
from naksha.ground_mesh import Mesh, Ambiguous
from scipy.spatial import Delaunay
def canonical(f):
    s=np.sort(f,axis=1)
    return s[np.lexsort(s.T)]
for seed in range(15):
    n=5000 if seed==0 else 12+seed*37
    rng=np.random.default_rng(seed)
    xyz=rng.random((n+2000,3))
    anchors=np.arange(n)
    active=np.arange(len(xyz))>=n
    m=Mesh(xyz,anchors,4)
    try:
        add=[]
        for i in range(6):
            loc=m.step(add,active,True)
            tri=Delaunay(xyz[anchors,:2])
            np.testing.assert_array_equal(canonical(m.simplices),canonical(anchors[tri.simplices]))
            test=np.flatnonzero(active)
            ids=tri.find_simplex(xyz[test,:2])
            np.testing.assert_array_equal(loc[test]>=0,ids>=0)
            hit=test[ids>=0]
            np.testing.assert_array_equal(np.sort(m.simplices[loc[hit]],axis=1),
                                           np.sort(anchors[tri.simplices[ids[ids>=0]]],axis=1))
            add=hit[:120]
            active[add]=False
            anchors=np.r_[anchors,add]
    finally:
        m.close()
print('mesh parity OK')

for vertices in [np.array([[0,0,0],[1,0,0],[2,0,0],[3,0,0]],float),
                 np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)]:
    try:
        mesh=Mesh(vertices,np.arange(len(vertices)),2)
    except Ambiguous:
        pass
    else:
        mesh.close()
        raise AssertionError("Ambiguous seeds did not fall back")
def run(x, options, workers, fast):
    y=np.zeros(len(x), np.uint8)
    scope=np.arange(len(x))%13!=2
    if len(x)>250000: scope[:]=True
    with core.threads.budget(workers,numba=False):
        result,report=core.classify_ground_pass(x,y,1,[0],core.GroundParams(
            method='progressive_tin',fast_tin=fast,**options),writable=scope)
    assert not result[~scope].any()
    return result,report['raw']
rng=np.random.default_rng(850)
def cloud(n):
    x=rng.uniform(0,120,(n,3))
    x[:,2]=.025*x[:,0]+np.sin(x[:,1]/10)+rng.normal(0,.012,n)+2*(x[:,2]>75)
    return x
for opt in ({},dict(iteration_angle_deg=4,iteration_distance_m=.12),
            dict(stop_triangulation=True,stop_edge_length_m=2.3),
            dict(add_only_upward=True, complete_ground_from_final_tin=False),
            dict(reduce_angle_edge=False,max_building_size_m=15)):
    x=cloud(9000)
    snapshot=x.copy()
    ref,_=run(x,opt,1,False)
    for workers in (1,4):
        a,stats=run(x,opt,workers,True)
        np.testing.assert_array_equal(a,ref)
        np.testing.assert_array_equal(snapshot,x)
        print('parity',opt,workers,stats.get('persistent_mesh',False))
x=cloud(12000)
x[::20, :2]=x[1::20,:2]
for z in [x, np.round(x,2), x+[256000,4836000,500]]:
    np.testing.assert_array_equal(run(z,{},2,False)[0],run(z,{},2,True)[0])
# Explicit exact edges and corners shared by several tile cores.
x=cloud(251000)
x[:25,:2]=np.array([(a,b) for a in range(0,121,30) for b in range(0,121,30)])
ref,_=run(x,{},4,False)
for k in (4,8):
    a,stats=run(x,{},k,True)
    np.testing.assert_array_equal(a,ref)
    assert stats['tiles']>1
    print('seams OK',k,stats['persistent_tiles'],stats['tiles'])
