import numpy as np
from naksha import tower_refine as t
def scene(step=.23):
 rng=np.random.default_rng(37)
 parts=[]; labels=[]
 def line(a,b,kind=15):
  a,b=np.array(a),np.array(b)
  n=max(2,int(np.linalg.norm(a-b)/step))
  parts.append(np.linspace(a,b,n)+rng.normal(0,.035,(n,3)))
  labels.extend([kind]*n)
 for side in [-1,1]:
  for face in [-1,1]:
   for z in range(1,19,2):
    line([side,face,z],[side,face,z+2])
    line([side,face,z],[side,-face,z])
    line([side,face,z],[-side,face,z])
   for z in range(19,34,3):
    w=1+(z-19)*.6
    line([side*w,face,z],[side*(w+1.8),face,z+3])
    line([side*w,face,z],[-side*w,face,z])
    line([side*w,face,z],[0,face,z+3])
  line([side*10,0,34],[side*20,0,1],14)
  line([side*10,-24,34],[side*10,24,34],14)
 line([-10,0,34],[10,0,34])
 parts.append(np.c_[rng.uniform(-25,25,(5000,2)),np.zeros(5000)])
 labels.extend([2]*5000)
 return np.vstack(parts),np.array(labels)
from naksha import core
from naksha.wires_poles import PolesParams
for step in (.35,.5):
 x,y=scene(step)
 b=np.where(y==15,4,y)
 a,r=core.classify_naksha(x,b,ground=2,building=6,sources=[0],poles_from=[4],
     classify_vegetation=False,classify_buildings=False,classify_poles=True,
     poles_params=PolesParams(to_class=15,wire_class=14))
 print(step,r['towers']['towers'],np.mean(a[y==15]==15),np.sum(a[y!=15]!=b[y!=15]))
 assert r['towers']['towers']==1 and np.mean(a[y==15]==15)>.5
 assert np.array_equal(a[y!=15],b[y!=15])
