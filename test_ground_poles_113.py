"""Run directly from the release checkout with the Naksha host environment."""
from pathlib import Path
import numpy as np
from naksha import core
from naksha.wires_poles import PolesParams
for height,lean in [(60,0),(80,0),(60,.05),(80,.08)]:
 t,z=np.meshgrid(np.arange(12)*np.pi/6,np.arange(.5,height,.2))
 a=np.c_[.14*np.cos(t.ravel())+lean*z.ravel(),.14*np.sin(t.ravel()),z.ravel()]
 gx,gy=np.meshgrid(np.arange(-10,15),np.arange(-10,15))
 x=np.vstack([a,np.c_[gx.ravel(),gy.ravel(),np.zeros(gx.size)]])
 y=np.zeros(len(x),np.uint8);y[len(a):]=1
 out,r=core.classify_naksha(x,y,ground=1,building=5,sources=[0],classify_buildings=False,
                             classify_vegetation=False,classify_poles=True,
                             poles_from=[0],poles_params=PolesParams(to_class=15,wire_class=14))
 print(height,lean,r['poles_changed'],np.mean(out[:len(a)]==15),np.mean(out[:len(a)][a[:,2]>45]==15),flush=True)
 assert np.all(out[:len(a)]==15) and np.all(out[len(a):]==1)
import os,tempfile,laspy
from naksha import batch,threads,window
from naksha.core import GroundParams
from threading import Lock
with tempfile.TemporaryDirectory() as folder:
 paths=[]
 rng=np.random.default_rng(20)
 for i in range(2):
  las=laspy.create(point_format=3,file_version='1.2')
  las.x=rng.random(25000)*30
  las.y=rng.random(25000)*30
  las.z=rng.normal(0,.03,25000)+i+np.where(rng.random(25000)<.2,3.,0.)
  path=str(Path(folder)/f'block{i}.laz')
  las.write(path)
  paths.append(path)
 opts=dict(ground=1,building=5,sources=[0],classify_ground=True,ground_from=[0],
           ground_params=GroundParams(method='sgf'),classify_vegetation=False,classify_buildings=False)
 w=window.Worker(None,opts,None)
 saved=[]
 for limit in ('0','1'):
  os.environ['NAKSHA_PLUGIN_BATCH_MB']=limit
  print('capacity',batch.capacity(paths,threads.count()),flush=True)
  results=batch.run(paths,[1],w.classify,w.check,lambda *_:None)
  labels=[np.array(laspy.read(name).classification) for name,_ in results]
  assert all(np.all(np.asarray(laspy.read(name).classification)==0) for name in paths)
  print('changed',[n for _,n in results],flush=True)
  assert all(n>0 for _,n in results)
  if saved: assert all(np.array_equal(a,b) for a,b in zip(labels,saved))
  saved=labels
 w.cancelled.set()
 try:batch.run(paths,[1],w.classify,w.check,lambda *_:None)
 except InterruptedError:print('cancelled')
 else:raise AssertionError
