"""Exercise the host collection reader, worker, native edits and Undo routing."""
import os, struct, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0,sys.argv[1])
import laspy
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QObject
from gui.lnt_collection import HEADER, DIRECTORY, ENTRY, write_collection
from gui.lnt_ai_bridge import source_order
from naksha.host import Session
from naksha.window import Worker
from naksha.core import GroundParams

qt = QApplication.instance() or QApplication([])
def member(folder, index, extension):
    source = folder/f'tile{index}.{extension}'
    lnt = folder/f'tile{index}.lnt'
    lo = np.array([100.*index,0.,0.])
    xyz = np.array([[10.,10.,0.],[10.,0.,0.],[0.,0.,0.],[0.,10.,0.]]) + lo
    las = laspy.create(point_format=3, file_version="1.2")
    las.x,las.y,las.z = xyz.T
    las.write(source)
    entries = np.zeros(1,dtype=ENTRY)
    entries['node_id'], entries['byte_offset'] = 1,64
    entries['byte_length'],entries['point_count'] = 56,4
    entries['center'],entries['half_size'] = 5,5
    order = source_order(xyz,lo,lo+10)
    raw = b''.join(struct.pack('<3H5B3x', *np.rint((xyz[i]-lo)*6553.5).astype(int),
                               1,2,3,4,0) for i in order)
    lnt.write_bytes(HEADER.pack(b'LNT\0',5,0,120,*lo,*(lo+10))+raw+DIRECTORY.pack(4,1)+entries.tobytes())
    return source,lnt

class Native:
    def __init__(self):
        self.writes = []
    def set_classes(self,n,l,c,old_classification=None):
        self.writes.append((n.copy(),l.copy(),c.copy()))
        return True
    def request_redraw(self): pass
    def frame(self,*args): pass

def process(path, sources, expected, polygons=None):
    app = QObject()
    native = Native()
    app._lnt_main_view = SimpleNamespace(lnt_path=str(path), native=native)
    app._lnt_source_path = str(sources[0]) if len(sources)==1 else None
    app._lnt_source_paths = list(map(str,sources))
    app.active_ptc_schema = {0:{},1:{}}
    app.data = {}
    app.undo_stack = []
    session = Session(app)
    opts = dict(ground=1, building=5, sources=[0], classify_ground=True, ground_from=[0],
                ground_params=GroundParams(method='progressive_tin'), polygons=polygons,
                classify_vegetation=False, classify_buildings=False)
    w = Worker(session,opts,None)
    payload,errors=[],[]
    w.result.connect(payload.append)
    w.failed.connect(errors.append)
    w.start()
    assert w.wait(30000)
    qt.processEvents()
    assert not errors, errors
    assert not native.writes
    before,after = (None,None) if session.collection else payload[0][:2]
    count=session.apply(before,after,[1])
    assert count==4*len(expected),(count,expected)
    assert len(app.undo_stack)==1
    undo=app.undo_stack[0]
    assert set(undo['lnt_node'])==set(expected)
    assert np.all(undo['old_classes']==0) and np.all(undo['new_classes']==1)
    assert all(set(undo['lnt_local'][undo['lnt_node']==i])=={0,1,2,3} for i in expected)
    assert sum(len(w[0]) for w in native.writes)==count
    session.close()
    print('collection',path.name,expected,count,flush=True)

with tempfile.TemporaryDirectory() as temp:
    folder=Path(temp)
    sources,lnts=zip(*(member(folder,i,ext) for i,ext in enumerate(['las','laz','las'])))
    path=folder/'loaded.lntset'
    write_collection(path,lnts,sources)
    process(path,sources,[0,1,2])
    process(path,sources,[1],[np.array([[99.,-1.],[111.,-1.],[111.,11.],[99.,11.]])])
    process(lnts[0],sources[:1],[0])
    # Verify that a failure on the second file never writes the first file.
    app=QObject()
    app.active_ptc_schema={0:{},1:{}}
    native=Native()
    app._lnt_main_view=SimpleNamespace(lnt_path=str(path),native=native)
    app.undo_stack=[]
    app.data={}
    session=Session(app)
    def classify(session,emit):
        data=session.prepare(emit)
        if session.source==str(sources[1]):
            raise InterruptedError('cancelled')
        before=data['classification']
        return before,np.ones_like(before),{}
    try:
        session.classify_collection(classify,None,lambda:None,lambda *_:None)
    except InterruptedError:
        assert session.pending is None and not native.writes
    else:
        raise AssertionError('cancellation ignored')
    session.close()
    missing=folder/'missing.lntset'
    write_collection(missing,lnts,[sources[0],folder/'absent.laz',sources[2]])
    app._lnt_main_view.lnt_path=str(missing)
    session=Session(app)
    try:
        session.classify_collection(classify,None,lambda:None,lambda *_:None)
    except ValueError as exc:
        assert 'absent.laz' in str(exc) and not native.writes
    else:
        raise AssertionError('missing file accepted')
    session.close()
    print('Cancellation and missing file preflight OK')
    for src in sources:
        assert np.all(np.asarray(laspy.read(src).classification)==0)
