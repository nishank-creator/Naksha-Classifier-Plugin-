"""Detect compact, continuous utility shafts without reference samples."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .refinement import _fit_pole_model, _project_pole


def _connected(top, wires):
    if wires is None:
        return False
    indices = wires.query_ball_point(top, 3.5)
    if len(indices) < 5:
        return False
    pts = wires.data[indices]
    pts = pts[np.abs(pts[:,2]-top[2]) <= 2.]
    if len(pts) < 5:
        return False
    vals, axes = np.linalg.eigh(np.cov(pts.T))
    axis = axes[:,-1]
    along = (pts-top) @ axis
    return bool(abs(axis[2]) < .48 and vals[-1] > 5*vals[-2]
                and np.ptp(along) >= 1.6 and np.min(np.linalg.norm(pts[:,:2]-top[:2],axis=1)) < 1.5)


def _shaft(pts, wires, tolerance):
    # Suppress flat ground/crown returns before estimating a principal axis.
    bottom, top = pts[:,2].min(), pts[:,2].max()
    if top-bottom < 3.:
        return None
    # Fit on the central shaft. Base vegetation and crossarms must not
    # dominate the axis when the scanner samples them much more densely.
    trim = min(1.5, .16*(top-bottom))
    inner = pts[(pts[:,2] > bottom+trim) & (pts[:,2] < top-trim)]
    if len(inner) < 14:
        return None
    eig, axes = np.linalg.eigh(np.cov(inner.T))
    if abs(axes[2,-1]) < .93 or eig[1] > .075*eig[2]:
        return None
    step = np.clip((top-bottom)/22,.32,.75)
    params = dict(noise_sigma_m=.025, vertical_slice_m=step, axis_tolerance_m=tolerance)
    model = _fit_pole_model(inner,params,np.random.default_rng(47))
    if model is None or model['verticality'] < .94:
        return None
    # Robust least squares on a true cylinder, with a local origin for
    # large projected coordinates. The slice fit supplies the initial axis.
    from scipy.optimize import least_squares
    centre = model['origin'].copy()
    sample = inner[::max(1,(len(inner)+1023)//1024)]-centre
    def residual(v):
        delta = sample - [v[0],v[1],0.]
        axis = np.array([v[2],v[3],1.])
        axis /= np.linalg.norm(axis)
        return np.linalg.norm(delta-(delta@axis)[:,None]*axis,axis=1)-v[4]
    d = model['direction']
    initial = [0.,0.,d[0]/d[2],d[1]/d[2],model['lower_radius']]
    if not .025 < initial[4] < .6:
        return None
    fit = least_squares(residual,initial,loss='soft_l1',f_scale=.025,max_nfev=24)
    dx,dy,sx,sy,rad = fit.x
    if not fit.success or np.hypot(dx,dy)>.35 or np.hypot(sx,sy)>.36 or not .035<=rad<=.48:
        return None
    axis = np.array([sx,sy,1.])
    model.update(origin=centre+[dx,dy,0.],direction=axis/np.linalg.norm(axis))
    t,r = _project_pole(model,pts)[:2]
    body = (t>=model['tmin']) & (t<=model['tmax'])
    radius = np.median(r[body])
    if not .035 <= radius <= .48:
        return None
    # Require repeated support on the cylindrical shell, not just a narrow
    # bounding box. A conductor can support a partial scan of the shaft.
    width = min(tolerance,max(.035,.42*radius))
    keep = np.abs(r-radius) <= width
    # Reject random shell intersections in densely populated base slices.
    base = pts[:,2]<bottom+trim
    for level in np.unique(np.floor((pts[base,2]-bottom)/step)):
        layer = base & (np.floor((pts[:,2]-bottom)/step)==level)
        if len(pts[layer])>=6 and keep[layer].mean()<.30:
            keep[layer]=False
    if keep.sum() < 16:
        return None
    lo,hi = t[keep].min(),t[keep].max()
    if hi-lo < max(3.,10*radius):
        return None
    connected = _connected(model['origin']+hi*model['direction'],wires)
    bins = np.unique(((t[keep]-lo)/step).astype(int))
    fill = len(bins)/(1+int((hi-lo)/step))
    if fill < (.56 if connected else .72) or np.diff(bins).max()> (5 if connected else 3):
        return None
    if keep[body].mean() < (.58 if connected else .74):
        return None
    if not connected and (not model['cylinder_ok'] or model['angular_coverage'] < .45):
        return None
    # Exclude leafy crowns and branching trunks without conductor support.
    crown = t > hi-.2*(hi-lo)
    if not connected and np.mean(r[crown] > radius+2*width) > .23:
        outside = pts[crown & (r > radius+2*width)]
        if len(outside)<5:
            return None
        values,vec = np.linalg.eigh(np.cov(outside.T))
        if values[-2] > .12*values[-1] or abs(vec[2,-1])>.35:
            return None
    return keep,connected


def detect(xyz, classes, sources, params, writable, cancel, progress):
    dest = int(params.to_class)
    result = classes.copy()
    report = dict(changed=0,poles=0,groups=0,groups_tested=0,connected=0,mode='geometry')
    finite = np.isfinite(xyz).all(axis=1)
    allowed = set(sources)-{dest}
    if params.wire_class is not None:
        allowed.discard(int(params.wire_class))
    ids = np.flatnonzero(finite & writable & np.isin(classes,list(allowed)))
    if len(ids)<16:
        return result,report
    progress(5,'Searching for vertical columns')
    cancel()
    # Sparse half-metre height bins inside 0.75 m cells. Sort once so a
    # candidate never triggers a second scan of the entire point cloud.
    origin = xyz[ids].min(axis=0)
    stride = int((xyz[ids,1].max()-origin[1])/.75)+5
    keys = np.floor((xyz[ids,0]-origin[0])/.75).astype(np.int64)*stride
    keys += np.floor((xyz[ids,1]-origin[1])/.75).astype(np.int64)
    z = np.floor((xyz[ids,2]-origin[2])/.5).astype(np.int64)
    # A stable packed sort preserves the original tie order within a height bin.
    levels = int(z.max()) + 1
    if int(keys.max()) < np.iinfo(np.int64).max // levels:
        order = np.argsort(keys * levels + z, kind='stable')
    else:
        order = np.lexsort((z,keys))
    ids,keys,z = ids[order],keys[order],z[order]
    del order
    starts = np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1]])
    cells = keys[starts]
    occupied = np.add.reduceat(np.r_[True,(keys[1:]!=keys[:-1]) | (z[1:]!=z[:-1])],starts)
    edges = np.r_[starts,len(ids)]
    tall = cells[(occupied>=5)&(z[edges[1:]-1]-z[starts]>=5)]
    del keys,z
    cancel()
    if not len(tall):
        return result,report
    xy = np.column_stack((tall//stride,tall%stride))
    from .gpu_groups import components
    grouped = components(np.column_stack((xy, np.zeros(len(xy)))), 1.5, cancel) if len(xy) >= 150000 else None
    if grouped is None:
        a,b = cKDTree(xy).query_pairs(1.5,output_type='ndarray').T
        graph = coo_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(len(tall),len(tall)))
        count,labels = connected_components(graph,directed=False)
    else:
        count, labels = grouped
    report['groups'] = int(count)
    wires = None
    if params.wire_class is not None:
        rows = np.flatnonzero(finite & (classes==params.wire_class))
        if len(rows):
            wires = cKDTree(xyz[rows])
    group_order = np.argsort(labels,kind='stable')
    bounds = np.r_[0,np.bincount(labels).cumsum()]
    offsets = np.array([i*stride+j for i in (-1,0,1) for j in (-1,0,1)])
    for g in range(count):
        if g%128==0:
            cancel()
            progress(25+int(70*g/count),'Validating pole shafts')
        if bounds[g+1]-bounds[g]>12:
            continue
        group = group_order[bounds[g]:bounds[g+1]]
        if np.ptp(xy[group],axis=0).max()>4:
            continue
        nearby = np.unique(tall[group,None]+offsets)
        ix = np.searchsorted(cells,nearby)
        ix = ix[cells[np.minimum(ix,len(cells)-1)]==nearby]
        if np.sum(edges[ix+1]-edges[ix]) < 16:
            continue
        local = np.concatenate([ids[edges[i]:edges[i+1]] for i in ix])
        report['groups_tested'] += 1
        hit = _shaft(xyz[local],wires,params.tolerance_m)
        if hit is not None:
            mask,link = hit
            result[local[mask]]=dest
            report['poles'] += 1
            report['connected'] += int(link)
    report['changed']=int(np.count_nonzero(result!=classes))
    return result,report
