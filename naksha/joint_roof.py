"""Deterministic roof evidence for the building and height-band passes."""
from dataclasses import replace
import time
import numpy as np
from scipy.spatial import cKDTree
from . import native_kernels
from . import threads


def missed_planes(points, params, detect, cancel, echoes):
    """Search connected patches of smooth elevated cells, ignoring mixed cells."""
    if len(points) < 32:
        return []
    cell = min(params.cell_size_m, np.sqrt(params.min_area_m2) / 3)
    origin = points[:, :2].min(0)
    stride = int(np.ptp(points[:, 1]) / cell) + 2
    keys = np.floor((points[:, 0]-origin[0])/cell).astype(np.int64)*stride
    keys += np.floor((points[:, 1]-origin[1])/cell).astype(np.int64)
    unique, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    cancel()
    # Vertical dispersion first, including the relief of a pitched roof.
    z = points[:, 2] - points[0, 2]
    mean = np.bincount(inv, weights=z)/counts
    var = np.bincount(inv, weights=(z-mean[inv])**2)/counts
    smooth = (counts >= 6) & (var < (0.33*cell)**2)
    # Require adjacent support before fitting. Isolated cells cannot form a roof.
    adjacent = np.zeros(len(unique), np.int8)
    for step in (1, stride):
        ix = np.searchsorted(unique, unique+step)
        left = np.flatnonzero(smooth & (ix < len(unique)))
        right = ix[left]
        good = ((unique[left]+step == unique[right]) & smooth[right]
                & (np.abs(mean[left]-mean[right]) < cell))
        adjacent[left[good]] += 1
        adjacent[right[good]] += 1
    ids = np.flatnonzero((adjacent >= 2)[inv])
    if len(ids) < 24:
        return []
    # Average dense returns within subcells before plane detection. Never
    # write these centroids to the cloud. Revalidate original returns below.
    fine = replace(params, cell_size_m=cell)
    sub = cell/4.
    key = np.floor((points[ids,0]-origin[0])/sub).astype(np.int64)*(stride*4)
    key += np.floor((points[ids,1]-origin[1])/sub).astype(np.int64)
    _, group, size = np.unique(key,return_inverse=True,return_counts=True)
    group = group.reshape(-1)
    centroids = np.column_stack([np.bincount(group,weights=points[ids,k])/size for k in range(3)])
    echo = None if echoes is None else np.bincount(group,weights=echoes[ids])/size >= .5
    order = np.argsort(group,kind='stable')
    starts = np.r_[0,size.cumsum()]
    cancel()
    result = []
    for p in detect(centroids, fine, cancel, echo):
        cells = p['inlier_indices']
        if len(cells)<16 or p['inlier_fraction'] < .82 or p['planarity'] < .97:
            continue
        # Expand the accepted cells once, preserving point identifiers.
        idx = np.repeat(starts[cells]-np.r_[0,size[cells].cumsum()[:-1]],size[cells])
        i = ids[order[idx+np.arange(len(idx))]]
        r = np.abs((points[i]-p['mean']) @ p['normal'])
        good = r <= params.z_tolerance_m
        if (len(i) >= 24 and good.mean() >= .78 and
                np.unique(keys[i[good]]).size*cell**2 >= .75*params.min_area_m2):
            result.append(dict(p, inlier_indices=i[good], supplemental=True))
    return result


def robust_model(x, plane, tol):
    # Fixed sample order and seed. Avoid a large point-by-hypothesis matrix.
    sample = x[::max(1, (len(x)+1023)//1024)]
    centre = sample.mean(0)
    local = sample-centre
    rng = np.random.default_rng(718)
    a,b,c = local[rng.integers(len(sample), size=(3,32))]
    normals = np.cross(b-a,c-a)
    normals /= np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
    ok = np.abs(normals @ plane['normal']) > .94
    normals = np.vstack((plane['normal'],normals[ok]))
    offsets = np.r_[(plane['mean']-centre) @ plane['normal'],
                    np.einsum('ij,ij->i',a[ok],normals[1:])]
    residual = np.abs(local @ normals.T-offsets)
    score = np.minimum(residual, tol*.65).sum(0)
    keep = residual[:,score.argmin()] < tol*.75
    if keep.sum() < max(8,.55*len(sample)):
        return plane['mean'],plane['normal'],tol,False
    for _ in range(2):
        q = local[keep]
        m = q.mean(0)
        eig,vec = np.linalg.eigh((q-m).T @ (q-m)/len(q))
        n = vec[:,0]
        r = (local-m) @ n
        noise = 1.4826*np.median(np.abs(r-np.median(r)))
        band = min(tol,max(.18*tol,3.5*noise))
        keep = np.abs(r) <= band
        if keep.sum() < 8:
            return plane['mean'],plane['normal'],tol,False
    return centre+m,n,band,bool(eig[1] > 12*eig[0] and abs(n@plane['normal'])>.96)


def pca(x, rows):
    result = native_kernels.pca_batch(x,rows,roof=True)
    if result is not None:
        return result
    q = x[rows]
    q -= q.mean(1,keepdims=True)
    ev,axes = np.linalg.eigh(q.transpose(0,2,1)@q/rows.shape[1])
    return np.maximum(ev,0),axes[:,:,0]


def evidence(points, candidates, planes, plane_ids, nearest, distance, after, building,
             tol, cancel):
    """Return sparse decisions. Only original elevated writable candidates participate."""
    start = time.perf_counter()
    models = [robust_model(points[p['inlier_indices']],p,tol) for p in planes]
    centres,normals,bands,valid = map(np.asarray,zip(*models))
    # Use the assignment index to bound both PCA scales to the roof neighbourhood.
    context = np.flatnonzero(distance <= 2.5)
    if len(context)<20:
        return np.empty(0,int),np.empty(0,int),{}
    x = np.ascontiguousarray(points[context])
    tree = cKDTree(x)
    add,drop = [],[]
    protected = gpu_count = 0
    try:
        from gui.ground_ptd_vulkan import conservative_vulkan_prefilter
    except ImportError:
        conservative_vulkan_prefilter = None
    for first in range(0,len(x),16384):
        cancel()
        j = np.arange(first,min(first+16384,len(x)))
        i = context[j]
        g = plane_ids[nearest[i]]
        roof = after[candidates[i]] == building
        if conservative_vulkan_prefilter is not None and len(j)>=4096:
            gate = conservative_vulkan_prefilter(x[j],centres[g],normals[g],float(tol))
            if gate is not None:
                gpu_count += len(j)
                keep = roof | np.asarray(gate['keep'],bool)
                j,i,g,roof = (a[keep] for a in (j,i,g,roof))
        r = np.abs(np.einsum('ij,ij->i',x[j]-centres[g],normals[g]))
        take = valid[g] & (roof | ((r < bands[g]) & (distance[i] < 1.6)))
        if not take.any():
            continue
        j,i,g,r,roof = (arr[take] for arr in (j,i,g,r,roof))
        # Geometrically spaced ranks cover dense roofs without transferring
        # all intermediate neighbours to the native covariance kernel.
        ranks = np.unique(np.r_[1:9,np.linspace(10,min(128,len(x)),20).astype(int)])
        d,nb = tree.query(x[j],k=ranks,workers=threads.count())
        e1,n1 = pca(x,nb[:,:15])
        e2,n2 = pca(x,nb)
        spacing = np.maximum(.01,d[:,4]/2)
        band = bands[g]
        spread = np.sqrt(e2[:,0])
        dot = lambda a,b: np.abs(np.einsum('ij,ij->i',a,b))
        align = np.minimum(dot(n1,n2),dot(n2,normals[g]))
        scatter = np.minimum(e1[:,0]/np.maximum(e1[:,1],1e-10),
                             e2[:,0]/np.maximum(e2[:,1],1e-10))
        # Require connected inliers of this exact plane on multiple sides.
        delta = x[nb]-x[j,None,:]
        support = np.abs(np.einsum('ijk,ik->ij',x[nb]-centres[g,None,:],normals[g])) <= band[:,None]
        support &= (d <= np.minimum(1.6,12*spacing)[:,None]) & (d>0)
        support &= plane_ids[nearest[context[nb]]] == g[:,None]
        count = support.sum(1)
        balance = np.linalg.norm((delta[:,:,:2]*support[:,:,None]).sum(1),axis=1)
        balance /= np.maximum((d*support).sum(1),1e-9)
        margin = np.clip(.12+band/(spacing*8),.13,.32)
        planar = ((align > .9) & (spread < band*.7) & (e2[:,1] > 8*e2[:,0])
                  & (r < band*(1-margin)) & (count >= 8))
        protected += int((roof & planar).sum())
        # Permit growth only along a continuous surface connected to
        # actual assigned roof points. A candidate cannot seed another
        # candidate in the same pass.
        linked = support & (after[candidates[context[nb]]] == building)
        links = linked.sum(1)
        closest = np.min(np.where(linked,d,np.inf),axis=1)
        grow = (~roof & planar & (balance < .58) & (links >= 4)
                & (closest <= 3*spacing) & (distance[i] <= 12*spacing))
        # An isolated branch near the plane can have a small absolute residual.
        # Demand scattering at BOTH scales and a discontinuity before rejecting.
        reject = (roof & (scatter > .16+margin*.25) & (align < .78)
                  & (spread > band*.55) & (r > band*(1+margin)) & (count < 8))
        # Points hanging off a boundary can be close to an extrapolated
        # plane while their measured neighbourhood has no supporting sheet.
        canopy = ((scatter > .22) & (align < .78) & (spread > .07)
                  & ((balance > .75) | (count < 5)))
        reject |= roof & canopy & (r > .45*band)
        # At dense scan spacing, the nearest few returns can be almost
        # coincident. Check the larger-scale sheet independently.
        diffuse = (e2[:,0] > .38*e2[:,1]) & (spread > .09) & (align < .68)
        reject |= roof & diffuse & (count < 9) & (r > .35*band)
        reject |= roof & (r > 1.6*band) & (spread > band) & (align < .8) & (scatter > .14)
        add.append(candidates[i[grow]])
        drop.append(candidates[i[reject]])
    join = lambda arrays: np.concatenate(arrays) if arrays else np.empty(0,np.intp)
    added,removed = join(add),join(drop)
    return added,removed,dict(protected=protected,recovered=len(added),released=len(removed),
                              evaluated=len(x),vulkan_candidates=gpu_count,seconds=time.perf_counter()-start)
