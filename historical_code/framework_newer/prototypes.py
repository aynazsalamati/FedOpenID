"""Prototype statistics exchanged by simulated clients for a fixed encoder version."""
import numpy as np

def client_statistics(embeddings, labels, classes):
    h=np.asarray(embeddings,dtype=np.float64); y=np.asarray(labels)
    if h.ndim!=2 or len(h)!=len(y) or not np.isfinite(h).all(): raise ValueError('Invalid embeddings')
    if ((y<0)|(y>=classes)).any(): raise ValueError('Only known class labels are allowed')
    counts=np.bincount(y,minlength=classes).astype(np.int64)
    sums=np.zeros((classes,h.shape[1])); squares=np.zeros_like(sums)
    np.add.at(sums,y,h); np.add.at(squares,y,h*h)
    return counts,sums,squares

def aggregate_statistics(updates, variance_floor=1e-4):
    if not updates or variance_floor<=0: raise ValueError('No statistics or invalid variance floor')
    counts=sum((u[0] for u in updates)); sums=sum((u[1] for u in updates)); squares=sum((u[2] for u in updates))
    if np.any(counts<=0): raise ValueError(f'Prototype unavailable for classes: {np.flatnonzero(counts<=0).tolist()}')
    means=sums/counts[:,None]
    # Pooled within-class diagonal population variance; clip cancellation before floor.
    residual=(squares - counts[:,None]*means**2).sum(axis=0)/counts.sum()
    variance=np.maximum(residual,variance_floor)
    if not np.isfinite(means).all() or not np.isfinite(variance).all(): raise ValueError('Nonfinite statistics')
    return means,variance,counts

def distance(embeddings,means,variance):
    return np.min(np.sum((embeddings[:,None,:]-means[None,:,:])**2/variance,axis=2),axis=1)
