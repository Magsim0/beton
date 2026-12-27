import numpy as np
import pandas as pd

cols = "cement slag ash water superplastic coarseagg fineagg age".split()
def check(x):
    missing = set(cols) - set(x.columns)
    if missing:
        raise ValueError("Нет поля " + ", ".join(sorted(missing)))
    x = x[cols].astype(float)
    if not np.isfinite(x).all().all() or (x < 0).any().any():
        raise ValueError("Нужны конечные неотрицательные значения")
    if (x[['cement','water','age']] <= 0).any().any() or (x.age % 1 != 0).any():
        raise ValueError("Проверьте цемент, воду и возраст в целых сутках")
    return x

def features(x):
    x = check(x)
    binder = x.cement + x.slag + x.ash
    # Разрешаем разный вклад компонентов в разном возрасте.
    log_age = np.log(x.age)
    return np.column_stack([np.ones(len(x)),x[cols[:-1]], log_age,
        x.water/binder, x.cement*log_age,x.slag*log_age,x.ash*log_age])


def split(raw):
    check(raw)
    assert np.isfinite(raw.strength).all() and (raw.strength > 0).all()
    d = raw.drop_duplicates().copy()
    groups = d.groupby(cols[:-1]).ngroup()
    ids = np.random.default_rng(42).permutation(groups.nunique())
    mask = groups.isin(ids[:len(ids)//5])
    train, test = d[~mask], d[mask]
    assert not set(groups[mask]) & set(groups[~mask])
    return train, test

def chart(a,b,xlabel,ylabel,xmax,ymax,line=False):
    s = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 310" width="100%" style="max-height:43vh;font:15px Arial">'
    for i in range(6):
        x,z = 80+i*128,255-i*44
        s += f'<path d="M80 {z}h640 M{x} 35v220" stroke="#dbe4e6"/><text x="50" y="{z+5}">{ymax*i/5:g}</text><text x="{x-8}" y="276">{xmax*i/5:g}</text>'
    if line:
        s += '<path d="M80 255L720 35" stroke="#dc6239" stroke-width="2"/>'
    for u,v in zip(a,b):
        s += f'<circle cx="{80+640*u/xmax}" cy="{255-220*v/ymax}" r="3.6" fill="#007c78" opacity=".5"/>'
    return s+f'<text x="65" y="23">{ylabel}</text><text x="400" text-anchor="middle" y="302">{xlabel}</text></svg>'


def fit(train):
    return np.linalg.lstsq(features(train), train.strength.to_numpy(), rcond=None)[0]

def predict(x, weights):
    return features(x) @ weights

def tree(x, y, rng=None, depth=0):
    # Минимум 4 наблюдения в листе. Выбираем порог по сумме квадратов ошибок.
    if len(y) < 8 or depth == 12 or np.ptp(y) == 0:
        return y.mean()
    best = None
    loss = np.sum((y-y.mean())**2)
    columns = range(x.shape[1]) if rng is None else rng.choice(x.shape[1], 6, replace=False)
    for j in columns:
        order = x[:,j].argsort()
        a = x[order,j]
        k = np.flatnonzero(a[1:] > a[:-1])+1
        k = k[(k>=4) & (k<=len(y)-4)]
        if not len(k):
            continue
        sums = np.cumsum(y[order])
        left = sums[k-1]
        errors = y@y - left**2/k - (sums[-1]-left)**2/(len(y)-k)
        i = errors.argmin()
        if errors[i] < loss:
            loss = errors[i]
            best = j, (a[k[i]-1]+a[k[i]])/2
    if best is None:
        return y.mean()
    j, cut = best
    m = x[:,j] <= cut
    return j, cut, tree(x[m], y[m], rng, depth+1), tree(x[~m], y[~m], rng, depth+1)

def apply_tree(node, x):
    if not isinstance(node, tuple):
        return np.full(len(x),node)
    j, cut, left, right = node
    m = x[:,j] <= cut
    p = np.empty(len(x))
    p[m] = apply_tree(left,x[m])
    p[~m] = apply_tree(right,x[~m])
    return p

def forest(x,y,z):
    rng = np.random.default_rng(42)
    predictions = []
    for _ in range(40):
        ids = rng.integers(len(y),size=len(y))
        predictions.append(apply_tree(tree(x[ids],y[ids],rng),z))
    return np.mean(predictions,axis=0)
