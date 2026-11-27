"""Preserve prices of explicit traded vanilla portfolios in the marginal correction."""

import numpy as np
from scipy import sparse


def traded_baskets(rows):
    """Finite trapezoidal log-contract weights on listed OTM legs within +/-0.10 log strike."""
    all_weights, names = [], []
    for series in sorted({r["series"] for r in rows}):
        ids=sorted((i for i,r in enumerate(rows) if r["series"]==series and abs(r["k"])<=.10),
                   key=lambda i:rows[i]["K"])
        if len(ids)<4 or not rows[ids[0]]["k"]<0<rows[ids[-1]]["k"]:
            continue
        x=np.array([rows[i]["K"]/rows[i]["F"] for i in ids])
        if np.any(np.diff(x)<=0):
            raise ValueError("strikes dupliqués dans le panier de vanilles")
        width=np.empty(len(x))
        width[0],width[-1]=(x[1]-x[0])/2,(x[-1]-x[-2])/2
        width[1:-1]=(x[2:]-x[:-2])/2
        shares=width/x**2
        vec=np.zeros(len(rows))
        vec[ids]=shares/shares.sum()
        all_weights.append(vec)
        names.append(series)
    return sparse.csr_matrix(np.array(all_weights).reshape(-1,len(rows))),names


def basket_report(rows, weights, names, raw, model_prices):
    lo,hi=[weights@np.array([r[k] for r in rows]) for k in ("bid","ask")]
    reference=(weights@raw.T).T
    actual=(weights@model_prices.T).T
    out=[]
    for j,name in enumerate(names):
        legs=[{"K":rows[i]["K"],"cp":rows[i]["cp"],"weight":float(w)}
              for i,w in zip(weights[j].indices,weights[j].data)]
        out.append({"series":name,"legs":legs,"bid":float(lo[j]),"ask":float(hi[j]),
                    "affine_price":reference[:,j].tolist(),"hybrid_price":actual[:,j].tolist(),
                    "max_replication_error_points":float(max(abs(actual[:,j]-reference[:,j]))),
                    "affine_in_book":[bool(lo[j]<=p<=hi[j]) for p in reference[:,j]]})
    return out
