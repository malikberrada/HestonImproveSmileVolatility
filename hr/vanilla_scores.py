"""Paired, spread-aware decisions on unmodified observed vanilla quotes."""

import hashlib
import json

import numpy as np

from .vanilla_design import unit_weights
from .vanilla_fit import robust_residual


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def book_masks(rows, prices):
    bid=np.array([r["bid"] for r in rows])
    ask=np.array([r["ask"] for r in rows])
    return (prices>=bid)&(prices<=ask)


def labels(inside):
    return np.select([inside[0]&inside[1],inside[0],inside[1]],["both","only_a","only_b"],default="neither")


def loss_pair(rows,prices):
    scale=np.array([r["scale"] for r in rows])
    mid=np.array([r["mid"] for r in rows])
    return robust_residual((prices-mid)/scale)**2 @ unit_weights([r["series"] for r in rows])


def choose(records):
    ranking=[]
    for (scheme,share),folds in records.items():
        rows=[r for block,_ in folds for r in block]
        prices=np.hstack([p for _,p in folds])
        losses=loss_pair(rows,prices)
        favorite=int(np.argmin(losses))
        inside=book_masks(rows,prices)
        weights=unit_weights([r["series"] for r in rows])
        net=float(weights@(inside[favorite].astype(float)-inside[1-favorite]))
        ranking.append({"scheme":scheme,"share":share,"risk":float(losses.mean()),"favorite":favorite,
                        "losses":losses.tolist(),"net_exclusive_weighted":net,
                        "union_coverage":float(weights@inside.any(axis=0)),"n":len(rows)})
    threshold=1.05*min(x["risk"] for x in ranking)+1e-12
    admitted=[r for r in ranking if r["risk"]<=threshold]
    win=min(admitted,key=lambda r:(-r["net_exclusive_weighted"],-r["union_coverage"],r["risk"],r["scheme"],r["share"]))
    return win,ranking,threshold


def assess(rows,prices,favorite):
    prices=np.asarray(prices)
    if prices.shape!=(2,len(rows)) or not np.isfinite(prices).all():
        raise ValueError("deux prévisions finies requises pour chaque contrat")
    bid,ask,mid,scale=[np.array([r[k] for r in rows]) for k in ("bid","ask","mid","scale")]
    half=(ask-bid)/2
    inside=book_masks(rows,prices)
    cats=labels(inside)
    a,b=prices[favorite],prices[1-favorite]
    # Squared loss difference (rival minus selected) is affine in the unobserved fair price.
    at_bid=(b-a)*(b+a-2*bid)/scale**2
    at_ask=(b-a)*(b+a-2*ask)/scale**2
    minimum,maximum=np.minimum(at_bid,at_ask),np.maximum(at_bid,at_ask)
    weights=unit_weights([r["series"] for r in rows])
    worst=np.maximum(bid-prices,np.maximum(prices-ask,0))
    diff=abs(prices[1]-prices[0])
    return {"n":len(rows),**{v:int(sum(cats==v)) for v in ("both","only_a","only_b","neither")},
            "coverage":inside.sum(axis=1).tolist(),"union":int(sum(inside.any(axis=0))),
            "rmse_points":np.sqrt(np.mean((prices-mid)**2,axis=1)).tolist(),
            "mean_distance_to_book_points":worst.mean(axis=1).tolist(),
            "proper_validation_loss":loss_pair(rows,prices).tolist(),
            "max_gap_points":float(max(diff)),
            "max_gap_in_halfspreads":float(max(diff[half>0]/half[half>0])) if any(half>0) else None,
            "gap_exceeds_full_spread":int(sum(diff>2*half)),
            "squared_loss_advantage_bounds":[float(weights@minimum),float(weights@maximum)],
            "squared_loss_advantage_at_mid":float(weights@((minimum+maximum)/2)),
            "strictly_closer_for_all_marks":[int(sum(minimum>0)),int(sum(maximum<0))],
            "favorite_preferred_over_entire_box":bool(weights@minimum>0)}


def transitions(prior,current):
    order=("both","only_a","only_b","neither")
    return {a:{b:int(sum((prior==a)&(current==b))) for b in order} for a in order}
