"""Exact dual bounds and rational feasible price witnesses for a finite set of vanilla books."""

from collections import Counter
from fractions import Fraction


def rational(value):
    return Fraction(str(value))


def exact_problem(rows, predictions, favorite):
    n=len(rows)
    groups=Counter(r["series"] for r in rows)
    total=sum(min(n_s,8) for n_s in groups.values())
    ratios,low,high,coef=[],[],[],[]
    constant=Fraction(0)
    for i,row in enumerate(rows):
        f,d,k,s=[rational(row[name]) for name in ("F","D","K","scale")]
        bid,ask=rational(row["bid"]),rational(row["ask"])
        ratio=k/f
        df=d*f
        parity=1-ratio if row["cp"]=="P" else 0
        low.append(max(0,1-ratio,bid/df+parity))
        high.append(min(1,ask/df+parity))
        ratios.append(ratio)
        a,b=[rational(predictions[j][i]) for j in (favorite,1-favorite)]
        ng=groups[row["series"]]
        w=Fraction(min(ng,8),total*ng)*(b-a)/s**2
        coef.append(-2*df*w)
        constant+=w*(a+b+2*df*parity)
    matrix=[]
    for series in sorted(groups):
        ids=sorted((i for i in range(n) if rows[i]["series"]==series),key=lambda i:ratios[i])
        for i,j in zip(ids,ids[1:]):
            matrix.append(({i:-1,j:1},Fraction(0)))
            matrix.append(({i:1,j:-1},ratios[j]-ratios[i]))
        for i,j,k in zip(ids,ids[1:],ids[2:]):
            lam=(ratios[j]-ratios[i])/(ratios[k]-ratios[i])
            matrix.append(({i:lam-1,j:1,k:-lam},Fraction(0)))
        if len(ids)>1:
            i,j=ids[:2]
            lam=ratios[i]/ratios[j]
            matrix.append(({i:1,j:-lam},1-lam))
    return low,high,matrix,coef,constant


def feasible(z,problem):
    lo,hi,matrix,_,_=problem
    return (len(z)==len(lo) and all(a<=x<=b for x,a,b in zip(z,lo,hi)) and
            all(sum(c*z[i] for i,c in row.items())<=bound for row,bound in matrix))


def lower_bound(problem,sign,multipliers,den):
    lo,hi,matrix,c,constant=problem
    if len(multipliers)!=len(matrix) or den<=0 or any(x<0 for x in multipliers):
        raise ValueError("multiplicateurs duaux invalides")
    residual=[sign*v for v in c]
    lower=sign*constant
    for (row,cap),num in zip(matrix,multipliers):
        weight=Fraction(num,den)
        lower-=weight*cap
        for i,value in row.items():
            residual[i]+=weight*value
    return lower+sum(g*(a if g>=0 else b) for g,a,b in zip(residual,lo,hi))


def verify_certificate(rows,prices,favorite,claim):
    task=exact_problem(rows,prices,favorite)
    den=claim["denominator"]
    lower=lower_bound(task,1,claim["dual_min"],den)
    upper=-lower_bound(task,-1,claim["dual_max"],den)
    if lower>upper:
        raise ValueError("bornes inversées")
    scale=10**9
    safe_low=(lower*scale).__floor__()
    safe_high=(upper*scale).__ceil__()
    if [safe_low,safe_high]!=claim["bounds_nano"]:
        raise ValueError("bornes arrondies différentes du certificat")
    scores=[]
    for vertex in claim["feasible_normalized_calls"]:
        z=list(map(Fraction,vertex))
        if not feasible(z,task):
            raise ValueError("témoin rationnel hors des carnets ou de la forme")
        scores.append(task[4]+sum(g*x for g,x in zip(task[3],z)))
    if not scores:
        raise ValueError("boîte vide ou absence de témoin")
    return {"lower":safe_low/scale,"upper":safe_high/scale,
            "certified_preference_for_selected":lower>0,
            "both_rankings_possible":min(scores)<0<max(scores),
            "witness_scores":[float(v) for v in scores]}


def issue_certificate(rows,prices,favorite):
    import numpy as np
    from scipy.optimize import linprog

    problem=exact_problem(rows,prices,favorite)
    lo,hi,matrix,coef,_=problem
    n=len(lo)
    A=np.zeros((len(matrix),n))
    cap=np.array([float(bound) for _,bound in matrix])
    for j,(row,_) in enumerate(matrix):
        for i,c in row.items():
            A[j,i]=float(c)
    bounds=list(zip(map(float,lo),map(float,hi)))
    if any(a>b for a,b in bounds):
        return {"verified":False,"reason":"intersection vide aux bornes de prix"}
    options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
    sides=np.vstack((A,np.eye(n),-np.eye(n)))
    interior=linprog(np.r_[np.zeros(n),-1.],A_ub=np.column_stack((sides,np.ones(len(sides)))),
                     b_ub=np.r_[cap,np.array(hi,dtype=float),-np.array(lo,dtype=float)],
                     bounds=bounds+[(0,1)],method="highs",options=options)
    if not interior.success:
        return {"verified":False,"reason":"aucun témoin de forme dans les carnets"}
    center=list(map(rational,interior.x[:-1]))
    if not feasible(center,problem):
        return {"verified":False,"reason":"témoin intérieur rationnel non vérifié"}
    denominator=10**10
    result={"denominator":denominator,"feasible_normalized_calls":[]}
    bounds_safe=[]
    for key,sign in (("min",1),("max",-1)):
        sol=linprog(sign*np.array(coef,dtype=float),A_ub=A,b_ub=cap,bounds=bounds,method="highs",options=options)
        if not sol.success:
            raise ArithmeticError(sol.message)
        dual=[max(0,round(-float(x)*denominator)) for x in sol.ineqlin.marginals]
        result["dual_"+key]=dual
        bound=sign*lower_bound(problem,sign,dual,denominator)
        bounds_safe.append((bound*10**9).__floor__() if sign==1 else (bound*10**9).__ceil__())
        vertex=list(map(rational,sol.x))
        # Move a decimal approximation of a boundary vertex towards a verified rational interior.
        for power in (20,16,12,9,6,3,0):
            e=Fraction(1,10**power)
            candidate=[(1-e)*x+e*y for x,y in zip(vertex,center)]
            if feasible(candidate,problem):
                result["feasible_normalized_calls"].append([str(x) for x in candidate])
                break
    result["bounds_nano"]=bounds_safe
    result["diagnostic"]=verify_certificate(rows,prices,favorite,result)
    result["verified"]=True
    return result
