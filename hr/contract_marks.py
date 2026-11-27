"""Independent verification of individual fair-price projections using exact fractions."""
from fractions import Fraction

from .vanilla_certificate import exact_problem, feasible, lower_bound, rational


def verify_marks(rows, certificate):
    zeros=[0]*len(rows)
    lo,hi,matrix,_,_=exact_problem(rows,[zeros,zeros],0)
    if len(certificate["bounds"])!=len(rows) or not feasible(list(map(Fraction,certificate["center"])),(lo,hi,matrix,[],0)):
        raise ValueError("certificat de prix admissibles sans témoin")
    output=[]
    for i,(r,claim) in enumerate(zip(rows,certificate["bounds"])):
        f,d,k=map(rational,(r["F"],r["D"],r["K"]))
        c=[Fraction(0)]*len(rows)
        c[i]=d*f
        task=(lo,hi,matrix,c,-d*(f-k) if r["cp"]=="P" else Fraction(0))
        for name,sign in (("low",1),("high",-1)):
            if sign*lower_bound(task,sign,claim["dual_"+name],certificate["den"])!=Fraction(claim[name]):
                raise ValueError("borne duale différente")
        output.append((max(rational(r["bid"]),Fraction(claim["low"])),min(rational(r["ask"]),Fraction(claim["high"]))))
    return output


def closer_on_interval(pa,pb,lower,upper):
    a,b=rational(pa),rational(pb)
    at_lo=(b-a)*(b+a-2*lower)
    at_hi=(b-a)*(b+a-2*upper)
    if min(at_lo,at_hi)>0:
        return "a"
    if max(at_lo,at_hi)<0:
        return "b"
    return "unresolved"
