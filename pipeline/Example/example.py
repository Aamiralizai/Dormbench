"""Synthetic illustration of the rank-score and nine splits used in Figure 2D.
Run python example.py [--check]. No packages or network needed (Python 3.10+).
"""
import csv, sys
from pathlib import Path
from statistics import mean
from collections import defaultdict

here = Path(__file__).resolve().parent
def read(name):
    with (here / name).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))

features = read("features.tsv")
groups = {g: [i for i, f in enumerate(features) if f["role"] == g]
          for g in ["up", "down", "marker"]}
assert min(len(groups[g]) for g in ("up", "down")) >= 20
def unit(values):
    v = list(values)
    assert min(v) >= 0 and sum(v) > 0
    return [x/sum(v) for x in v]
def combine(vectors, weights):
    return [sum(x*w for x,w in zip(col, weights)) for col in zip(*vectors)]
def mix(a,b,f):
    return combine([a,b], [1-f,f])
def score(v):
    # Average ranks of ties, divided by the feature count.
    ranks = [(sum(t<x for t in v) + (v.count(x)+1)/2)/len(v) for x in v]
    return mean(ranks[i] for i in groups["up"]) - mean(ranks[i] for i in groups["down"])
def mass(v):
    return sum(v[i] for i in groups["marker"])
samples = {r["profile"]: unit(float(r[f["id"]]) for f in features)
           for r in read("counts.tsv")}
def background(d):
    return combine([samples[d+"_"+g] for g in ("CAF","Endo","Immune")], [1/3]*3)
training = [(samples[d+"_Tumor"], background(d)) for d in ["Cal1","Cal2","Cal3"]]
lo = mean(mass(t) for t,b in training)
hi = mean(mass(b) for t,b in training)
shares = [0,.2,.5,.8]
beta = sum(f*mean(score(mix(t,b,f))-score(t) for t,b in training)
           for f in shares) / sum(f*f for f in shares)
assert hi > lo and beta > 0
print(f"lo={lo:.9f} hi={hi:.9f} beta={beta:.9f}")
libraries = ["Zero1","Zero2","Zero3","Full1","Full2","Full3"]
pure = {k: score(samples[k]) for k in libraries}
rows = ["donor\tshare\tzero_id\tfull_id\tcutoff\tmethod\tzero_score\tfull_score\tzero_call\tfull_call"]
rates = defaultdict(list)
for d in ("Test1","Test2"):
    for f in shares[1:]:
        for z in libraries[:3]:
            for h in libraries[3:]:
                cutoff = mean(pure[k] for k in libraries if k not in (z,h))
                pair = [mix(samples[k],background(d),f) for k in (z,h)]
                raw = [score(v) for v in pair]
                est = [min(1,max(0,(mass(v)-lo)/(hi-lo))) for v in pair]
                for method, fraction in [("raw",[0,0]),("adjusted",est),("known",[f,f])]:
                    values = [s-beta*b for s,b in zip(raw,fraction)]
                    calls = [int(x >= cutoff) for x in values]
                    rates[f,method,d].append(calls)
                    rows.append("\t".join(map(str,[d,f,z,h,f"{cutoff:.9f}",method,
                                *(f"{x:.9f}" for x in values),*calls])))
summary = ["share\tmethod\tzero_rate\tfull_rate\tboth_criteria"]
for f in shares[1:]:
    for method in ("raw","adjusted","known"):
        zero,full = (mean(mean(pair[j] for pair in rates[f,method,d])
                          for d in ("Test1","Test2")) for j in [0,1])
        summary.append(f"{f}\t{method}\t{zero:.9f}\t{full:.9f}\t{zero<=.05 and full>=.8}")
print("\n".join(summary))
for name,records in [("calls",rows),("rates",summary)]:
    result = "\n".join(records)+"\n"
    if "--check" in sys.argv:
        if result != (here/("expected_"+name+".tsv")).read_text():
            raise SystemExit(name+" deviates from the reference output")
        print(name+" verified")
    else:
        Path(name+".tsv").write_text(result, encoding="utf8")

