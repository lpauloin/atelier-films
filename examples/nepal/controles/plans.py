import sys;sys.path[:0]=['../atelier','../atelier/styles','.']
import voyage
from atelier import project
from atelier.core import montage
L,S,T=montage.layout(voyage.film())
if __name__=="__main__":
    for i,p in enumerate(L):
        v=p.vue;n=type(v).__name__;tr=p.tr if isinstance(p.tr,str) else type(p.tr).__name__
        if n not in("Vue",) or tr=="fondu" or (i and type(L[i-1].vue).__name__ in("Suite","Trajet")):print(i,p.chap,n,getattr(v,"nom",getattr(v,"n",getattr(v,"ns",""))),tr,getattr(p,"dt",""),round(p.t0,2),round(p.t1-p.t0,2),"pas",round(p.pas,3))
    print(T);import json;r=json.load(open("work/rythme.json"));print({k:v["dur"] for k,v in r.items()});print([(s[0],round(s[1],1),round(s[3],1)) for s in S])
