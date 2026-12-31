import sys,traceback;sys.path[:0]=['../atelier','../atelier/styles','.','work/t']
from shots import L
bad=0
for i,p in enumerate(L):
    T=p.t1-p.t0+.5
    for t in(.05,T*.5,T-.05):
        try:
            a=p.view.image(t,T,640,360);assert a is not None and a.shape[:2]==(360,640),"size"
        except Exception as e:bad+=1;print(i,type(p.view).__name__,getattr(p.view,"name",getattr(p.view,"n","")),round(t,2),repr(e)[:120],"|",traceback.extract_tb(e.__traceback__)[-1][:3]);break
print(len(L),"plans,",bad,"en erreur")
