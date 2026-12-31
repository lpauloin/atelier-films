import sys,time;sys.path.insert(0,'work/t')
import plans, cv2, numpy as np
from atelier.terrain import flight
net=lambda a:cv2.Laplacian(cv2.cvtColor(a[540:],cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()
R=[]
for nom,t0 in (("V_ville2b",4.9),("V_bus2",4.5),("V_bus1",4),("V_landrukb",6.5)):
    p=[p for p in plans.L if getattr(p.vue,"nom",0)==nom][0];v=p.vue;d=p.t1-p.t0;S=v.scenario();N=S["camera"][-1][0];F=__import__("annapurna")._suite(nom);l=[];A=[];B=[];tt=time.time()
    for k in range(12):
        t=t0+k/30;y=flight._rythme(nom,(t-.25)/(d-.5))*N;i=int(y);f=y-i;a=v.fond(y/30,1920,1080);A.append(net(a));B.append(net(cv2.addWeighted(cv2.imread(F[i]),1-f,cv2.imread(F[i+1]),f,0)))
        if k in(3,4,5):l.append(cv2.resize(a[300:1080],(800,325)))
    R.append(np.hstack(l));print(nom,"nouveau",np.round(np.array(A)/max(A),2),"ancien",np.round(np.array(B)/max(B),2),round(time.time()-tt,1),"s")
cv2.imwrite("work/t/relu/n6.jpg",np.vstack(R))
