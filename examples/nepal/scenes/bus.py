"""bus.py: the two bus flights -> work/scenes/V_bus1.json, V_bus2.json"""
import sys;sys.path[:0]=["../atelier","../atelier/styles"];import json,copy,math,numpy as np
from atelier.terrain.trail import trace, road_ground as _solr, _h;REG="route";solr=lambda x,y:_solr(x,y,REG);from atelier.terrain.flight import heading, F0;import trajets
P,S,L=trace("route");T=.26;import os;LIS=float(os.environ.get("LIS",12));CAP=float(os.environ.get("CAP",4));CAM=float(os.environ.get("CAM",5));VI=float(os.environ.get("VI",.45))                                             # length of the bus in km
g=np.exp(-.5*(np.arange(-60,61)/LIS)**2);g/=g.sum();G=np.stack([np.convolve(np.pad(P[:,i],60,mode="edge"),g,"valid") for i in range(3)],1)   # smoothed driving line
at=lambda A,s:np.array([np.interp(s,S,A[:,i]) for i in range(3)]);e=lambda x:(lambda u:u*u*u*(u*(6*u-15)+10))(min(1.,max(0.,x)))
def photo(s,az,dz,l,titre=None,alt=None,dec=0.,ou=None):
    q=at(G,s) if ou is None else np.array([*ou,0.]);v=heading(az);q=q+np.array([-v[1],v[0],0])*dec;d_=P[:,:2]-q[:2];i_=int(np.hypot(*d_.T).argmin());e_=float(np.hypot(*d_[i_]));u_=-d_[i_]/(e_+1e-6);q=q+np.r_[u_,0]*max(0,.38-e_);z=solr(q[0],q[1]);return dict(c=[float(q[0]),float(q[1]),round(z+dz,3)],az=az,l=l,titre=titre,alt=alt,pied=[float(q[0]),float(q[1]),z])
def plein(p):return np.array(p["c"])+heading(p["az"])*p["l"]*26/36
def pour(r):
    global P,S,L,G,REG
    REG=r
    P,S,L=trace(r);G=np.stack([np.convolve(np.pad(P[:,i],60,mode="edge"),g,"valid") for i in range(3)],1)
def vol(nom,sa,sb,N,A,B,etapes,debut=None,loin=2.1,haut=.95,arret=.86,suite=None,montre=0,part=.04,bus=True,coul=None,reg="route",doux=None,survol=0.,**k):
    G,cap_,cam_=globals()["G"],CAP,CAM                                  # doux=(smoothing of the line, look-ahead/look-behind in km, smoothing of the camera): readable bends when the bus crosses the country; survol: passes above the starting photo instead of going through it
    if doux:g_=np.exp(-.5*(np.arange(-240,241)/doux[0])**2);g_/=g_.sum();G=np.stack([np.convolve(np.pad(P[:,i],240,mode="edge"),g_,"valid") for i in range(3)],1);cap_,cam_=doux[1:]
    K=[];pos=[];cap=None;mv=lambda x:sa+(sb-sa)*(lambda u:u*u*(3-2*u) if u<1 else 1.)(min(1.,max(0.,(x-part)/(arret-part))))
    for n in range(N+1):
        x=n/N;s=mv(x);w=at(G,s);w2=at(G,min(S[-1],s+cap_));w0=at(G,max(0,s-cap_));t=(w2-w0)[:2];t/=np.linalg.norm(t);b=at(P,s);b2=at(P,min(S[-1],s+.7));b0=at(P,max(0,s-.7));h=b2-b0;a=math.atan2(h[1],h[0]);cap=a if cap is None else cap+.28*((a-cap+math.pi)%(2*math.pi)-math.pi);c_,s_=math.cos(cap),math.sin(cap)
        hh=sorted(solr(b[0]+T*u*c_-T*v*s_,b[1]+T*u*s_+T*v*c_) for u in(-.3,0,.3) for v in(-.12,.12));z=hh[3]*.6+hh[4]*.4;zz=z if n==0 else pos[-1][2]+.25*(z-pos[-1][2]);z=max(zz,z-.06);vit=(mv(min(1,x+1/N))-mv(max(0,x-1/N)))/2;cah=.5*min(1,vit/.25)
        pos.append([float(b[0]),float(b[1]),float(z+.007+.007*cah*abs(math.sin(n*.75))),cap,.045*cah*math.sin(n*.75+.6),.05*cah*math.sin(n*.41),float(s/(T*.062))])
        l=np.array([t[1],-t[0]]);cote=.7*math.sin(x*math.pi*1.4+.4);p=np.r_[w[:2]-t*loin+l*cote,w[2]+haut];p[2]=max(p[2],max(solr(*(p[:2]+(w[:2]-p[:2])*u)) for u in(0,.12,.25,.4))+.50);c=np.r_[w[:2]+t*1.7,w[2]+.15]*(1-VI)+np.r_[b[:2],z+.05]*VI;f=F0
        if debut is not None:y=1-e((x-.03)/.27);p=p*(1-y)+np.array(debut[0])*y;c=c*(1-y)+np.array(debut[1])*y
        if A:y=1-e(x/.36);q0=plein(A)+heading(A["az"])*3.0*A["l"]*e(x/.20)+np.array([0,0,.5])*e(x/.2);p=p*(1-y)+q0*y;c=c*(1-y)+np.array(A["c"])*y
        if B:y=e((x-.68)/.26);q0=plein(B)+heading(B["az"])*3.2*B["l"]*(1-e((x-.80)/.20))+np.array([0,0,.4])*(1-e((x-.8)/.2));p=p*(1-y)+q0*y;c=c*(1-y)+np.array(B["c"])*y
        if survol:p[2]+=survol*math.exp(-((x-.15)/.055)**2)
        K.append([n,*map(float,p),*map(float,c),f])
    r=np.array(K);q=r.copy();gg=np.exp(-.5*(np.arange(-24,25)/cam_)**2);gg/=gg.sum()
    for i in range(1,8):
        pa=np.r_[2*r[0,i]-r[24:0:-1,i],r[:,i],2*r[-1,i]-r[-2:-26:-1,i]];q[:,i]=np.convolve(pa,gg,"valid")
    d=copy.deepcopy(trajets.V);d.update(camera=[[int(a[0]),*map(float,a[1:])] for a in q],monotone=True,garde=.02,etapes=[A,B],donnees=reg,chaussee=True,eau=True,pres=11.,maille=1,bus={"taille":T,"pos":pos},chemin={"reg":reg,"s":[float(mv(n/N)) for n in range(N+1)],"etapes":etapes,"trou":[.20,.30],"suite":suite},montre=montre);trajets.style(d);d.pop("fil",None);d["repli"]=True;i0=int(.36*N);xy=pos[i0+int(.05*N)][:2];d["topo"]={"onde":[[0,*xy,-2.],[i0,*xy,-1.5],[i0+int(.10*N),*xy,5.],[int(.62*N),*xy,40.],[N,*xy,120.]],"clair":.80,"anneau":.9,"reel":[3.2,4.2]};d["obturateur"]=.05;d["brume_basse"]["force"]=[[0,0.],[i0+int(.04*N),0.],[int(.62*N),1.]]
    d.pop("topo");d["brume_basse"]["force"]=[[0,.55],[N,.8]];d["valeur"]=1.12;d["saturation"]=1.02;d["etages"]=dict(d["etages"],force=0.,neige_force=0.)   # real landscape from start to finish: the map only gives the route
    d["brume"]=[190,d["brume"][1]];d["brume_basse"]=dict(d["brume_basse"],fond=[-200,.75,.0,1.35],epais=.20,densite=.55);d.update(k);d["chemin"]["aller"]=reg=="route2"
    if coul:d["bus"]["couleurs"]=coul
    if not bus:d.pop("bus");d["chemin"].update(trou=None,aller=True);d["obturateur"]=.2
    json.dump(d,open(f"work/scenes/V_{nom}.json","w"));print(nom,N,"sol min",min(a[3]-solr(a[1],a[2]) for a in q))
if __name__=="__main__":
    M=photo(L["Mugling"][0]-3,95,1.15,1.1);K=photo(230.6,178,1.2,1.1,"AUSTRALIAN CAMP","2 055 m",ou=(-4.27,-25.17))
    a=at(G,0);d0=(a[0]+6.2,a[1]-7.2,a[2]+3.6),(a[0]-14,a[1]+13.4,a[2]-.9)
    MATIN=[112,27,6.6];SOIR=[232,27,6.4]
    vol("bus1",.3,L["Mugling"][0]-9,300,None,M,["Katmandou","Galchhi","Malekhu","Mugling"],debut=d0,montre=190,part=.10,soleil=MATIN);vol("bus2",L["Mugling"][0]+2,L["Kande"][0]-.5,300,M,K,["Mugling","Dumre","Damauli","Pokhara","Kande"],suite=190,montre=205,arret=.80,soleil=MATIN,loin=3.6,haut=2.3,doux=(45,10,9))
    pour("route2");Bi=photo(L["Birethanti"][0]+1.5,290,1.1,1.0);Po=photo(L["Pokhara"][0],318,1.0,1.2,"POKHARA");Ka=photo(L["Katmandou"][0]-1,250,1.2,1.5,"KATMANDOU");RB={"bas":[.60,.03,.025],"bande":[.03,.26,.12]}   # the real bus of the return trip: white and red
    vol("pokharab",L["Birethanti"][0]+3,L["Pokhara"][0],240,Bi,Po,["Birethanti"],reg="route2",coul=RB,montre=135,loin=2.1,haut=.95,arret=.84,enseigne=150,soleil=SOIR)
    vol("ville2b",L["Pokhara"][0]+1,L["Katmandou"][0]-1,255,Po,Ka,["Damauli","Mugling","Malekhu"],reg="route2",coul=RB,montre=140,loin=3.6,haut=2.3,doux=(45,10,9),survol=1.1,arret=.86,enseigne=155,soleil=SOIR)
