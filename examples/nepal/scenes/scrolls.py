"""rouleaux.py: writes the R_* scenarios (pull back from one photo on the prayer wheel, dive into another) and the photos to paste on it"""
import sys,json,math,os,numpy as np
sys.path[:0]=['../atelier','../atelier/styles','.','work/t']
import cv2;from shots import L
from atelier.terrain.flight import _frozen
from atelier.terrain.scroll import ss
RM,HM_,XM,SPACING,F=2.6,8.4,8.6,19.,24.;width=2*math.pi/3*.88;R=RM*1.012;l=width*R;hp=l/(16/9);zh=HM_-1.5;nr=int(zh//hp);gap=(zh-nr*hp)/(nr+1);assert nr==2
class Panel:
    """panel k (0-2), row j (0 bottom, 1 top) of prayer wheel n, side sx"""
    def __init__(s,n,sx,j,k):
        s.m=2*n+(sx>0);s.sx=sx;s.y=12+n*SPACING+(SPACING/2 if sx>0 else 0);s.x=sx*XM;s.ip=6*s.m+3*j+k;s.a=2*math.pi*k/3+math.pi/3*j+width/2;s.z=s.y*.5+.6+.25+.75+gap+j*(hp+gap)+hp/2;s.face=0. if sx<0 else math.pi
    def f(s,phi):return {"axis":[s.x,s.y],"z":s.z,"R":R,"l":l,"phi":[float(v) for v in phi]}
D0=l*F/36                                                              # distance at which the photo exactly fills the screen
def write(name,ia,A,B,N,cam,turnA,turnB=None,**k):
    """turnA(n): rotation added to the prayer wheel of A; B on the same wheel or on another one"""
    S=json.load(open("work/scenes/C_ville.json"));S["photos"]=[p for p in S["photos"]];S.update(aspect=16/9,smoothing=1,turn=.012,glow_photos=.30,exposure=.20,sky_strength=.17);pr={};ro={};fe=[]
    def fig(v,end,n):q=f"work/scenes/tx_{name}_{n}.jpg";cv2.imwrite(q,_frozen(v,end,1920,1080),[1,94]);return q
    pA=[A.face+turnA(n) for n in range(N+1)];ro[str(A.m)]=[p-A.a for p in pA];pr[str(A.ip)]=fig(L[ia-1],True,"a");fe.append(A.f(pA))
    if B:
        pB=[p-A.a+B.a for p in pA] if B.m==A.m else [B.face+turnB(n) for n in range(N+1)]
        d=pB[-1]-B.face;assert abs(d-2*math.pi*round(d/2/math.pi))<1e-6,d;ro[str(B.m)]=[p-B.a for p in pB];pr[str(B.ip)]=fig(L[ia+1],False,"b");fe.append(B.f(pB))
    else:fe.append(None)
    S["wheels"]=ro;S["wheel_photos"]=pr;S["sheets"]=fe;S["camera"]=[[n]+[float(x) for x in cam(n)]+[F] for n in range(N+1)];S.update(k);json.dump(S,open(f"work/scenes/{name}.json","w"));print(name,N,"images",round(L[ia].t1-L[ia].t0,2),"s")
def same(name,ia,n,sx,ja,jb,kb,turns,side,far=9.6,N=200,height=0.,**kw):
    """same prayer wheel: pull back, the wheel turns, dive"""
    A=Panel(n,sx,ja,0);B=Panel(n,sx,jb,kb);da=B.a-A.a;T=2*math.pi*turns-da;tr=lambda i:T*ss((i/N-.10)/.80)
    def cam(i):
        u=i/N;s=ss(u/.42)*(1-ss((u-.58)/.42));D=D0*(far/D0)**s;b=ss(u/.5)*(1-ss((u-.5)/.5));z=A.z+(B.z-A.z)*ss((u-.3)/.4);dx=-sx                                   # normal pointing towards the stairway
        th=side*b;ct=np.array([sx*XM,A.y]);p=ct+(R+D)*np.array([dx*math.cos(th),math.sin(th)]);v=ct+np.array([dx*R*(1-b),b*1.6*np.sign(side)*-1]);return [p[0],p[1],z+height*b,v[0],v[1],z+b*.35]
    write(name,ia,A,B,N,cam,tr,**kw)
def towards(p,a,el=0.):return [p[0]+10*math.cos(a)*math.cos(el),p[1]+10*math.sin(a)*math.cos(el),p[2]+10*math.sin(el)]
from atelier.terrain.flight import curve
def crane(K,N):
    """smoothed path, exact start and end; keys: frame, x, y, z, heading, tilt"""
    C=np.array([curve(K,j) for j in range(N+1)]);g_=np.exp(-.5*(np.arange(-30,31)/10.)**2);g_/=g_.sum()
    def cam(i):w=min(1.,i/16,(N-i)/16);w=w*w*(3-2*w);q=C[i]*(1-w)+w*sum(g_[a+30]*C[min(N,max(0,i+a))] for a in range(-30,31));return [*q[:3],*towards(q[:3],q[3],q[4])]
    return cam
if __name__=="__main__":
    i=lambda n:next(k for k,p in enumerate(L) if getattr(p.view,"name","")==n)
    names={getattr(p.view,"name",""):k for k,p in enumerate(L)};g=lambda *q:next(names[x] for x in q if x in names)
    n_=lambda k:int(round((L[k].t1-L[k].t0)*30))
    k=g("ville","R_ville");same("R_ville",k,2,-1,0,1,1,-1,.62,N=n_(k))
    k=g("moulin2","R_moulin2");same("R_moulin2",k,4,1,1,0,2,1,.60,N=n_(k),exposure=-.15,glow_photos=.12,sun=[252,13,9.5])
    k=g("moulin1","R_moulin1");same("R_moulin1",k,1,-1,1,1,2,-1,-.62,N=n_(k))
    # the stairway: from a prayer wheel at the bottom to one higher up, on the other side, looking at the temple in between
    k=g("montee","R_montee");N=n_(k);A=Panel(1,-1,0,0);B=Panel(2,1,1,1);P0=[A.x+R+D0,A.y,A.z];P1=[B.x-R-D0,B.y,B.z]
    K=[[0,*P0,math.pi,0],[.12*N,P0[0]+.7,P0[1]+.1,P0[2]+.05,math.pi*.995,.0],[.30*N,1.2,A.y+1.6,A.z+.5,math.pi*.86,.05],[.50*N,.9,A.y+9.5,A.z+4.9,math.pi*.50,.30],[.70*N,-1.6,B.y-9.0,B.z-3.6,math.pi*.27,.22],[.88*N,P1[0]-1.5,B.y-.7,B.z-.15,math.pi*.03,.0],[N,*P1,0,0]]
    cam=crane(K,N)
    write("R_montee",k,A,B,N,cam,lambda i:1.5*ss((i/N-.08)/.6),lambda i:-1.6*(1-ss((i/N-.25)/.65)))
    # the great gate: we pull back from the last prayer wheel, it opens, and behind it the next flight has already begun
    k=g("porte","R_porte");N=n_(k);A=Panel(6,1,0,0);P0=[A.x-R-D0,A.y,A.z];zs=lambda y:min(y,168)*.5
    K=[[0,*P0,0,0],[.11*N,P0[0]-.8,P0[1],P0[2]+.05,.01,0],[.27*N,-1.4,A.y+.6,A.z+.8,.42,.04],[.46*N,-.6,A.y+7,A.z+4.6,1.42,.20],[.68*N,0,157,zs(157)+7.5,math.pi/2,.10],[.86*N,0,172,84+7.5,math.pi/2,.02],[N,0,184,84+8.5,math.pi/2,0]]
    cam=crane(K,N)
    v=L[k+1];V=v.view.image(.25,v.t1-v.t0+.5,1920,1080).astype(np.float32);h,w=900,240;c=V[:6].reshape(-1,3).mean(0);d=np.linspace(0,1,h)[:,None,None]
    I=np.zeros((1080+h,1920+2*w,3),np.float32);I[h:,w:-w]=V;I[h:,:w]=V[:,w-1::-1];I[h:,-w:]=V[:,:-w-1:-1];r=I[h:h+3].mean(0,keepdims=True);r=cv2.GaussianBlur(np.repeat(r,60,0),(0,0),60)[:1];top=r*np.exp(-(1-d)*h/140)+(1-np.exp(-(1-d)*h/140))*(c*(.62+.38*d));I[:h]=top
    m=np.clip((np.arange(h,h+60)-h)/60,0,1)[:,None,None];I[h:h+60]=I[h:h+60]*m+r*(1-m);I=np.clip(I/255,0,1);I=np.clip((I**1.45)*1.02,0,1)*255;cv2.imwrite("work/scenes/tx_depart.png",I.astype(np.uint8))
    write("R_porte",k,A,None,N,cam,lambda i:-1.2*ss((i/N-.08)/.7),door=[int(.26*N),int(.72*N)],window={"image":"work/scenes/tx_depart.png","d":330,"top":h/1080,"side":w/1920,"strength":1.05},mountain_from=0,on_top=[int(.90*N),N*.08])
