"""trajets.py: the stages (photos standing in the relief) and the flights between them -> work/scenes/V_*.json"""
import sys;sys.path.insert(0,"../atelier");import json, copy
import sys;sys.path.insert(0,"../atelier");from atelier import project;from atelier.terrain.flight import *
J=lambda n:json.load(open(f"work/scenes/{n}.json"))
V=J("A_sud");SUD=V["camera"];[V.pop(k,None) for k in("photos","camera","roulis","fil","lettres","efface_lettres","monotone")]
BR=dict(brume_basse=J("A_gorge")["brume_basse"],soleil=J("A_gorge")["soleil"],brume=J("A_gorge")["brume"])
def e(x,y,dz,az,l,titre=None,alt=None):return dict(c=[x,y,round(ground(x,y)+dz,3)],az=az,l=l,titre=titre,alt=alt,pied=[x,y,ground(x,y)])
E=dict(ville=e(.35,-5.6,1.75,197,1.,"KATMANDOU"),sud=e(-5.0,-28.6,.95,184,1.),camp=e(-4.27,-25.0,.62,186,1.,"AUSTRALIAN CAMP","2 055 m"),landruk=e(-4.68,-17.9,.95,184,1.),chhomrong=e(-5.3,-12.6,.80,182,1.,"CHHOMRONG","2 197 m"),
 himalaya=e(1.1,-5.05,.95,212,.9,"HIMALAYA","2 842 m"),abc=e(.18,-.05,.75,175,.9,"CAMP DE BASE","4 130 m"),ghandruk=e(-6.47,-17.19,.72,176,1.,"GHANDRUK","2 022 m"),pokhara=e(-7.2,-25.4,1.25,180,1.,"POKHARA"),ville2=e(-4.6,-28.4,1.15,182,1.,"KATMANDOU"))
ETAGES={"force":.42,"neige_force":.35,"neige":[4.5,5.5],"pente":[.56,.80],"c_neige":[.74,.78,.85],"c_rouge":[.26,.085,.042],"c_rouge2":[.22,.130,.075],"desordre":1.8}
def style(d):                                                          # the same mountain everywhere: satellite colors strengthened by altitude band (green, rust, snow), same contrast, same light mist in the distance
    b=d["brume_basse"];d["brume_basse"]=dict(b,densite=1.05,lueur=.12,voile=.004) if b["densite"]>1 else dict(b,densite=1.,epais=.24,fond=[-26,.85,1.6,3.75],trous=[.42,.60],voile=.0012,lueur=.22)
    d.update(etages=ETAGES,look="AgX - High Contrast",valeur=min(d["valeur"],1.),dessus=.05,couleur_lettres=[1,.62,.07],lueur_lettres=.6,lueur_couleur=[1,.50,.01]);return d
def ecrire(n,K,etapes,fil,base=V,deb=None,**k):
    d=copy.deepcopy(base);d.update(camera=[[round(q[0]),*map(float,q[1:])] for q in K],monotone=True,garde=.02,fil=fil,etapes=etapes);d.update(k);style(d);d.update(dessus=k.get("dessus",.05));d["brume_basse"].update(k.get("plus",{}));d.pop("plus",None);json.dump(d,open(f"work/scenes/V_{n}.json","w"));N=K[-1][0];b=etapes[1];a=max(K[0][0],0)
    print(f"{n:10s} images {K[0][0]}-{N} cachée:",hidden_frames(b,K,int(a+(N-a)*.45),N) if b else "-","sol min",round(min(curve(K,t)[2]-ground(*curve(K,t)[:2]) for t in range(int(a),int(N))),2))
def vol(n,a,b,N,fil,base=V,k=None,**o):ecrire(n,flight_keys(E[a],E[b],N,**(k or {})),[E[a],E[b]],[[0,fil[0]],[N,fil[1]]],base,**o)
def approche(b,n0,n1):c=np.array(E[b]["c"]);q=c+heading(E[b]["az"])*3.4*E[b]["l"]+np.array([0,0,.45]);return [[n0,*q,*c,F0],[n1,*full_frame_position(E[b]),*c,F0]]
def sortie(a,n1):c=np.array(E[a]["c"]);q=full_frame_position(E[a])+heading(E[a]["az"])*1.7*E[a]["l"]+np.array([0,0,.35]);return [[0,*full_frame_position(E[a]),*c,F0],[n1,*q,*c,F0]]
if __name__=="__main__":
    A=J("A_titre");ecrire("ville",[k for k in A["camera"] if k[0]<=340]+approche("ville",405,453),[None,E["ville"]],[[0,.02],[80,.3],[170,.55],[330,.8],[453,.9]],{k:v for k,v in A.items() if k not in("camera","fil")},plage=[-300,453],enseigne=300,montre=215,monotone=False)
    W=json.load(open("work/essais/envol2.json"))["camera"][0]
    ecrire("depart",[[0,*W[1:]],[16,*W[1:]],[45,.75,-2.4,5.6,-3.4,4.6,5.4,34],[95,.6,-9.5,7.6,-2.8,3,5.0,30],[165,-3.0,-21,6.3,-3.4,-7,3.6,27]]+approche("camp",214,259),[None,E["camp"]],[[0,1],[150,.0],[259,.045]],enseigne=175)
    S=[[k[0]-20,*k[1:]] for k in SUD if k[0]>=80];ecrire("landruk",sortie("camp",26)+S,[E["camp"],None],[[0,.05],[140,.42],[220,.5]],roulis=[[0,0],[120,0],[195,1.78],[220,1.78]],brume=J("A_sud")["brume"],dessus=.02,plus={"force":[[70,1.],[150,.06]]})
    vol("chhomrong","landruk","chhomrong",150,(.30,.42));vol("himalaya","chhomrong","himalaya",164,(.45,.80),{**V,**BR},dict(haut=.6));vol("abc","himalaya","abc",164,(.80,1.),{**V,**BR},dict(haut=1.6))
    d=J("V_abc");d["camera"]=[*d["camera"][:3],[122,.45,-3.3,5.95,.18,-.05,4.86,26.],[146,.30,-1.45,5.42,.18,-.05,4.86,26.],d["camera"][-1]];json.dump(d,open("work/scenes/V_abc.json","w"));print("abc garde",[round(float(curve(d["camera"],t)[2]-ground(*curve(d["camera"],t)[:2])),2) for t in range(104,165,8)])   # we pass above the ridge
    ecrire("ghandruk",sortie("abc",30)+[[62,.8,-4.2,6.6,-2.6,3,5.2,28],[100,.6,-11,7.8,-3.4,1,5.0,28],[150,-3.0,-24.5,6.4,-5.6,-13,3.2,27]]+approche("ghandruk",186,223),[E["abc"],E["ghandruk"]],[[0,1],[223,1]],jours=["J2","J3","J4","J5","J6","J7","J10","J11"],enseigne=140)
    J8=["J2","J3","J4","J5","J6","J7","J10","J11"]                   # heading south: the camera pulls back while keeping the mountain on the horizon, the next photo enters from the bottom
    ecrire("pokhara",sortie("ghandruk",28)+[[72,-7.0,-25.6,4.9,-5.6,-9,3.0,26]]+approche("pokhara",116,154),[E["ghandruk"],E["pokhara"]],[[0,1],[154,1]],jours=J8,enseigne=84)
    ecrire("ville2",sortie("pokhara",28)+[[66,-5.6,-31.6,4.7,-4.6,-14,3.2,26]]+approche("ville2",106,145),[E["pokhara"],E["ville2"]],[[0,1],[145,1]],jours=J8,enseigne=60)
    F=J("F_tours");ecrire("fin",sortie("ville2",28)+[[70,-2.6,-25.5,7.6,-2.4,0,4.8,27]]+[[k[0]+42,*k[1:]] for k in F["camera"] if k[0]>=90],[E["ville2"],None],[[0,1],[567,1]],{**{k:v for k,v in F.items() if k not in("camera","fil")},"tours":[*F["tours"][:4],F["tours"][4]+42,F["tours"][5]]})
