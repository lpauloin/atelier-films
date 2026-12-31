"""essai_style.py: test sheet for the "banquise" style (white page, shards of ice, contour lines)"""
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageOps
W,H=1920,1080; NEIGE=(243,246,248); ENCRE=(22,38,52); GLACE=(88,170,200)
AV="/System/Library/Fonts/Avenir Next Condensed.ttc"
def police(t,i=0): return ImageFont.truetype(AV,t,index=i)
def trouver(nom):
    for i in range(12):
        try:
            f=ImageFont.truetype(AV,20,index=i)
            if f.getname()[1]==nom: return i
        except Exception: break
    return 0
UL,HV,MD=trouver("Ultra Light"),trouver("Heavy"),trouver("Medium")
def ouvrir(n): return ImageOps.exif_transpose(Image.open(f"originaux/{n}.JPG")).convert("RGB")
def remplir(im,w,h,cx=.5,cy=.5):
    k=max(w/im.width,h/im.height); a=im.resize((round(im.width*k)+1,round(im.height*k)+1),Image.LANCZOS)
    x=int(min(max(cx*a.width-w/2,0),a.width-w)); y=int(min(max(cy*a.height-h/2,0),a.height-h)); return a.crop((x,y,x+w,y+h))
def relief(seed=3,pas=14,force=34):
    r=np.random.default_rng(seed); z=cv2.resize(r.random((9,16)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
    z=cv2.GaussianBlur(z,(0,0),40); q=(z*pas*3)%1; l=(np.abs(q-.5)>.47).astype(np.float32); l=cv2.GaussianBlur(l,(0,0),.8)
    a=np.full((H,W,3),NEIGE,np.float32); a-=l[...,None]*force*np.array([1.5,1,.8]); return Image.fromarray(a.clip(0,255).astype(np.uint8))
def espace(d,xy,t,f,e,fill):   # text with spaced letters
    x,y=xy
    for c in t: d.text((x,y),c,font=f,fill=fill); x+=d.textlength(c,font=f)+e
    return x
def large(t,f,e): 
    d=ImageDraw.Draw(Image.new("L",(1,1))); return sum(d.textlength(c,font=f)+e for c in t)-e
def detoure(n,h):
    im=ouvrir(n); m=Image.open(f"work/masques/{n}.png").convert("L").resize(im.size); b=m.getbbox(); im.putalpha(m); im=im.crop(b); k=h/im.height
    return im.resize((round(im.width*k),h),Image.LANCZOS)
def poser(F,s,x,y):
    o=Image.new("L",F.size,0); a=s.split()[3]; e=a.resize((s.width,max(1,s.height//7))); o.paste(e,(x+10,y+s.height-e.height//2)); o=o.filter(ImageFilter.GaussianBlur(14))
    F.paste(Image.new("RGB",F.size,(120,140,155)),(0,0),o.point(lambda v:int(v*.55))); F.paste(s,(x,y),s)
def titre():
    F=relief(); d=ImageDraw.Draw(F); f=police(250,HV); t="SPITZBERG"; e=18; x=150
    espace(d,(x,300),t,f,e,ENCRE); d.line((x+6,590,x+large(t,f,e),590),fill=GLACE,width=5)
    espace(d,(x+6,620),"78° NORD  ·  ISFJORD  ·  JUILLET 2016",police(46,MD),7,ENCRE)
    s=detoure("J03n_DSCF7351",330); poser(F,s,W-s.width-150,H-s.height-120); return F
def paysage():
    F=remplir(ouvrir("J06_DSCF7509"),W,H,.5,.45); a=np.asarray(F).astype(np.float32)/255; a=(a-.5)*1.12+.5; a[...,2]*=1.04; a[...,0]*=.97
    F=Image.fromarray((a.clip(0,1)*255).astype(np.uint8)); d=ImageDraw.Draw(F,"RGBA"); d.rectangle((0,H-170,W,H),fill=(243,246,248,235))
    d.polygon([(0,H-170),(W,H-170),(W,H-215),(0,H-170)],fill=(243,246,248,235))
    espace(d,(110,H-140),"JOUR 6",police(78,HV),6,ENCRE); d.line((370,H-96,430,H-96),fill=GLACE,width=5); espace(d,(460,H-122),"GLACIER DE WAHLENBERG",police(48,UL),9,ENCRE); return F
def eclats():
    F=relief(8); ns=[("J06_DSCF7481",.5,.45),("J08_DSCF7672",.45,.6),("J06_DSCF7525",.4,.5)]
    P=[[(70,70),(690,70),(560,1010),(70,1010)],[(730,70),(1320,70),(1190,1010),(600,1010)],[(1360,70),(1850,70),(1850,1010),(1230,1010)]]
    for (n,cx,cy),p in zip(ns,P):
        xs=[q[0] for q in p]; x0,x1=min(xs),max(xs); im=remplir(ouvrir(n),x1-x0,940,cx,cy); m=Image.new("L",(W,H),0); ImageDraw.Draw(m).polygon(p,fill=255)
        c=Image.new("RGB",(W,H)); c.paste(im,(x0,70)); F.paste(c,(0,0),m)
    return F
def portrait_animal():
    F=relief(5); im=remplir(ouvrir("J06_DSCF7474"),1180,H,.5,.5); m=Image.new("L",(W,H),0); ImageDraw.Draw(m).polygon([(740,0),(W,0),(W,H),(900,H)],fill=255)
    c=Image.new("RGB",(W,H)); c.paste(im,(740,0)); F.paste(c,(0,0),m); d=ImageDraw.Draw(F)
    espace(d,(110,330),"RENNE",police(170,HV),10,ENCRE); espace(d,(116,520),"DU SVALBARD",police(64,UL),12,ENCRE); d.line((116,620,420,620),fill=GLACE,width=5)
    espace(d,(116,650),"PLUS PETIT, PLUS ROND, PATTES COURTES",police(34,MD),5,ENCRE); return F
if __name__=="__main__":
    V=[titre(),paysage(),eclats(),portrait_animal()]
    for i,v in enumerate(V): v.save(f"work/style_{i}.jpg",quality=92)
    S=Image.new("RGB",(W*2+30,H*2+30),(20,20,20))
    for i,v in enumerate(V): S.paste(v,((i%2)*(W+30),(i//2)*(H+30)))
    S.resize((2560,int(2560*S.height/S.width)),Image.LANCZOS).save("Spitzberg - essai de style.jpg",quality=90); print("ok")
