"""Procedural action animation node. Units are world pixels, y up, time in seconds."""
import math,random,json
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2 as cv
from .model import safe

PI=math.pi
sin,cos=math.sin,math.cos
def clamp(x):return max(0,min(1,x))
def mix(a,b,f):return a+(b-a)*f
def col(a,b,f):return tuple(int(mix(float(i),float(j),f)) for i,j in zip(a,b))
def C(s):return tuple(bytes.fromhex(s))
ink=C('101422');black=C('080f1b');white=C('fff5ce');aqua=C('42ffe9');red=C('ff3b36')
def pt(p):return (int(round(p.real)),int(round(p.imag)))
def line(im,x,y,c,n=1):cv.line(im,pt(x),pt(y),c,max(1,round(n)),cv.LINE_AA)
def poly(im,ps,c):cv.fillPoly(im,[np.array([pt(v) for v in ps],np.int32)],c,cv.LINE_AA)
def dot(im,p,r,c):cv.circle(im,pt(p),max(1,int(r)),c,-1,cv.LINE_AA)
def edge(im,ps,c,n=1):cv.polylines(im,[np.array([pt(v) for v in ps],np.int32)],False,c,max(1,round(n)),cv.LINE_AA)
def rot(a):return complex(cos(a),sin(a))
def unit(a):return a/max(.001,abs(a))

@lru_cache(6)
def landscape(w,h):
    R=random.Random(238)
    # Painted backdrop is larger than the view for parallax and camera travel.
    W=2*w;H=2*h
    def p(x,y):return complex(W/2+x*w/1280,H/2+y*h/720)
    k=w/1280
    sky=np.empty((H,W,3),np.uint8)
    stops=[(-720,'090f24'),(-500,'1f2341'),(-320,'613358'),(-185,'ce5054'),(-30,'ff8855'),(110,'ffc77b'),(250,'ffdd99'),(720,'403652')]
    for (y,c),(Y,d) in zip(stops,stops[1:]):
        y0,y1=int(p(0,y).imag),int(p(0,Y).imag)
        sky[y0:y1]=np.linspace(C(c),C(d),y1-y0,dtype=np.uint8)[:,None]
    for i in range(330):
        x=R.uniform(-1300,1300);y=R.uniform(-560,124);l=R.uniform(26,360);d=R.uniform(1,13)
        tone=col(tuple(sky[int(p(0,y).imag),1]),C(R.choice(['ff9460','511d40','ffe49c'])),R.uniform(.05,.32))
        poly(sky,[p(x,y),p(x+l*.2,y-d),p(x+l*.47,y-d*.7),p(x+l*.64,y-d*.3),p(x+l,y),p(x+l*.42,y+d*.16)],tone)
    for i in range(23,0,-1):
        cv.circle(sky,pt(p(0,8)),int((162+i*2)*k),C('ffb75a'),max(1,int(1*k)),cv.LINE_AA) if i<3 else None
    for i in [182,170,166]:
        cv.circle(sky,pt(p(0,8)),int(i*k),C('ffc270'),max(1,int(k)),cv.LINE_AA)
    dot(sky,p(0,8),163*k,C('fff2b4'))
    for i in range(25):
        x=R.uniform(-345,190);y=R.uniform(-123,116)
        poly(sky,[p(x,y),p(x+85,y-R.uniform(.6,4)),p(x+R.uniform(155,280),y)],C(R.choice(['ffcd80','ffb364','ffdb85'])))
    # Broken mountain silhouettes, trees and rim-lit ledges.
    for j,(color,rim) in enumerate([('ed8055','ffb35d'),('b74a4b','fe9762'),('71354c','bf5758'),('402944','8c3e52'),('231e36','543052')]):
        ys=[]
        level=44+39*j
        for x in range(-1280,1290,5):
            y=level- min(abs(x)/410,1.6)*(110+14*j)+42*sin(x/97+1.5*j)+20*sin(x/30+5*j)+8*sin(x/13)+R.uniform(-4,4)
            ys.append(p(x,y))
        poly(sky,[*ys,p(1290,726),p(-1290,726)],C(color))
        for a,b in zip(ys,ys[1:]):
            if (a.imag<b.imag)==(a.real<w):line(sky,a,b,C(rim),k*1.4)
            if j>=2:
                L=k*R.uniform(2,19)
                poly(sky,[a-3*k+4j*k,a-1j*L,a+3*k+4j*k],C(color))
                if R.random()<.12:
                    poly(sky,[a,a+complex(R.uniform(-42,42),R.uniform(10,90))*k,a+5*k],C(rim))
        if j in [1,2,3]:
            for a in range(19):
                x=R.uniform(-1140,990);y=level+R.uniform(-18,50)
                poly(sky,[p(x,y),p(x+370,y),p(x+135,y+R.uniform(1,9))],col(C(color),C('ffe18e'),.32))
    return sky

def world(im,cam,k,t):
    x,y,z=cam
    h,w=im.shape[:2]
    sky=landscape(w,h)
    img=cv.warpAffine(sky,np.float32([[1+(z-1)*.085,0,-w*(.5+(z-1)*.085)-x*.12*k],[0,1+(z-1)*.085,-h*(.5+(z-1)*.085)+(y-150)*.64*k]]),(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    im[:]=img
    def pos(X,Y):return complex(w*.5+(X-x*.74)*k*(.66+.34*z),h*.5+(y*.84-Y)*k*(.66+.34*z))
    s=k*(.66+.34*z)
    # Distant shrine gates with hanging bells and fine ropes.
    def gate(X,Y,d,color):
        def g(a,b):return pos(X+a*d,Y+b*d)
        for m in [-1,1]:
            poly(im,[g(m*103-9,0),g(m*91-6,269),g(m*91+7,269),g(m*103+10,0)],color)
            line(im,g(m*103-m*7,20),g(m*93-m*6,226),C('d25949'),s*d*2)
            poly(im,[g(m*103-19,0),g(m*103-15,42),g(m*103+15,42),g(m*103+19,0)],color)
        line(im,g(-141,217),g(141,217),color,10*s*d)
        line(im,g(0,218),g(0,257),color,16*s*d)
        poly(im,[g(-172,285),g(-120,269),g(120,269),g(172,285),g(154,255),g(100,247),g(-100,247),g(-154,255)],color)
        edge(im,[g(-171,285),g(-120,269),g(120,269),g(171,285)],C('ff955b'),s*2)
        rope=[g(q,178+31*(q/96)**2) for q in range(-96,97,4)]
        edge(im,rope,color,2*s*d)
        for q in range(4,47,5):
            a=rope[q];b=a+complex(6+4*sin(t*5+q),12)*s*d
            line(im,a,b,color,s*d*2)
            poly(im,[b-s*3,b+s*4,b+complex(3,9)*s*d],color)
    for m in [-1,1]:
        gate(m*415,-50,.87,C('422639'));gate(m*890,-55,1.48,C('241b2c'))
    for i in range(9):
        a=pos(160-42*t+37*i,306+24*sin(i*9)+7*sin(i+t))
        edge(im,[a-9*s+1j*sin(i+t*7)*s*6,a,a+9*s+1j*sin(i+t*7)*s*6],ink,1.4*s)
    for m in [-1,1]:
        for i in range(22):
            X=m*(260+48*i);a=pos(X,0);b=pos(X,25+(i*71%44))
            poly(im,[a-38*s,a-17*s-16j*s,b,b+25*s+7j*s,a+50*s],C('18172b'))
    return im

def water(im,ground,cx,k,t):
    h,w=im.shape[:2];g=int(ground)
    if g>=h or g<0:return
    depth=h-g
    idx=np.clip(g-1-(np.arange(depth)*.8).astype(int),0,h-1)
    r=im[idx].copy()
    base=np.empty_like(r);base[:]=C('091428')
    cv.addWeighted(r,.46,base,.54,0,r)
    for i in range(depth):
        shift=int((3+13*i/depth)*sin(1.14*i+3*t)+4*sin(.15*i-4*t))
        if shift>0:r[i,shift:]=r[i,:-shift].copy()
        if shift<0:r[i,:shift]=r[i,-shift:].copy()
    im[g:]=r
    R=random.Random(473)
    for i in range(480):
        u=R.random();x=R.random()*w;y=g+int(depth*u*u)
        n=k*R.uniform(3,79)*(.5+u)
        c=C('121629') if i%3 else (C('ffb169') if abs(x-cx)<w*.12 else C('634459'))
        dx=4*sin(i+t*4)
        line(im,complex(x+dx,y),complex(x+n+dx,y),c,k*R.uniform(.4,2.1))
    line(im,complex(0,g),complex(w,g),ink,3*k)

# Hip height, spine pitch, front and back ankles, lead and rear wrists.
# Wrists are in shoulder space. Each limb is solved as a hinged chain.
POSE={
'slip':(63,59,69,62,-85,62,29,-25,8,10),
'coil':(68,32,55,67,-78,67,52,-18,-40,28),
'chamber':(103,-12,20,-27,-32,102,46,-23,13,6),
'elbow':(83,38,57,82,-71,82,37,-12,15,-29),
'ready':(99,7,40,98,-46,98,54,-9,21,50),
'still':(106,1,23,105,-29,105,17,85,-19,86),
'guard':(92,16,50,91,-57,91,51,-28,22,3),
'block':(92,4,54,91,-58,91,40,-40,38,-17),
'load':(72,39,64,71,-81,71,39,-4,-55,31),
'sprint':(62,62,65,55,-96,55,47,-46,-91,36),
'run':(81,48,-76,51,71,18,-72,28,56,-39),
'low':(42,71,67,41,-102,41,23,67,-81,-42),
'jab':(86,19,47,85,-67,85,101,-13,17,2),
'cross':(77,31,64,76,-81,76,10,-29,100,-28),
'hook':(81,26,56,80,-73,80,79,-39,-26,31),
'gut':(60,48,60,59,-94,59,-11,-28,98,18),
'upper':(99,15,36,98,-54,98,55,-86,-30,15),
'impact':(95,-17,55,94,-46,94,24,22,-58,51),
'hurt':(73,46,31,72,-80,72,30,69,8,39),
'reel':(85,-41,73,84,-31,84,65,37,-43,67),
'knee':(108,-4,43,14,-26,107,58,-11,15,-31),
'kick':(98,-29,109,-23,-26,97,22,-34,-64,35),
'high':(99,-37,87,-72,-24,98,35,-28,-77,46),
'sweep':(34,-48,111,19,-13,33,35,-16,-51,78),
'fly':(107,-35,111,-30,-71,28,24,-26,-80,45),
'jump':(88,25,41,-4,-75,42,23,-69,-49,54),
'air':(103,15,46,22,-61,52,56,-23,-59,23),
'fall':(96,-35,92,46,35,71,55,58,-63,48),
'tuck':(72,39,24,20,-25,34,56,45,11,35),
'axe':(105,28,45,105,-53,30,37,-30,-53,-58),
'crash':(34,70,48,33,-100,33,5,57,52,58),
'brace':(63,38,63,62,-91,62,42,-54,48,-32),
'burst':(88,17,43,87,-64,87,84,-25,75,8),
'kneel':(55,25,66,54,-57,54,15,81,-19,47),
}
def joint(a,b,r,side):
    v=b-a; n=unit(v)
    return (a+b)*.5+max(0,r*r-abs(v)**2*.25)**.5*n*1j*side

def pose(seq,t):
    i=0
    while i<len(seq)-2 and t>=seq[i+1][0]:i+=1
    a,b=seq[i:i+2]
    u=clamp((t-a[0])/(b[0]-a[0]))
    mode=b[5] if len(b)>5 else 's'
    if mode=='s':u=u*u*(3-2*u)
    if mode=='in':u=u*u
    if mode=='out':u=1-(1-u)**3
    if mode=='hold':u=1 if u>=1 else 0
    spec=[mix(x,y,u) for x,y in zip(POSE[a[2]],POSE[b[2]])]
    x=mix(a[1],b[1],u);y=mix(a[3],b[3],u)+spec[0]
    if len(a)>6:
        # Load the hips before the shoulders, then let the wrists whip through.
        phase=sin(PI*u)
        spec[1]+=(a[2] != b[2])*phase*max(-6,min(6,(POSE[a[2]][1]-POSE[b[2]][1])*.14))
        for j in (6,8):
            dx=POSE[b[2]][j]-POSE[a[2]][j]
            spec[j]-=phase*dx*.1
            spec[j+1]-=phase*min(15,abs(dx)*.18)
        if not a[3] and not b[3] and abs(b[1]-a[1])<63:
            foot=4 if b[2] in ('high','kick','chamber','knee') else 2
            spec[foot]+=a[6]*(b[1]-a[1])*u*(1-u)*(1-2*u)
            spec[7-foot]-=min(10,abs(b[1]-a[1])*.36)*phase
    return x,y,mix(a[4],b[4],u)%360,spec

def fighter(im,seq,t,A,cam,k,ghost=False):
    X,Y,spin,v=pose(seq,t)
    cx,cy,Z=cam;h,w=im.shape[:2];m=1 if A else -1;s=k*Z
    base=complex(w*.5+(X-cx)*s,h*.5+(cy-Y)*s)
    if base.real < -360*s or base.real>w+360*s:return
    turn=rot(spin*PI/180)
    def q(p):return base+turn*complex(p.real*m,p.imag)*s
    def P(points,c):poly(im,[q(p) for p in points],c)
    def L(x,y,c,n):line(im,q(x),q(y),c,s*n)
    def D(a,r,c):dot(im,q(a),r*s,c)
    accent=aqua if A else red;light=C('caffff') if A else C('ffbd63')
    coat=C('e8fcf1') if A else C('242237')
    shade=C('779fa6') if A else C('121525')
    seam=C('448388') if A else C('ad3337')
    band=C('009eac') if A else C('a41838')
    bone=C('171e30') if A else C('110f1e')
    T=v[1]*PI/180
    sh=complex(sin(T)*73,-cos(T)*73)
    spine=unit(sh);fwd=spine*1j
    head=sh+spine*33+fwd*5
    f,b=complex(v[2],v[3]),complex(v[4],v[5])
    r,l=sh+complex(v[6],v[7]),sh+complex(v[8],v[9])
    # Two fluttering scarf tails, dragged away from the leading shoulder.
    velocity=abs(X-pose(seq,max(t-.07,0))[0])
    for j in (1,0):
        tail=[];other=[]
        for i in range(20):
            u=i/19;wave=sin(8*u-10*t+j*2+int(A)*2)
            p=sh-spine*2+complex(-u*(116+min(100,velocity)*.65+j*21),u*(j*26-22)+wave*(6+u*13)-u*min(20,velocity*.2))
            tail.append(p);other.append(p+1j*(10+3*j)*(1-u*.88))
        P(tail+other[::-1],band if j else accent)
        if not j:edge(im,[q(y) for y in tail],light,1.3*s)
    def limb(a,b,u,v,c,lit=True):
        normal=unit(b-a)*1j
        for pad,color in [(2.2,black),(0,c)]:
            P([a+normal*(u+pad),b+normal*(v+pad),b-normal*(v+pad),a-normal*(u+pad)],color)
            D(a,u+pad,color);D(b,v+pad,color)
        if lit:
            N=normal if normal.real>0 else -normal
            P([a+N*u,b+N*v,a+N*u*.54],seam)
    def leg(end,back):
        knee=joint(0j,end,57,-1)
        limb(0j,knee,16,10,shade if back else coat)
        limb(knee,end,10,6,bone)
        L(knee+(end-knee)*.13,knee+(end-knee)*.27,band if back else accent,17)
        foot=unit(end-knee)
        if end.imag>=v[0]-2 and min(abs(spin),abs(spin-360))<1:foot=1j
        to=-foot*1j
        P([end-foot*10-to*7,end+foot*5-to*9,end+foot*6+to*21,end+to*22-foot*1,end+to*8-foot*8],black)
        L(end+foot*4-to*6,end+foot*5+to*17,accent,2.5)
    def arm(end,back):
        elbow=joint(sh,end,51,1 if (end-sh).real>=0 else -1)
        if len(seq[0])>6:
            # Keep the elbow on the same side as the fist passes the body.
            vec=end-sh
            mid=sh+vec*.5
            bias=complex(-max(-1,min(1,vec.imag/42)),1)
            elbow=mid+unit(unit(vec)*1j*min(1,abs(vec.real)/36)+unit(bias)*max(0,1-abs(vec.real)/36))*max(0,51**2-abs(vec)**2*.25)**.5 if vec.real>0 else mid+unit(bias)*max(0,51**2-abs(vec)**2*.25)**.5
        limb(sh,elbow,11,7,shade if back else coat)
        limb(elbow,end,10,6,bone)
        V=end-elbow
        L(elbow+V*.28,elbow+V*.68,shade if back else coat,14)
        L(elbow+V*.73,elbow+V*.81,accent,15)
        n=unit(V);p=end+n*3
        D(p,10,black);D(p+n*2,7,band if back else accent)
        L(p+n*4-n*5j,p+n*5+n*4j,light,2)
    leg(b,True);arm(l,True)
    # High waist, flaring tunic, split plates and dark line of action.
    P([-fwd*21-spine*10,-fwd*14+sh,fwd*15+sh,fwd*18-spine*11],black)
    limb(0,sh*.87,14,21,coat)
    P([-fwd*15,sh*.92-fwd*20,sh*.56+fwd*3,fwd*6],shade)
    P([sh*.88+fwd*18,sh*.63+fwd*3,sh*.49+fwd*15],accent)
    leg(f,False)
    L(-fwd*17+spine*6,fwd*17+spine*6,black,13)
    L(-fwd*16+spine*7,fwd*17+spine*7,accent,6)
    P([-fwd*9+spine*10,-fwd*46-spine*22,-fwd*22-spine*14],band)
    D(sh,16,black);D(sh+spine*3,14,band)
    # Round masks with asymmetrical crown motifs and narrow illuminated visors.
    D(head,25,black);D(head,22,coat)
    def H(x,y):return head+fwd*x+spine*y
    if not A:
        for d in [-12,6]:P([H(d-7,13),H(d-23,36),H(d+8,16)],black)
        P([H(-19,8),H(-5,22),H(-17,28)],red)
    else:
        P([H(-16,13),H(-38,9),H(-19,5),H(-32,-1),H(-15,-4)],coat)
    P([H(-18,8),H(23,3),H(22,-9),H(6,-21),H(-7,-14)],black)
    P([H(-6,4),H(23,-1),H(7,-6)],accent)
    L(H(4,0),H(17,-2),white,2.6)
    P([H(-21,5),H(-18,-13),H(7,-21),H(-5,-5)],shade)
    P([H(-13,-18),H(12,-23),sh+fwd*16-spine*6,sh-fwd*20-spine*4],accent)
    arm(r,False)
    if ghost:return
    for a in [f,b]:
        z=q(a)
        if abs(z.imag-(h*.5+cy*s))<12*s:
            cv.ellipse(im,pt(z+4j*s),(int(34*s),max(1,int(4*s))),0,0,360,ink,-1,cv.LINE_AA)
            cv.ellipse(im,pt(z+5j*s),(int(37*s),max(1,int(5*s))),0,20,175,C('ffb677'),max(1,round(s)),cv.LINE_AA)


def sparks(im,pos,strength,dt,tint,k,seed):
    R=random.Random(seed)
    f=dt/.48;d=k*strength
    if f<.49:
        r=d*(23+260*(1-(1-f*2)**2))
        for i in range(5):
            a=R.randrange(360)
            cv.ellipse(im,pt(pos),(int(r),int(r*.77)),seed%150,a,a+46,white if i%2 else tint,max(1,int(5*d*(1-2*f))),cv.LINE_AA)
    for i in range(52):
        v=rot(R.random()*PI*2)
        distance=d*R.uniform(80,502)
        u=f**.65
        p=pos+v*distance*u+125j*f*f*d
        if R.random()<f*.84:continue
        n=R.uniform(.8,4.6)*d*(1-f)
        a=v*d*R.uniform(8,80)*(1-f)**2
        poly(im,[p-a,p+1j*v*n,p+v*2*n,p-1j*v*n],R.choice([white,C('ffad30'),tint]))
    if dt<.14:
        gain=1-dt/.14
        for i in range(17):
            v=rot(2*PI*i/17+R.uniform(-.12,.12))
            r=R.uniform(32,141)*d*gain
            poly(im,[pos-v*15j*d*gain,pos+v*r,pos+v*16j*d*gain],tint if i%2 else white)
        dot(im,pos,19*d*gain,white)

def splash(im,pos,dt,strength,k,seed):
    R=random.Random(seed)
    f=dt/.7;s=strength*k
    rad=230*f**.6*s
    for j in range(3):
        cv.ellipse(im,pt(pos),(int(rad+j*15*s),int(rad*.086+j*4*s)),0,20+j*37,205+j*61,C('ffd5a5') if not j else C('938999'),max(1,round(2*(1-f)*s)),cv.LINE_AA)
    for i in range(80):
        vx=R.uniform(-1,1)*621;vy=R.uniform(75,650)
        p=pos+s*complex(vx*dt,-vy*dt+945*dt*dt)
        if p.imag>pos.imag+1:continue
        v=complex(vx,-vy+1890*dt)
        d=s*R.uniform(1,4)*(1-f);j=unit(v)*1j*d
        c=R.choice([white,C('ffae73'),C('f9e3dd'),C('e7f6ff')])
        poly(im,[p+j,p+v*.009*s,p-j,p-v*R.uniform(.008,.072)*(1-f)*s],c)

def speed(im,center,t,k,amount):
    R=random.Random(int(t*28))
    w=im.shape[1];h=im.shape[0]
    for i in range(int(100*amount)):
        p=complex(R.uniform(0,w),R.uniform(0,h))
        if abs(p-center)<w*.25:continue
        n=unit(p-center);v=1j*n*R.uniform(.4,2.6)*k
        tail=p-n*min(abs(p-center)*.55,R.uniform(14,232)*k)
        poly(im,[p+v,tail,p-v],R.choice([ink,ink,C("ffbf76")]))
def energy(im,seq,t,cam,k,colr,delta,level):
    h,w=im.shape[:2];cx,cy,z=cam
    def screen(x,y):return complex(w/2+(x-cx)*z*k,h/2+(cy-y)*z*k)
    s=z*k
    x,y,_,_=pose(seq,t);p=screen(x,y+60)
    R=random.Random(int(t*20)+delta)
    for i in range(20):
        u=R.random();a=R.random()*2*PI
        v=rot(a);q=p+v*(132-80*u)*s*level
        poly(im,[q,q+v*s*level*R.uniform(7,89),q+v*3j*s*level],colr)
    for j in range(2):
        prev=p+complex(0,65)*s
        for i in range(12):
            cur=p+complex(delta*(6*i+R.random()*30),65-i*10+R.uniform(-17,17))*s*level
            line(im,prev,cur,colr,3*s);line(im,prev,cur,white,s);prev=cur

def trail(im,seq,t,cam,k,color):
    w=im.shape[1];h=im.shape[0];cx,cy,z=cam
    x,y,a,v=pose(seq,t)
    vel=x-pose(seq,max(0,t-.085))[0]
    if abs(vel)<(61 if len(seq[0])>6 else 28):return
    p=complex(w*.5+(x-cx)*z*k,h*.5+(cy-y+(-21 if len(seq[0])>6 else 42))*z*k)
    R=random.Random(int(t*47))
    for n in range(8):
        q=p+complex(R.uniform(-14,14),R.uniform(-33,53))*z*k
        poly(im,[q-2j*k,q+2j*k,q-complex(vel*R.uniform(1,3.7),R.uniform(-12,12))*k*z],color if n%3 else white)

def arc(im,center,radius,start,sweep,color,k):
    points=[center+rot(start+sweep*j/35)*radius for j in range(36)]
    inner=[center+rot(start+sweep*j/35)*radius*(1-.115*sin(j*PI/35)) for j in range(36)]
    poly(im,points+inner[::-1],color)
    edge(im,points,white,2*k)

def frame(data,t,w,h):
    im=np.empty((h,w,3),np.uint8);k=w/1280
    R=random.Random(int(t*30))
    shot=next((row for row in data["shots"] if row[0]<=t<row[1]),data["shots"][-1])
    start,end,left,right,roll=shot
    f=clamp((t-start)/(end-start))
    cam=[mix(a,b,f) for a,b in zip(left,right)]
    hits=[(t-at,x,y,p,m) for at,x,y,p,m in data["hits"] if -.00001<=t-at<.48]
    fast=data.get("lightning", False)
    shake=sum(p*max(0,1-dt/.24)**2 for dt,x,y,p,m in hits)
    if fast:
        shake=sum(p**1.6*max(0,1-dt/.16)**2 for dt,x,y,p,m in hits)
        cam[0]+=sum(m*p*13*sin(86*dt)*max(0,1-dt/.16)**2 for dt,x,y,p,m in hits)
        cam[1]+=shake*4*sin(t*92)
    cam[2]*=1+.048*shake
    if not fast:cam[0]+=shake*R.uniform(-10,10);cam[1]+=shake*R.uniform(-9,9)
    cx,cy,z=cam
    def S(x,y):return complex(w*.5+(x-cx)*z*k,h*.5+(cy-y)*z*k)
    ground=S(0,0).imag
    world(im,cam,k,t)
    water(im,ground,w/2-cx*.12*k,k,t)
    # Depth-separated drifting cinders and maple leaves.
    for i in range(88):
        u=sin(i*238.72)*.5+.5
        X=((i*913.35-t*(37+u*82)-cx*.5)%1430)-80
        Y=(i*71.91+t*(50+u*36)+cy*.44)%792-62
        p=complex(X,Y)*k;v=rot(t*3+i+sin(t*4+i))*k*(1+u*6)
        poly(im,[p-v,p+v*.43j,p+v,p-v*.25j],C('ffe391') if i%3 else C('932733'))
    A=data['a'];B=data['b']
    hot=any(l<t<r for l,r in [(5.41,6.29),(8.59,10.14),(12.85,13.69),(15.78,16.69),(18.52,19.22),(22.99,24.42),(27.94,28.66)])
    if fast:hot=any(a<=t<b for a,b in data["dashes"])
    if hot:speed(im,S(cx,cy),t,k,.74)
    if hits and hits[-1][0]<.038 and hits[-1][3]>(1.4 if fast else 1.2):
        _,x,y,p,m=hits[-1]
        im[:]=C("ffeebe") if m>0 else C("210f28")
        speed(im,S(x,y),t,k,2.7)
    elif (27.98 if fast else 27.72)<t<28.2:
        q=clamp((t-27.72)*2.3)
        cv.addWeighted(im,1-q*.82,np.full_like(im,12),q*.82,0,im)
    for seq,color,m in [(A,aqua,-1),(B,red,1)]:
        trail(im,seq,t,cam,k,color)
        if ((hot and t>16) if fast else (20.34<t<24.9 or 26.93<=t<28.46)):
            energy(im,seq,t,cam,k,color,m,.6+.36*sin(10*t)**2)
    # Faint offset exposure behind very fast lunges.
    if hot:
        g=im.copy()
        for seq,first in [(B,False),(A,True)]:fighter(g,seq,t-(.034 if fast else .064),first,cam,k,True)
        cv.addWeighted(im,.72,g,.28,0,im)
    for at,x,y,r,a,sweep,sign in data.get("arcs",[(7.48,75,98,122,2.98,1.47,-1),(8.58,11,101,130,1.05,-1.3,1),(10.44,606,46,115,4.05,-1.12,-1),(11.43,539,188,110,-.8,1.97,1),(12.86,598,144,114,2.5,1.8,-1),(14.49,200,482,130,.42,-1.21,1),(15.74,229,332,119,4.29,-1.25,-1),(17.84,-259,49,123,-1.18,1.5,1),(26,0,250,213,0,5.5,1)]):
        if fast and -.075<t-at<.092:
            u=(t-at+.075)/.167
            ang=(0 if sign>0 else PI)+(-.85 if a<0 else .2)*sign
            arc(im,S(x,y),z*k*r,ang+u*sweep*.23,sweep*sin(PI*u),aqua if sign>0 else red,k)
        if not fast and -.13<t-at<.18:
            u=(t-at+.13)/.31;arc(im,S(x,y),z*k*r,a+u*sweep*.26,sweep*sin(PI*u),aqua if sign>0 else red,k)
    for seq,first in [(B,False),(A,True)]:fighter(im,seq,t,first,cam,k)
    for at,x,p in data['splashes']:
        if 0<t-at<.7:splash(im,S(x,0),t-at,p,k*z,int(at*888))
    for dt,x,y,p,m in hits:
        if fast and dt>.23 and p<1:continue
        if fast and p>=1.2 and dt<.22:
            radius=int((24+430*(1-(1-dt/.22)**3))*k)
            cv.ellipse(im,pt(S(x,y)),(radius,int(radius*.48)),m*22,0,360,aqua if m>0 else red,max(1,int((1-dt/.22)*8*k)),cv.LINE_AA)
        sparks(im,S(x,y),p*(.74 if fast else 1),max(0,dt)*(1.9 if fast and p<1 else 1),aqua if m>0 else C('ff662b'),k*min(z,2.4),int((t-dt)*299))
    if 28.21<t<28.62:
        amount=1-(t-28.21)/.41
        line(im,S(-850,70),S(850,227),white,k*21*amount)
        line(im,S(-850,210),S(850,90),aqua,k*12*amount)
    if roll:
        M=cv.getRotationMatrix2D((w/2,h/2),roll,1+abs(roll)*.031)
        im=cv.warpAffine(im,M,(w,h),borderMode=cv.BORDER_REFLECT_101)
    # Soft bleed confined to high luminous values.
    small=cv.resize(im,(w//5,h//5),interpolation=cv.INTER_LINEAR)
    br=cv.subtract(small,(166,166,166,0))
    bloom=cv.resize(cv.GaussianBlur(br,(13,13),3),(w,h))
    cv.addWeighted(im,1,bloom,.40,0,im)
    if shake>.35:
        dx=round(min(shake*2.2,4)*k);im[:,:,0]=np.roll(im[:,:,0],dx,axis=1);im[:,:,2]=np.roll(im[:,:,2],-dx,axis=1)
    if t>29.7:
        im=cv.convertScaleAbs(im,alpha=clamp((30-t)/.3))
    return cv.cvtColor(im,cv.COLOR_RGB2RGBA)

@lru_cache(8)
def read_score(path,stamp):
    return json.loads(path.read_text(encoding="utf8"))

def render_action(root,file,t,w,h):
    path=safe(root/"assets",file)
    return frame(read_score(path,path.stat().st_mtime_ns),t,w,h)

