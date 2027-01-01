"""Gauge Blocks lesson renderer, consolidated from the Gauge edition.

Artwork and timing are unchanged. Assets load on first use for the active
workspace instead of at import. Drawing uses module state, so calls are locked.
"""
import json, math, threading
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
W,H=1920,1080
C='#00D4FF'; G='#2ECC71'; Y='#FFB703'; F='#E6EDF3'; M='#A7BDCF'; D='#111B25'
lock=threading.RLock()
A=None; caps=[]; photo=None; tiles=[]; frame_edits={}
def load(root):
 """Bind the renderer to one workspace."""
 global A,caps,photo,tiles,frame_edits
 a=root/'assets'
 if A==a:return
 need=[n for n in ('captions.json','case.png','tools.png','head.ttf','mono.ttf') if not (a/n).is_file()]
 if need:raise ValueError('GAUGE needs these files in assets/: '+', '.join(need))
 caps=json.loads((a/'captions.json').read_text(encoding='utf8'))
 photo=cv.cvtColor(cv.resize(cv.imread(str(a/'case.png')),(W,H)),cv.COLOR_BGR2RGBA)
 tools=Image.open(a/'tools.png').convert('RGBA')
 tiles=[tools.crop((i%2*627+3,i//2*627+3,i%2*627+624,i//2*627+624)).resize((285,285),Image.Resampling.LANCZOS) for i in range(4)]
 frame_edits=json.loads((a/'frames.json').read_text(encoding='utf-8-sig')) if (a/'frames.json').exists() else {}
 A=a
 font.cache_clear();label.cache_clear()
y,x=np.ogrid[:H,:W]
r=np.clip(1-((x-820)/1190)**2-((y-425)/840)**2,0,1)
back=Image.fromarray(np.uint8(np.stack([14+8*r,17+10*r,23+11*r,255+0*r],axis=-1)))
b=ImageDraw.Draw(back)
for i in range(0,W,72):b.line((i,0,i,H),'#1D2934')
for i in range(0,H,72):b.line((0,i,W,i),'#1D2934')
shade=Image.fromarray(np.uint8(np.tile(np.clip(235-x*.165,10,208),(H,1))))
@lru_cache(None)
def font(sz,style):
 f=ImageFont.truetype(str(A/('mono.ttf' if style==1 else 'head.ttf')),sz)
 if style!=1:f.set_variation_by_axes([800 if style==0 else 580])
 return f
@lru_cache(1200)
def label(s,z,c,style):
 f=font(z,style); w=math.ceil(f.getlength(s))+6
 m=Image.new('RGBA',(w,z*2))
 ImageDraw.Draw(m).text((3,z),s,font=f,fill=c,anchor='lm')
 return m
def tx(x,y,s,z=34,c=F,style=0,align=0,tr='T1'):
 if tr not in enabled:return
 m=label(s,z,c,style)
 pos=(round(x-align*m.width),round(y-z))
 if pos[0]<-4 or pos[0]+m.width>1926:raise ValueError((s,pos,m.width))
 im.paste(m,pos,m)
def box(x,y,w,h,fill=D,edge='#344655',rad=18):
 d.rounded_rectangle((x,y,x+w,y+h),rad,fill,edge,2)
def line(points,c=C,w=3):
 if 'V3' in enabled:d.line(points,c,w,joint='curve')
def dot(x,y,c=C,r=6):d.ellipse((x-r,y-r,x+r,y+r),c)
def ease(t,a,dur=.65):
 u=max(0,min(1,(t-a)/dur))
 return float(np.interp(u,BX,BY))
u=np.linspace(0,1,201)
BX=3*.22*(1-u)**2*u+3*.36*(1-u)*u*u+u**3
BY=1-(1-u)**3
def rise(t,a):return round(45*(1-ease(t,a)))
def header(n,name,t,a):
 tx(102,86,f'0{n}   /   ENGINEERING METROLOGY',26,C,1)
 tx(1818,86,'MECH ENG   •   SEM 1',25,M,1,1)
 line([(104,130),(1816,130)],'#364854',2)
 line([(104,130),(104+1712*ease(t,a,1.3),130)],C,3)
 tx(100,208+rise(t,a),name,65)
def ticks(x,y,w):
 for i in range(61):
  h=21 if i%10==0 else 12 if i%5==0 else 6
  line([(x+w*i/60,y),(x+w*i/60,y+h)],M,2)
def prism(cx,cy,parts,tilt=.45):
 if 'V2' not in enabled:return
 # Orthographic camera. Each solid rotates in three dimensions before projection.
 faces=[]
 for z,angle,roll,dx,ht,size,colour in parts:
  a=math.radians(angle); b=math.radians(roll)
  co,si=math.cos(a),math.sin(a);cb,sb=math.cos(b),math.sin(b)
  pts=[]
  for h in [-ht/2,ht/2]:
   for X,L in [(-size,-size*.34),(size,-size*.34),(size,size*.34),(-size,size*.34)]:
    xx=X*co-L*si+dx; yy=X*si+L*co; zz=(z+h)*cb+yy*sb; yy=yy*cb-(z+h)*sb
    pts.append((cx+xx,cy+yy*tilt-zz*math.sqrt(1-tilt**2),yy*math.sqrt(1-tilt**2)+zz*tilt))
  for j,ids in enumerate([(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]):
   p=np.array([pts[i] for i in ids])
   if np.linalg.det(np.stack([p[1,:2]-p[0,:2],p[2,:2]-p[0,:2]]))<0:continue
   faces.append((p[:,2].mean()+(500*colour if roll==0 else 0),p[:,:2],j,colour))
 for _,p,j,colour in sorted(faces,key=lambda f:f[0]):
  x0,y0=np.floor(p.min(0)).astype(int); w,h=np.ceil(p.max(0)).astype(int)-[x0,y0]+1
  if w*h<5:continue
  mask=Image.new('L',(w,h))
  ImageDraw.Draw(mask).polygon([tuple(v) for v in p-[x0,y0]],255)
  strip=steel(w,h,j,colour)
  im.paste(strip,(x0,y0),mask)
  d.line([tuple(v) for v in p]+[tuple(p[0])],'#DCF2FF',3)
@lru_cache(28)
def steel(w,h,j,col):
 k=np.linspace(0,1,w)
 intensity=np.interp(k,[0,.13,.24,.45,.68,.77,1],[.48,.8,.98,.58,.34,.48,.86])
 v=np.clip(intensity*(1 if j<2 else .78 if j%2==0 else .57),0,1)
 rgb=np.uint8(v[:,None]*np.array([(216,237,255),(255,207,116),(95,227,255)][col]))
 return Image.fromarray(rgb[None,:,:]).resize((w,h))
def still(t):
 s=1+.12*ease(t,0,20)
 mat=np.float32([[s,0,960*(1-s)],[0,s,540*(1-s)]])
 a=Image.fromarray(cv.warpAffine(photo,mat,(W,H),flags=cv.INTER_LINEAR))
 a.paste((3,9,17,255),(0,0,W,H),shade)
 return a
def intro(t):
 tx(1815,94,'MECH ENG  •  SEM 1  •  METROLOGY',25,F,1,1)
 line([(110,284),(110+510*ease(t,0,1.3),284)],Y,5)
 tx(104,343,'01    /    LENGTH STANDARDS',31,Y,1)
 tx(99,462+rise(t,0),'GAUGE BLOCKS',110)
 tx(106,571,'SLIP GAUGES / JOHANSSON GAUGES',38,C)
 if t>4.9:
  s='A known length for checking instruments' if t<8 else 'Invented by Carl Edvard Johansson' if t<13 else '4 BLOCKS    /    49.385 mm'
  tx(106,718+rise(t,5 if t<8 else 8 if t<13 else 13),s,35,F,2 if t<13 else 1)
def construction(t):
 header(2,'What defines the length?' if t<43 else 'Choosing an accuracy grade',t,20 if t<43 else 43)
 if t<43:
  prism(510,573,[(0,-19,0,0,177,301,0)])
  if t>=20.45:
   line([(495,484),(382,355),(140,355)])
   dot(495,484);tx(135,319,'Parallel measuring faces',31,C,2)
   line([(565,688),(490,770),(140,770)]);dot(565,688)
  if t>=23:
   line([(260,700),(185,640),(109,640)],Y);dot(260,700,Y);tx(105,593,'Chamfer',26,Y)
  if t>=26:
   tx(546,617,'10 mm',36,'#102134',1,.5)
   line([(552,643),(690,785),(880,785)],Y);dot(552,643,Y)
   tx(490,831,'Etched nominal size',29,Y,2)
  if t<30:
   tx(998,361,'LAPPED SURFACES',29,Y,1)
   tx(995,452,'Flat and parallel',56)
   tx(996,536,'The distance between the faces',34,M,2)
   tx(996,588,'sets the reference length.',34,M,2)
   ticks(1002,675,752)
   tx(996,766,'1 µm  =  0.001 mm',40,C,1)
  elif t<36:
   for i,(k,note) in enumerate([('Hardened alloy steel','Common workshop choice'),('Tungsten carbide','High resistance to wear'),('Zirconia ceramic','Corrosion resistant')]):
    a=30+i*.625
    if t<a:continue
    y=305+i*182+rise(t,a);box(950,y,858,153)
    tx(982,y+54,k,40);tx(982,y+108,note,31,C,2)
  else:
   tx(978,345,'REFERENCE TEMPERATURE',30,Y,1)
   line([(1035,460),(1035,560)],Y,16);dot(1035,568,Y,25)
   for i in range(4):line([(1052,463+i*21),(1072,463+i*21)],Y)
   tx(1110,510,'20°C',110);tx(1500,516,'68°F',65,C,1)
   tx(974,668,'Warm blocks expand.',46)
   tx(974,746,'Let them reach thermal equilibrium.',33,M,2)
 else:
  tx(106,310,'TRADITIONAL GRADES',28,Y,1);tx(1806,310,'ISO 3650 uses K, 0, 1 and 2',28,M,2,1)
  for i,(gr,use,app) in enumerate([('00','Calibration','Reference laboratory standards'),('0','Inspection','Instruments and master gauges'),('1','Toolroom','Precision setups and tooling'),('2','Workshop','Routine inspection')]):
   a=43+.625*i
   if t<a:continue
   y=355+115*i+rise(t,a);active=i==sum(t>=k for k in [47.5,49,52.5])
   box(106,y,1706,100,'#123040' if active else D,C if active else '#344655')
   tx(145,y+50,'GRADE '+gr,36,C,1);tx(521,y+50,use,39);tx(1004,y+50,app,34,F,2)
  tx(108,883,'Example limits for short blocks can range from ±0.05 to ±0.20 µm. Check grade and length.',27,M,2)
def wring(t):
 header(3,'Wringing two blocks',t,55)
 a=55 if t<59 else 59 if t<64 else 64 if t<69 else 69 if t<74 else 74
 angle=90*(1-ease(t,71.25,1.875))
 roll=180*(.5-.5*math.cos(math.pi*min(1,max(0,(t-74.35)/1.65))))
 gap=75*(1-ease(t,65.625,1.875))
 dx=70*(1-ease(t,70.625,1.4))
 if t<64:
  prism(526,656,[(-42,-14,0,0,84,260,0)])
  if t>=59:
   q=ease(t,59.35,3.75);x=245+530*q;y=679-132*q
   if t<63.3:
    d.polygon([(x-83,y-40),(x+33,y-68),(x+89,y+14),(x-46,y+54)],'#E6E8D1','#FFF9D8',3)
    line([(x-69,y-32),(x+28,y-55),(x+73,y+9)],'#B0B3A3',3)
  else:prism(526,436,[(0,-14,0,0,84,260,1)])
 else:
  prism(517,582,[(-42,0,roll,0,84,284,0),(42+gap,angle,roll,dx,84,284,1)],.57)
 if t<79:
  j=[55,59,64,69,74].index(a)
  head,sub,sub2=[('What holds them?','Two precision surfaces.','No glue. No magnets.'),('Clean the faces','Wipe both measuring faces','with a lint-free tissue.'),('Cross at 90°','Bring the faces into','light contact.'),('Slide and twist','Apply gentle pressure.','Align the long edges.'),('Turn the stack over','The lower block stays attached.','The faces are wrung together.')][j]
  tx(980,376,'THE PRINCIPLE' if not j else f'STEP  0{j}   /   04',31,Y,1)
  tx(975,471+rise(t,a),head,58)
  tx(978,583,sub,37,F,2);tx(978,643,sub2,37,F,2)
  for i in range(4):line([(988+i*186,773),(1155+i*186,773)],C if i<j else '#354957',7)
  if 64<=t<69:tx(515,853,'90°   /   CROSS POSITION',27,C,1,.5)
  if 76<=t<79:
   line([(842,530),(842,685)],Y,5);d.polygon([(825,672),(859,672),(842,702)],Y)
   tx(842,741,'Gravity',26,Y,2,.5)
 else:
  tx(518,371,'WRUNG INTERFACE',27,C,1,.5)
  line([(259,638),(779,638)],C,4)
  tx(518,806,'Microscopic film  /  enlarged',27,M,2,.5)
  for i,(name,note) in enumerate([('Surface tension','A thin liquid film draws the faces together.'),('Molecular attraction','Acts at extremely small separations.'),('Atmospheric pressure','Air exclusion alone cannot explain the bond.')]):
   a=[79,83.125,87.5][i]
   if t<a:continue
   y=319+184*i+rise(t,a);box(920,y,896,161)
   tx(960,y+53,name,39,Y if i==2 else C);tx(960,y+111,note,29,F,2)
def calc(t):
 header(4,'Build 49.385 mm',t,90)
 tx(1808,213,'M87   /   METRIC SET',30,Y,1,1)
 times=[100,108.125,115,118.125]
 vals=[1005,1380,7000,40000];target=sum(vals);total=0;h=0
 box(106,289,1706,87,'#252317','#594920')
 tx(137,332,'Clear the rightmost decimal first. Use the fewest blocks.',35,Y)
 tx(115,443,'START       PICK        LEFT    / mm',30,M,1)
 tx(1175,420,'STACK   /   SCHEMATIC',27,M,1)
 for i,(a,num) in enumerate(zip(times,vals)):
  if t<a-.5:break
  q=ease(t,a-.5,.5);y=515+i*78+round((1-q)*25)
  rem=target-total
  for x,v,c in [(110,rem,F),(383,num,Y),(668,rem-num,G if i==3 else C)]:
   tx(x,y,f'{v/1000:6.3f}',49,c,1,tr='T2')
  tx(317,y,'−',46,M,1);tx(594,y,'=',46,M,1)
  dh=[51,55,74,136][i]
  yy=int(794-h-dh-(1-q)*25)
  if 'V2' in enabled:
   im.paste(steel(295,dh,0,0),(1130,yy))
   d.rectangle((1130,yy,1424,yy+dh-1),outline=F,width=2)
   box(1197,yy+dh/2-20,159,40,'#142030',None,5)
   tx(1276,yy+dh/2,f'{num/1000:.3f}',29,F,1,.5)
  if t>=a:h+=dh;total+=num
 if h:
  line([(1442,794-h),(1480,794-h),(1480,794),(1442,794)],C,4)
  tx(1510,794-h/2,f'{total/1000:.3f} mm',38,G if total==target else C,1)
 elif t<99.5:
  tx(110,572,'49.385 mm',74,C,1)
  tx(112,701,'Start with the thousandths place.',35,F,2)
  ticks(1112,628,617);tx(1421,550,'0.000 mm',54,M,1,.5)
 if t>=128:
  tx(106,863,'Wear blocks   /   2 × 2.0 mm    →    Build 45.385 mm between them.',33,Y,1)
 elif t>=122:
  tx(106,859,'1.005 + 1.38 + 7.0 + 40.0 = 49.385 mm',44,G,1)
  tx(1807,859,'4 BLOCKS',31,G,1,1)
 elif t>=99.5:
  tx(109,855,['01   /   Thousandths','02   /   Hundredths and tenths','03   /   Units','04   /   Tens'][sum(t>=v-.5 for v in times)-1],30,Y,1)
def practice(t):
 if t<148.125:
  header(5,'Where do you use a gauge block?',t,135)
  for i,(name,l1,l2) in enumerate([('Calibration','Check micrometers','and vernier calipers.'),('Sine bar','Set the roller height','for a precise angle.'),('Comparator','Set a dial indicator','to zero.'),('Machine setup','Inspect a gap or','set a tool height.')]):
   a=135+i*.625
   if t<a:continue
   x=105+i%2*868;y=282+i//2*312+rise(t,a)
   on=i==sum(t>=z for z in [139.375,143.125,145.625])
   box(x,y,840,295,'#123040' if on else D,C if on else '#344655',9)
   if 'V2' in enabled:im.paste(tiles[i],(x+5,y+5))
   tx(x+322,y+68,name,39,C if on else F)
   tx(x+322,y+154,l1,32,F,2);tx(x+322,y+203,l2,32,F,2)
 else:
  recap=t>=165
  header(6 if recap else 5,'Exam recap' if recap else 'Protect the measuring faces',t,165 if recap else 148.125)
  data=[('Length standard','A calibrated block provides a known length.'),('Four traditional grades','00, 0, 1 and 2 serve different levels of precision.'),('Wringing','Film tension and molecular attraction help faces adhere.'),('Block selection','Work right to left. Keep the stack as short as possible.')] if recap else [('Grip the sides','Keep fingerprints and body heat off the measuring faces.'),('Work over a pad','A dropped block can lose its flatness or chip an edge.'),('Separate after use','Slide blocks apart promptly to reduce corrosion risk.'),('Clean and store','Lightly oil steel blocks and return them to the padded case.')]
  for i,(key,note) in enumerate(data):
   a=([165,169.375,171.875,174.375] if recap else [148.125,151.25,155.625,159.375])[i]
   if t<a:continue
   y=350+i*145+rise(t,a)
   if recap:tx(105,y,'0'+str(i+1),45,Y,1)
   else:line([(116,y),(132,y+15),(164,y-21)],G,7)
   tx(212,y,key,37,C)
   tx(765,y,note,29,F,2)
   line([(106,y+69),(1806,y+69)],'#334454',2)

def scene(t):
 global im,d
 im=(still(t) if t<20 else back.copy()) if 'V1' in enabled else Image.new('RGBA',(W,H),'black')
 d=ImageDraw.Draw(im)
 (intro if t<20 else construction if t<55 else wring if t<90 else calc if t<135 else practice)(t)
 return im
def draw(root,p,time,w=W,h=H):
 with lock:
  load(root)
  a=np.array(render_lesson(root,p,time))
  a[:,:,3]=255 # Pasted text leaves partial alpha. The lesson is always opaque.
 return a if (w,h)==(W,H) else cv.resize(a,(w,h),interpolation=cv.INTER_AREA)
def identity(root,p,time):
 """Pictures with equal identities are the same picture."""
 with lock:
  load(root)
  on=tuple(sorted({v['track'] for v in p['clips'].values() if v['kind']=='gauge' and v['at']<=time<v['at']+v['dur'] and not p['tracks'][v['track']].get('hide')}))
  return (hold(time),on)
def render_lesson(root,p,time):
 global enabled,im,d
 enabled={v['track'] for v in p['clips'].values() if v['kind']=='gauge' and v['at']<=time<v['at']+v['dur'] and not p['tracks'][v['track']].get('hide')}
 t=time
 im=scene(t)
 for a in [20,43,55,90,135,148.125,165]:
  if a<=t<a+.5:
   q=ease(t,a,.5)
   now=im
   old=scene(a-.001)
   im=Image.blend(old,now,q)
   if q<.97:
    blur=max(1,int(27*(1-q)))
    im=Image.fromarray(cv.blur(np.asarray(im),(blur,1)))
   break
 if (70.625<t<73.125 or 74.35<t<76 or any(a-.5<t<a for a in (100,108.125,115,118.125))):
  im=Image.blend(im,scene(t-.008),.34)
 d=ImageDraw.Draw(im)
 if 'T2' in enabled:
  for a,b,words in caps:
   if a<=t<b:
    widths=[label(w,38,F,2).width+5 for _,w in words]
    x=(W-sum(widths))/2
    d.rounded_rectangle((x-30,929,W-x+30,1012),36,'#060A0F','#25303B',2)
    for j,((start,w),width) in enumerate(zip(words,widths)):
     active=start<=t and (j==len(words)-1 or t<words[j+1][0])
     tx(x,969,w,38,Y if active else F,2,tr='T2');x+=width
    break
 if t>179.24:im=Image.blend(im,Image.new('RGBA',(W,H),'black'),ease(t,179.24,.76))
 for edit in frame_edits.get(str(round(time*60)),[]):
  if 'rect' in edit:d.rectangle(edit['rect'],fill=edit.get('fill',D))
  if 'text' in edit:tx(edit['x'],edit['y'],edit['text'],edit.get('size',38),edit.get('color',F),edit.get('style',0))
 return np.asarray(im)


def hold(t):
 if frame_edits:return ('frame',t)
 for a,b in [(21.4,23),(23,26),(26,30),(32,36),(36,43),(45.6,47.5),(47.5,49),(49,52.5),(52.5,55),(56.4,59),(63.4,64),(64.7,65.6),(67.6,69),(69.7,70.6),(73.2,74),(76.1,79),(79.7,83.125),(83.8,87.5),(88.2,90),(91.4,99.5),(100.1,107.625),(108.2,114.5),(115.1,117.625),(118.2,122),(122,128),(128,135),(137.6,139.375),(139.375,143.125),(143.125,145.625),(145.625,148.125),(149.5,151.25),(152,155.625),(156.4,159.375),(160.1,165),(166.4,169.375),(170.1,171.875),(172.6,174.375),(175.1,179.24)]:
  if a<=t<b:
   return (a,next(((start,sum(t>=w[0] for w in words)) for start,end,words in caps if start<=t<end),None))
 return ('frame',t)

