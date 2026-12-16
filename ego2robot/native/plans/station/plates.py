"""Rebuild the eight episode-specific reference plates from the existing video corpus."""
from pathlib import Path
import cv2,numpy as np
D=Path(__file__).resolve().parent
SRC=D.parents[2]/'corpus/clips'
cv2.setNumThreads(1)
def frame(eid,t):
 v=cv2.VideoCapture(str(SRC/(eid+'.mp4')));v.set(1,t);ok,im=v.read();v.release();assert ok;return im
def mask(im,*pts):
 m=np.zeros(im.shape[:2],np.uint8)
 for p in pts:cv2.fillPoly(m,[np.int32(p)],255)
 return m
def warp(im,src,dst):
 return cv2.warpPerspective(im,cv2.getPerspectiveTransform(np.float32(src),np.float32(dst)),im.shape[1::-1],flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
def blend(im,b,m,blur=3,inflate=2):
 k=cv2.dilate(m,np.ones((2*inflate+1,)*2,np.uint8))
 a=cv2.GaussianBlur(k,(0,0),blur)[...,None].astype(np.float32)/255.
 return np.uint8(im*(1-a)+b*a)
def save(eid,im,m):
 print(eid,'changed mask',round(float(m.mean()/255),3))
 cv2.imwrite(str(D/(eid+'.png')),np.dstack((im,m)),[cv2.IMWRITE_PNG_COMPRESSION,6])
def bore():
 e='galafinger_00-00630'
 i=frame(e,0);v=frame(e,259)
 m=mask(i,[(582,218),(617,224),(677,270),(688,350),(718,381),(819,510),(862,540),(331,540),(466,409),(485,372),(489,331),(535,304),(551,250)])
 # Align two adjacent bores at the centers of the inlet and lower guide column.
 a=warp(v,[(530,166),(632,167),(431,326),(557,326)],[(568,184),(685,194),(520,343),(668,343)])
 patch=mask(i,[(513,252),(603,213),(633,233),(655,262),(691,323),(645,354),(490,357)])
 # Repeat exposed parts of the left and right chrome columns. Their centers are
 # obscured *only* at the bottom of the frame, never in the upper guide.
 yy,xx=np.indices(i.shape[:2],dtype=np.float32)
 srcX=xx+(yy-365)*.237
 left=cv2.remap(i,srcX,np.float32(365+(yy-355)*.43),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
 srcR=xx-(yy-365)*.21
 right=cv2.remap(i,srcR,np.float32(361+(yy-353)*.185),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
 # The inner supports and cable hoses continue horizontally beneath the guides.
 c=warp(v,[(293,350),(395,354),(301,413),(390,401)],[(406,347),(571,354),(426,545),(553,543)])
 inner=cv2.flip(c,1)
 inner=np.roll(inner,196,axis=1)
 h=blend(c,inner,mask(i,[(577,315),(938,345),(960,539),(575,539)]),7)
 h=blend(h,left,mask(i,[(0,318),(433,347),(412,541),(0,541)]),4)
 h=blend(h,right,mask(i,[(719,322),(960,326),(960,540),(744,540)]),5)
 z=blend(i,h,m,3,1)
 z=blend(z,a,cv2.bitwise_and(m,patch),3)
 save(e,z,m)

def drawer():
 e='v6_open_drawer'
 i=frame(e,0);j=frame(e,127);k=frame(e,180)
 z=warp(i,[(210,345),(55,345),(84,513),(201,520)],[(405,345),(603,345),(702,510),(381,517)])
 m=mask(i,[(408,360),(548,357),(601,404),(675,481),(674,516),(532,511),(395,493)])
 t=blend(i,z,m,6)
 # A grazing angle in each frame reveals a different portion of the table edge.
 top=mask(i,[(566,474),(718,444),(720,565),(682,544),(618,512)])
 t=blend(t,j,top,2,1)
 bottom=mask(i,[(545,524),(635,515),(718,575),(720,653),(533,608)])
 t=blend(t,k,bottom,3,1)
 # Use the black apron edge to bridge the narrow occlusion common to both frames.
 v=warp(k,[(571,532),(644,547),(655,602),(534,582)],[(533,506),(706,533),(719,607),(523,555)])
 gap=mask(i,[(562,514),(610,502),(719,551),(720,587),(629,554)])
 t=blend(t,v,gap,4)
 # Remove the narrow corner of the moving tray which changes across the two patches.
 t=blend(t,z,mask(i,[(543,470),(580,460),(593,487),(564,492)]),3)
 floor=warp(k,[(673,588),(719,625),(712,646),(664,610)],[(661,526),(721,544),(722,595),(662,572)])
 t=blend(t,floor,mask(i,[(683,534),(719,518),(719,585),(672,560)]),2)
 rt2=mask(i,[(597,380),(645,390),(662,439),(642,448),(610,405)])
 t=blend(t,i,rt2,2)
 save(e,t,m|top|bottom|gap)

def terminal():
 e='humyn_terminal-00150';i=frame(e,0);v=frame(e,109)
 # Estimate blue ESD-mat color from its uncovered left margin. Borrow fine grain
 # from there and reconstruct the table edge from unobstructed samples in the center.
 y,x=np.indices(i.shape[:2],dtype=np.float32)
 ry=y-(322+.102*x)
 m=mask(i,[(0,540),(0,357),(182,368),(229,293),(273,288),(301,222),(298,104),(356,43),(427,46),
           (441,71),(465,89),(468,115),(549,115),(644,109),(757,229),(824,304),(932,337),(959,332),(959,539)])
 source=cv2.remap(i,np.float32(245+20*np.cos(x*.028)),np.float32(np.clip(ry+335,163,278)+8*np.sin(x*.039)),cv2.INTER_LINEAR)
 grad=np.clip((ry+260)/300,0.,1.)[...,None]
 mat=source*.22+(np.array([125,61,24])*(1-grad)+np.array([159,97,53])*grad)*.78
 # Stagger real texture patches without repeating the stock or either glove.
 x2=191+np.abs((x-130)%140-70)
 y2=153+np.abs((y+x*.15)%250-125)
 detail=cv2.remap(i,x2,np.maximum(y2,170.),cv2.INTER_LINEAR).astype(float)
 mat+=detail-cv2.GaussianBlur(detail,(0,0),9.)
 shade=1-.19*np.exp(-((x-500)/155)**2-((y-202)/112)**2)
 mat*=shade[...,None]
 # Continue the green tape and the dark lip of the workbench across both sleeves.
 edge=cv2.remap(i,np.float32(460+48*np.sin(.012*x)),np.float32(np.clip(ry+369+4.9*np.sin(.012*x),305,445)),cv2.INTER_LINEAR)
 low=cv2.remap(i,np.float32(421+35*np.sin(.009*x)),np.float32(430+12*np.sin(.019*y)+5*np.sin(x*.022)),cv2.INTER_LINEAR)
 final=np.where((ry>48)[...,None],low,edge)
 w=np.clip((-ry-1)/33,0.,1.)[...,None]
 z=np.uint8(np.clip(mat*w+final*(1-w),0,255))
 t=blend(i,z,m,6,12)
 # Restore terminal stock and white spare racks from the unoccupied mat in f109.
 clean=warp(v,[(486,49),(680,23),(760,238),(550,161)],[(491,43),(689,17),(766,234),(557,157)])
 qa=mask(i,[(451,25),(515,0),(584,14),(580,143),(497,152),(472,105),(457,62)])
 qb=mask(i,[(581,84),(615,77),(709,120),(833,161),(804,257),(736,274),(666,220),(605,166),(583,129)])
 t=blend(t,clean,qa,3,0)
 t=blend(t,clean,qb,2,0)
 t=blend(t,z,mask(i,[(430,118),(465,86),(477,125),(465,155)]),3,1)
 # Darken exposed bottom to continue the same apron under the entire table.
 t=blend(t,z,mask(i,[(0,356),(958,456),(959,540),(0,540)]),5)
 save(e,t,m|qa|qb)

def pen():
 e='axon_04-00090';i=frame(e,412);j=frame(e,539)
 # The high-frequency dot sheet must stay photographic. Align f539 at the printed
 # fiducials for the occluded lower row and borrow the repeated pattern for the corner.
 m=mask(i,[(46,536),(78,452),(126,444),(238,506),(405,627),(405,719),(60,719)])
 yy,xx=np.indices(i.shape[:2]);t=blend(i,j,m,3)
 # The moving hand shadows do not overlap across these two views in the lower half.
 a=np.clip((yy-465)/110,0,1)
 v=warp(i,[(405,160),(259,160),(259,437),(405,437)],[(0,184),(146,184),(146,461),(0,461)])
 q=mask(i,[(0,186),(96,189),(121,296),(14,417),(0,427)])
 t=blend(t,v,q,3)
 # Recover lower-right part by reflection of adjacent dot strip.
 q2=mask(i,[(310,518),(405,459),(405,719),(372,719)])
 v2=warp(j,[(244,503),(139,503),(139,708),(244,708)],[(301,495),(406,495),(406,700),(301,700)])
 t=blend(t,v2,q2,4)
 # The previous mark is already red in f539. Restore its unfilled printed dot
 # from f0 before replaying the new ink trace.
 early=frame(e,0)
 ink=mask(i,[(95,657),(113,657),(113,678),(96,678)])
 t=blend(t,early,ink,2)
 upper=warp(i,[(394,175),(272,184),(319,326),(394,321)],[(0,198),(122,206),(81,354),(0,358)])
 ua=mask(i,[(0,192),(106,192),(116,238),(0,243)])
 t=blend(t,upper,ua,1,0)
 save(e,t,m|q|q2)

def pipe():
 e='humyn_54d4c08f-00000';i=frame(e,223)
 # Restore the marble and coiled power lead sample from the pre-contact shot.
 full=frame(e,0)
 j=warp(full,[(175,60),(180,355),(13,320),(5,101)],[(593,8),(589,425),(357,440),(371,41)])
 y,x=np.indices(i.shape[:2]);rng=np.random.default_rng(18)
 field=np.uint8(np.clip(np.float32(i)[np.int32(20+(y*.83)%148),np.int32(772+45*np.cos(x*.009))]*.9,10,246))
 blank=cv2.resize(cv2.flip(i[10:153,:106],1),(960,540))
 blank=np.uint8(np.clip(blank.astype(float)+(rng.normal(0,2,x.shape)-19)[...,None],0,255))
 m=mask(i,[(0,398),(187,283),(309,245),(454,79),(551,70),(624,52),(762,55),(820,146),(959,250),(959,539),(0,539)])
 t=blend(i,blank,m,7)
 # Reproject a genuinely unobstructed cardboard backing. Remove the free tube
 # using nearby paper pixels before fitting the printed label.
 j=frame(e,28)
 c=warp(j,[(345,196),(496,93),(557,189),(412,298)],[(308,154),(485,4),(600,140),(406,273)])
 p=mask(i,[(313,158),(482,8),(596,140),(409,268)])
 # Build plane from visible raw carton, retaining the original label.
 z=warp(i,[(428,58),(487,11),(522,51),(463,98)],[(309,154),(485,4),(604,137),(412,273)])
 z=cv2.GaussianBlur(z,(0,0),1)
 q=mask(i,[(320,148),(415,79),(453,133),(367,217)])
 z=blend(z,i,q,1,0)
 t=blend(t,z,p,1.8,0)
 v=warp(full,[(734,54),(927,56),(922,427),(735,433)],[(783,0),(1045,0),(1020,451),(765,441)])
 right=mask(i,[(775,90),(935,59),(959,132),(959,419),(826,429),(781,391)])
 t=blend(t,v,right,5)
 # preserve the hardware, round spare wheel and edge of printed instruction sheet
 q=mask(i,[(0,309),(146,162),(238,150),(345,242),(311,273),(245,333),(162,392),(0,400)])
 t=blend(t,i,q,3,0)
 save(e,t,m|p|right)
def shoe():
 e='axon_05-00090';i=frame(e,169)
 j=frame(e,450)
 y,x=np.indices(i.shape[:2]);mask2=mask(i,[(229,224),(405,220),(405,573),(247,494)])
 z=np.float32(i.copy())
 for y0 in range(720):
  z[y0,217:]=np.mean(i[y0,222:235],axis=0)
 z=cv2.GaussianBlur(z,(0,0),7)
 t=blend(i,z.astype(np.uint8),mask2,7)
 m=mask(i,[(0,272),(90,296),(154,316),(158,384),(0,458)])
 # Preserve the shoe sidewall silhouette, recreate the dark textile heel.
 a=cv2.GaussianBlur(i,(0,0),4)
 y,x=np.indices(i.shape[:2])
 alt=warp(i,[(128,248),(201,273),(170,311),(114,300)],[(0,262),(163,309),(159,378),(0,460)])
 t=blend(t,alt,m,4,0)
 # The heel lining is visible before lifting the sneaker. Register its original
 # fabric over the thumb instead of stretching the narrow visible sidewall.
 heel=frame(e,84)
 lining=warp(heel,[(95,388),(167,403),(163,480),(74,460)],[(8,278),(106,316),(61,434),(0,415)])
 hm=mask(i,[(0,292),(80,306),(108,321),(76,386),(32,421),(0,413)])
 t=blend(t,lining,hm,3,1)
 save(e,t,m|mask2)
def connector():
 e='humyn_27c96099-01170';i=frame(e,100)
 # The recess is unobstructed in f239. Register its retaining screw, dark socket,
 # lower shell and right panel to remove the foreground tool and fingers.
 j=frame(e,239)
 j=warp(j,[(721,197),(702,287),(772,382),(890,186)],[(606,212),(600,297),(668,382),(765,188)])
 rt=mask(i,[(555,305),(612,280),(661,267),(701,236),(765,216),(770,318),(689,356),(593,377)])
 t=blend(i,j,rt,3,1)
 # Restore clear floor from a patch in the lower right of the original view.
 floor=warp(i,[(706,397),(788,384),(814,525),(639,511)],[(719,272),(960,264),(967,552),(652,516)])
 rr=mask(i,[(731,327),(756,251),(829,259),(959,389),(960,540),(864,539),(735,369),(714,349)])
 t=blend(t,floor,rr,6,4)
 # Copy the overmould and curved bumper from a second revealed view.
 k=warp(frame(e,219),[(610,159),(661,196),(647,341),(548,352)],[(606,212),(658,248),(646,393),(539,406)])
 l=mask(i,[(517,369),(563,332),(597,325),(624,354),(634,396),(560,427),(505,437)])
 t=blend(t,k,l,2,0)
 y,x=np.indices(i.shape[:2],dtype=np.float32)
 sx=202+61*np.cos(.018*x)
 sy=y-(437-.00031*(x-440)**2)+422+(sx-211)*.11
 arc=cv2.remap(i,sx,np.minimum(sy,536.),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
 left=mask(i,[(205,539),(286,471),(376,422),(480,391),(521,371),(544,398),(544,436),(494,474),(446,539)])
 t=blend(t,arc,left,3)
 # Preserve the existing red lamp lens, loose wire loop, and flange.
 cable=mask(i,[(537,447),(603,434),(640,397),(676,364),(700,352),(695,387),(616,506),(539,517)])
 t=blend(t,i,cable,2,0)
 floorL=warp(i,[(5,455),(108,472),(105,513),(5,530)],[(188,475),(437,502),(430,558),(199,556)])
 t=blend(t,floorL,mask(i,[(246,496),(401,504),(410,540),(233,540)]),3)
 # Blend the service-pocket lip and the white area to the left of the cable.
 lip=warp(i,[(564,249),(593,239),(617,229),(555,290)],[(502,355),(531,345),(570,320),(490,393)])
 t=blend(t,lip,mask(i,[(508,348),(550,333),(577,320),(572,342),(539,362),(498,377)]),3)
 minor=mask(i,[(639,374),(687,360),(688,372),(640,398)])
 t=blend(t,i,minor,1,0)
 save(e,t,rt|rr|l|left)

def tape():
 e='humyn_0fb53bfd-01050';i=frame(e,179)
 # Restore the two straight carton flaps from an unobscured seam in the same clip.
 v=frame(e,269)
 m=mask(i,[(306,43),(640,32),(707,196),(714,274),(949,536),(30,539),(304,159)])
 # Fill the occluded operator legs with a reprojected unobstructed floor patch.
 base=frame(e,0)
 floor=warp(base,[(38,56),(355,54),(313,306),(45,455)],[(15,5),(945,5),(936,528),(2,534)])
 t=blend(i,floor,m,9)
 t=blend(t,floor,mask(i,[(0,147),(278,99),(361,327),(460,539),(0,540)]),12)
 # Preserve both brown strips and the printed center packaging mark.
 v=warp(v,[(409,100),(636,102),(645,430),(398,430)],[(411,-8),(636,-2),(629,334),(389,325)])
 v[:,:379]=cv2.resize(i[:173,333:388],(379,540))
 v[:,650:]=cv2.resize(i[:150,658:710],(310,540))
 q=mask(i,[(318,0),(733,0),(726,333),(311,325)])
 # Restore the cast shadow along the bottom edge to anchor the package.
 shadow=mask(i,[(310,0),(735,0),(772,378),(353,364)])
 alpha=cv2.GaussianBlur(shadow,(0,0),16)[...,None].astype(float)/255
 t=np.uint8(t.astype(float)*(1-.47*alpha))
 t=blend(t,v,q,1,0)
 save(e,t,m|q|mask(i,[(0,187),(276,173),(334,475),(345,540),(0,540)]))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('episodes',nargs='*',help='Optional station IDs to rebuild')
 ids=parser.parse_args().episodes
 registry={'galafinger_00-00630':bore,'v6_open_drawer':drawer,'humyn_terminal-00150':terminal,
           'axon_04-00090':pen,'humyn_54d4c08f-00000':pipe,'axon_05-00090':shoe,
           'humyn_27c96099-01170':connector,'humyn_0fb53bfd-01050':tape}
 for eid in ids or registry:
  if eid not in registry:parser.error('Unregistered station '+eid)
  registry[eid]()
