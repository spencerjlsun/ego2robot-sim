"""Photographic plates from calibrated references and local donor patches.
All coordinates in this file are in the reference views. No extrapolation
of edges, no head motion. Script runs from the release workspace.
"""
from pathlib import Path
import cv2 as cv,numpy as np
D=Path(__file__).resolve().parent
BASE=D.parents[2];OUT=BASE/'outputs';DUAL=OUT/'expansion/09_dual'
POL=OUT/'expansion/08_long';CAP=OUT/'research/14_transfer'
def frames(p,ks):
 if not p.is_file():
    out=[cv.imread(str(p.parent/(p.stem+'_'+str(k)+'.png'))) for k in ks]
    assert all(x is not None for x in out)
    return out
 c=cv.VideoCapture(str(p));out=[]
 for k in ks:
    c.set(1,k);ok,b=c.read();assert ok;out.append(b)
 c.release();return out
def patch(base,src,pts,sigma=2,mask=None):
 h,w=base.shape[:2]
 a=np.zeros((h,w),np.uint8);cv.fillPoly(a,[np.int32(pts)],255)
 if mask is not None:cv.bitwise_or(mask,a,mask)
 a=cv.GaussianBlur(a,(0,0),sigma)[...,None]/255.
 base[:]=np.clip(base*(1-a)+src*a,0,255).astype(np.uint8)
def donor(photo,src,dst):
 m=cv.estimateAffinePartial2D(np.float32(src),np.float32(dst),method=cv.LMEDS)[0]
 return cv.warpAffine(photo,m,photo.shape[1::-1],borderMode=cv.BORDER_REFLECT_101)
def tray(wide):
 p=DUAL/'01/source';im=cv.imread(str(p/'reference.png'));m=np.zeros(im.shape[:2],np.uint8)
 d=frames(p/'clip.mp4',[71])[0]
 shifted=cv.warpAffine(d,np.float32([[1,0,19],[0,1,-125]]),(1280,720),borderMode=cv.BORDER_REFLECT_101)
 shifted=cv.convertScaleAbs(shifted,alpha=1.08)
 patch(im,shifted,[(480,358),(530,345),(813,345),(834,563),(816,600),(480,600)],9)
 if wide:
    b=cv.imread(str(p/'background.png'))
    patch(im,b,[(500,90),(865,90),(918,270),(863,347),(492,347),(483,261)],5,m)
 return im,m
def bundles(wide):
 p=DUAL/'02/source';im=cv.imread(str(p/'reference.png'))
 m=np.zeros(im.shape[:2],np.uint8)
 d=frames(p/'clip.mp4',[16])[0]
 # Use green floor and specular falloff from an unoccupied part of the conveyor.
 belt=cv.warpAffine(d,np.float32([[1.4,-.14,-527],[.14,1.4,95]]),(1280,720),borderMode=cv.BORDER_REFLECT_101)
 bg=cv.imread(str(p/'background.png'))
 patch(im,bg,[(59,465),(122,418),(519,353),(545,514),(466,561),(66,580)],3,m)
 patch(im,bg,[(233,720),(377,624),(479,555),(625,570),(665,629),(621,720)],4,m)
 patch(im,bg,[(681,596),(773,478),(901,482),(1173,720),(722,711)],2,m)
 patch(im,belt,[(115,446),(444,397),(517,429),(433,535),(182,533),(91,496)],10,m)
 # The polished rail is interrupted by the nearer hand. Reuse a segment of rail.
 rail=cv.warpAffine(im,cv.getRotationMatrix2D((807,569),-14.,1.0),(1280,720))
 rail=cv.warpAffine(rail,np.float32([[1,0,-154],[0,1,56]]),(1280,720))
 # Reconnect the short arc between the two observed edges of the conveyor.
 y,x=np.indices((720,1280));arc=636.-.492*(x-857)-.00107*(x-857)**2
 delta=y-arc
 profile=np.interp(delta,[-40,-12,-9,-3,-1,2,6,8,10,12,15,24,30,33,36,40,43,64,77],[50,51,94,212,232,241,242,134,126,234,254,248,230,126,156,110,66,45,37])
 tint=np.clip(-delta/18,0,1)
 rail=np.uint8(np.clip(np.stack([profile*(1-.38*tint),profile*(1+.20*tint),profile*(1-.84*tint)],-1),0,255))
 patch(im,rail,[(688,714),(770,655),(871,596),(968,540),(1023,512),(1069,539),(932,664),(821,718)],4,m)
 return im,m
def tallcap(wide):
 a,b,c,d=frames(CAP/'source/ep0003_left.mp4',[0,27,470,518])
 im=b.copy();m=np.zeros(im.shape[:2],np.uint8)
 upper=donor(d,[(569,428),(624,442),(665,456),(707,468),(574,533),(655,562)],[(424,414),(481,421),(528,431),(572,435),(462,538),(548,541)])
 lower=donor(c,[(362,602),(481,648),(320,605)],[(251,617),(361,651),(206,601)])
 # Surface not captured below the right hand. Use the unobstructed dark desk next to the book.
 y,x=np.indices(b.shape[:2]);src=cv.remap(a, np.float32(198+np.mod(x,150)), np.float32(535+np.mod(y,117)),cv.INTER_LINEAR)
 fade=np.clip((1.-.0029*(x-473)-.0021*(y-529)),.13,1)
 desk=np.uint8(np.clip(cv.GaussianBlur(src,(7,7),2)*fade[...,None],0,255))
 patch(im,desk,[(264,723),(347,649),(390,538),(438,527),(563,467),(614,475),(684,573),(751,722)],4,m)
 patch(im,lower,[(335,650),(381,587),(465,542),(454,613),(377,727),(252,725)],4,m)
 patch(im,upper,[(422,546),(444,462),(505,450),(578,455),(580,490),(610,494),(616,532),(586,581),(513,604),(444,584)],2)
 return im,m
def polish(wide):
 a,b,c,d=frames(POL/'source/ego_source.mp4',[410,825,1502,1512]);im=c.copy();m=np.zeros(im.shape[:2],np.uint8)
 # Register the lower row of the press by its fasteners. Fill only the hand region.
 donor1=donor(a,[(446,241),(588,267),(500,328)],[(511,267),(648,269),(575,341)])
 base=donor(b,[(575,377),(654,529)],[(745,378),(819,525)])
 patch(im,base,[(449,378),(726,347),(826,497),(829,543),(365,543),(407,482)],5,m)
 patch(im,donor1,[(480,298),(524,259),(629,253),(686,260),(709,350),(645,378),(593,411),(494,391),(488,344)],2)
 patch(im,np.roll(d,5,axis=0),[(479,240),(563,232),(594,231),(592,286),(584,344),(554,347),(505,332)],2)
 # Repeat the vertical guide rails on the lower press where the glove covers the original metal.
 guide=cv.flip(c,1)
 guide=cv.warpAffine(guide,np.float32([[1,0,202],[0,1,7]]),(960,540))
 patch(im,guide,[(666,365),(744,354),(767,374),(832,540),(688,540)],2,m)
 # Lower recessed support, sampled from a side platen on the source press.
 shadowed=cv.warpAffine(c,np.float32([[1,0,179],[0,1,97]]),(960,540))
 patch(im,shadowed,[(430,393),(474,373),(542,364),(639,358),(693,361),(735,540),(388,540)],3,m)
 patch(im,cv.convertScaleAbs(shadowed,alpha=.39),[(586,393),(647,344),(684,356),(726,540),(573,540)],2,m)
 patch(im, np.roll(im,54,axis=0),[(716,502),(764,508),(778,540),(720,540)],3,m)
 return im,m
def get(case,wide):
 im,m=globals()[case](wide)
 return cv.resize(im,(960,720 if case=='tallcap' and not wide else 540),interpolation=cv.INTER_AREA)[:,:,::-1].copy(),cv.resize(m,(960,720 if case=='tallcap' and not wide else 540),interpolation=cv.INTER_NEAREST)>0
if __name__=='__main__':
 for name in ['tray','tallcap','bundles','polish']:
    im,m=get(name,False);cv.imwrite(str(D/(name+'_plate.jpg')),im[:,:,::-1])
