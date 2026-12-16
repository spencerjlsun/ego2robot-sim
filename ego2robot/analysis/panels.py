from pathlib import Path
import sys,hashlib,os,json
import cv2 as cv,numpy as np
cv.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'paper/source/panels';P.mkdir(exist_ok=True)
prev=ROOT/'results/native/episodes'
import csv
keys=json.load((ROOT/'native/cases.json').open())
ids=[keys[i]['id']for i in [0,4,8,12,16,20,24,28]]
def square(img,w,h):
 H,W=img.shape[:2];z=min(W/w,H/h);dx=round(w*z/2);dy=round(h*z/2)
 return cv.resize(img[H//2-dy:H//2+dy,W//2-dx:W//2+dx],(w,h),interpolation=cv.INTER_AREA)
def grab(path,u):
 v=cv.VideoCapture(str(path));v.set(1,round(u*(v.get(7)-1)));ok,bgr=v.read();v.release();assert ok
 return bgr
def export(img,k):cv.imwrite(str(P/(str(k)+'.jpg')),img,[1,94])
for j,(eid,u) in enumerate(zip(ids,[.27,.58,.51,.41,.44,.88,.63,.52])):
 for i,name in enumerate(['human','robot_reconstructed','wide']):
  export(square(grab(prev/eid/(name+'.mp4'),u),418,316),f'v{j}_{i}')
for j,role in enumerate(['human','robot_reconstructed','wide']):
 export(square(grab(prev/ids[3]/(role+'.mp4'),.47),640,375),f's{j}')
export(square(cv.imread(str(prev/ids[3]/'plate.png')),640,375),'plate')
for j,k in enumerate(['panda','iiwa','ur5e','dexterous_allegro']):
 export(square(cv.imread(str(ROOT/f'results/exp2_native_stills/galafinger_04-00450__{k}__wide.png')),544,400),f'r{j}')
