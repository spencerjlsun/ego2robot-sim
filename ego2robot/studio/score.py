"""Glass / Contact — an original, sample-free stereo score for the 150 s research film.
120 bpm. F# minor opens to A major. Render all instruments and effects from equations.
"""
from pathlib import Path
import numpy as np, wave
from scipy import signal
F=48000;T=150;N=T*F;p=2*np.pi
rng=np.random.default_rng(755)
bed=np.zeros((N,2),np.float32);rhythm=bed.copy();fx=bed.copy()
def put(arr,at,y,vol,pan=0):
 n=int(at*F);l=min(len(y),N-n)
 if l<1:return
 for k in (0,1):arr[n:n+l,k]+=vol*np.sqrt(.5+pan*(k-.5))*y[:l]
def filt(y,f,ty='lowpass',o=2):return signal.sosfilt(signal.butter(o,f,ty,fs=F,output='sos'),y)
def time(n):return np.arange(round(F*n))/F
def air(t,h=2500):return filt(rng.normal(size=len(t)),h,'highpass')
def hz(midi):return 440*2**((midi-69)/12)
def tone(arr,at,midi,dur,vol,k='bell',pan=0):
 t=time(dur);f=hz(midi);x=t*f*p
 if k=='cloud':
  y=(np.sin(x+np.sin(t*5.5)*.21)+.55*np.sin(x*1.003)+.33*np.sin(x*2.002)+.19*np.sin(x*2.997)+.18*np.sin(x*3.991))
  y*=np.sin(t*np.pi/dur)**1.5
 elif k=='bass':
  y=np.tanh(np.sin(x)*1.8+.36*np.sin(x*2)+.25*np.sin(x*3)+.10*np.sin(x*5))
  y*=(1-np.exp(-t*150))*(.72+.28*np.exp(-14*t))*np.minimum(1,(dur-t)/.07)
 elif k=='pluck':
  y=(np.sin(x+.78*np.sin(x*2)*np.exp(-14*t))+.38*np.sin(x*2.001)+.16*np.sin(x*3.001))
  y*=np.exp(-11*t)*(1-np.exp(-t*480))
 else:
  y=np.sin(x+.54*np.exp(-13*t)*np.sin(x*2.001))+.32*np.sin(x*1.002)+.38*np.sin(x*2.001)*np.exp(-2.9*t)+.13*np.sin(x*3.02)*np.exp(-8*t)+.13*np.sin(x*4.01)*np.exp(-3*t)
  y*=np.exp(-2.3*t)*(1-np.exp(-t*190))
 y*=np.minimum(1,(dur-t)/.016)
 put(arr,at,y,vol,pan)
def kick(at,v):
 t=time(.47)
 put(rhythm,at,(np.sin(p*(48*t+3.1*(1-np.exp(-38*t))))*np.exp(-8*t)+air(t)*.055*np.exp(-220*t))*(1-np.exp(-700*t)),v)
def snare(at,v):
 t=time(.24);y=air(t,850)
 put(rhythm,at,np.sin(t*p*208)*np.exp(-34*t)*.42+filt(y,7900)*np.exp(-21*t)*.81,v)
 for j in range(3):
  t=time(.052)
  put(rhythm,at+.011*j,filt(air(t,1200),4600)*np.exp(-85*t),v*.76,(j-1)*.5)
def tic(at,v,long=False,pan=0):
 t=time(.32);put(rhythm,at,air(t,7200)*np.exp((-18 if long else -70)*t),v,pan)
def wash(at,u,v,rev=False):
 t=time(u);y=filt(air(t,750),3800)
 y*=np.sin(np.pi*t/u)**3 if not rev else np.exp(-3.3*t/u)*(1-np.exp(-t*60))
 put(fx,at,y,v,-.57);put(fx,at+.015,y,v,.57)
def hit(at):
 t=time(2.5);put(fx,at,np.sin(p*(41.2*t+1.2*(1-np.exp(-6*t))))*np.exp(-2.7*t),.39)
 wash(at,2,.13,True)
A=[(30,[54,57,61,68]),(26,[50,57,61,64]),(33,[52,57,61,71]),(28,[52,56,59,66])]
B=[(26,[54,57,61,64]),(28,[52,56,61,66]),(30,[52,57,61,68]),(33,[52,57,61,71])]
C=[(30,[49,56,57,64]),(26,[50,54,57,64]),(35,[54,57,61,62]),(28,[52,56,59,66])]
motifs=[[73,76,80,78,76,73],[69,73,76,78,76,73],[76,73,71,69,71,73],[68,71,76,78,76,71]]
for ta,tb,seq,level in [(0,5,A,.1),(5,19,C,.43),(19,25,B,.25),(25,39,A,.58),(39,55,B,.72),(55,87,A,1),(87,103,C,.79),(103,105,A,.08),(105,119,B,.37),(119,135,A,.85),(135,141,B,.74),(141,150,B,.0)]:
 for i,x in enumerate(np.arange(ta,tb,2)):
  beat=(i if level>.7 else i//2)%4
  bass,ch=seq[beat]
  if ta==141:bass,ch=(33,[52,57,61,71])
  for j,m in enumerate(ch):
   tone(bed,max(0,x-.8)+.03*j,m,3.7,.079 if level>.6 else .063,'cloud',-.55+j*.37)
  if x<149:
   tone(bed,x,bass,1.94,.25 if level>.6 else .151,'bass')
   if level>.47:tone(bed,x+.751,bass+12,.201,.12,'bass')
  if ta<141:
   for j,q in enumerate([0,.25,.5,.75,1,1.25,1.5,1.75]):
    if level<.51 and j%3:continue
    if level>=.74 and i%4==3 and j in (1,4,7):
     tone(bed,x+q-.125,ch[(j+1)%4]+12,.51,.07,'pluck',-.36)
    tone(bed,x+q,ch[[0,2,1,3,2,1,3,1][j]]+12,.68,.05+.076*level,'pluck',.5*np.sin(j*1.8))
  if level>.63:
   for f in ([0,.5,1,1.5] if level>.79 else [0,.75,1.25]):kick(x+f,.67)
   for f in [.5,1.5]:snare(x+f,.25)
  elif level>.2:
   kick(x,.51)
   if i%2==0:kick(x+.75,.32)
   snare(x+1,.19)
  if level>.3:
   for j in range(8):
    tic(x+.25*j,.03+.06*(j%2),j==3 or level>.81 and j%2,-.38 if j%2 else .38)
    if level>.65:tic(x+.25*j+.125,.036,False,.29)
  if i%2==0 and ta!=141:
   for j,tm in enumerate([0,.75,1.5,2.25,2.75,3.5]):
    if x+tm>=tb or level<.48 and j%2==1:continue
    tone(bed,x+tm,motifs[A.index((bass,ch)) if seq==A else beat][j],2.6,.107-.008*j,pan=.31*np.cos(j))
for a,n in [(140.98,69),(141.38,73),(141.75,76),(142.56,83),(143.14,81),(145,76),(145.5,73),(146,69)]:
 tone(bed,a,n,3.8,.103,pan=np.sin(a*2)*.35)
for t in (0,5,19,25,37,49,55,71,87,93,99,105,119,125,135,141):
 if t>0:wash(t-1.71,2.33,.146)
 hit(t)
for t in (1.5,3,8.5,12,15.5,31,43,47,59,63,67,75,79,83,110,115,129,137):
 wash(t-.41,.71,.12)
for t in np.arange(25.35,27.36,.49):tic(t,.23)
for i,t in enumerate(np.arange(135,139,.5)):
 tone(fx,t,[69,71,73,76,78,80,81,85][i],1.3,.09,pan=-.7+i*.2)
for k in range(2):
 for lag,vol in [(.375,.158),(.75,.087),(.937,.038),(1.125,.046)]:
  d=round(lag*F);fx[d:,k]+=vol*bed[:-d,1-k]
 ir=air(time(1.32),185)*np.exp(-time(1.32)*5)
 ir[:1890]=0;ir=filt(ir,6300);ir/=np.linalg.norm(ir)
 y=signal.oaconvolve(bed[:,k]+.38*rhythm[:,k],ir.astype('f'),mode='full')
 fx[:,k]+=y[:N]*.245
phase=np.mod(np.arange(N)/F,.5)
bed*=(1-.175*np.exp(-phase*15))[:,None]
mix=bed+rhythm+fx
mix=np.tanh(mix*1.025)*.91
mix[:400]*=np.linspace(0,1,400)[:,None];mix[-F*5:]*=np.linspace(1,0,F*5)[:,None]**1.5
print('rms',20*np.log10(np.mean(mix**2)**.5),'peak',20*np.log10(abs(mix).max()))
with wave.open(str(Path(__file__).with_name('Glass_Contact.wav')),'wb')as out:
 out.setparams((2,2,F,N,'NONE',''));out.writeframes(np.int16(mix*32767).tobytes())
