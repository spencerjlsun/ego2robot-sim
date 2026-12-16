"""Produce an unabridged side-by-side review reel from the checked sequence files."""
from pairs import *
from PIL import Image, ImageDraw, ImageFont
def run():
 m=read(S/'manifest.json');tasks=m['tasks'];W,H=1280,504
 tmp=L/'joined.mp4';chapter=L/'chapters.ffmeta'
 base=Path('/System/Library/Fonts/Supplemental')
 def font(name,size):
  try:return ImageFont.truetype(str(base/(name+'.ttf')),size)
  except OSError:return ImageFont.truetype('DejaVuSans.ttf',size)
 title,meta,small=font('Arial Bold',23),font('Andale Mono',15),font('Arial',15)
 stream=imageio_ffmpeg.write_frames(str(tmp),(W,H),pix_fmt_in='bgr24',pix_fmt_out='yuv420p',fps=30,codec='libx264',macro_block_size=1,quality=None,output_params=['-threads','5','-crf','18','-preset','veryfast'])
 stream.send(None);count=0;chapters=[];cm=[';FFMETADATA1','title=Ego2Robot • Source-view collection','artist=Jianli Sun','comment=Institute of Automation, Chinese Academy of Science']
 for no,t in enumerate(tasks,1):
  k=t['id'];p=S/k;z=dict(np.load(p/'motion.npz',allow_pickle=False));cap=video(p/'comparison_orig_vs_robot.mp4')
  mult=30//t['hz'];n=t['frames'];w0,h0=[int(cap.get(i))for i in [3,4]];w=min(W,round(w0*360/h0));offset=(1280-w)//2
  card=Image.new('RGB',(W,H),'#142323');d=ImageDraw.Draw(card)
  d.text((20,14),f'{no:02d} / {len(tasks)}',font=meta,fill='#FF9975');d.text((112,9),t['title'],font=title,fill='#fcfbf5')
  d.text((1260,15),'Ego2Robot    /    Jianli Sun',font=meta,fill='#e5ebe8',anchor='rt')
  d.text((20,45),'HUMAN   /   '+(t['sources'][0]if len(t['sources'])==1 else 'GalaFinger • bore service'),font=meta,fill='#b0c6bd')
  d.text((660,45),('DUAL PANDA' if len(t['arms'])==2 else 'PANDA')+'   /   '+k,font=meta,fill='#b0c6bd')
  d.text((20,475),'Institute of Automation, Chinese Academy of Science',font=small,fill='#a9b9b4')
  a=cv.cvtColor(np.array(card),cv.COLOR_RGB2BGR);start=count
  def label(x,y,text,colour=(232,241,240),size=.53):cv.putText(a,text,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,colour,1,cv.LINE_AA)
  for i in range(n):
   ok,rgb=cap.read();assert ok
   a[70:430,offset:offset+w]=cv.resize(rgb,(w,360),interpolation=cv.INTER_AREA)
   a[430:472]=(35,35,20);a[472:498,640:]=(35,35,20)
   label(20,460,'SOURCE  %04d    /    ROBOT  %04d' %(z['source_frame_idx'][i],i))
   label(370,460,str(z['phase'][i]).replace('_',' ').upper(),(117,153,255),.51)
   for h,arm in enumerate(t['arms']):
    xyz=z['eef_xyz_base_m'][i,h];on=z['contact_flag'][i,h];y=456+26*h
    label(660,y,arm.upper()+'   XYZ (m)   '+('  '.join('%+.3f'%f for f in xyz)),size=.52)
    label(1154,y,'CONTACT'if on else 'FREE',(127,210,166)if on else(172,183,176),.48)
   a[500:]=(71,75,52);a[500:,:round(W*(i+1)/n)]=(86,123,237)
   for _ in range(mult):stream.send(a);count+=1
  assert not cap.grab();cap.release()
  chapters.append(dict(id=k,first_frame=start,stop_frame_exclusive=count,start_s=start/30,end_s=count/30))
  cm.extend(['[CHAPTER]','TIMEBASE=1/30','START='+str(start),'END='+str(count),'title='+t['title']])
  print(k,count,flush=True)
 stream.close();chapter.write_text('\n'.join(cm)+'\n')
 dest=S/'Ego2Robot.mp4';subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(tmp),'-i',str(chapter),'-map_metadata','1','-map_chapters','1','-codec','copy','-movflags','+faststart',str(dest)],check=True)
 write(S/'chapters.json',chapters);cap=video(dest);i=0
 while cap.grab():i+=1
 assert i==count;print('Verified',i,'frames',i/30);cap.release()
if __name__=='__main__':run()
