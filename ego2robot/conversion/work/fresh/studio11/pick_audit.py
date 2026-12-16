"""Read back endpoint colors, overlapping grasps and reference coverage for a screening record."""
from pick import *
import csv
def pair(k):
 out=LAB/str(k);vid=out/'robot_reconstructed.mp4'
 f=cv.VideoCapture(str(vid),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
 ok,b=f.read();assert ok;f.set(1,int(f.get(7))-1);ok,z=f.read();assert ok
 f.release()
 a=cv.imread(str(LAB/f'{k}.png'));e=cv.imread(str(LAB/f'{k}b.png'))
 return a,b,e,z
def metrics(k):
 out=LAB/str(k)
 read=lambda x:json.loads((out/(x+'.json')).read_text())
 gate=read('gate');fit=read('fit');cam=read('camera')
 a,b,e,z=pair(k)
 row=dict(episode=eid(k),source_start=windows[k][0],source_end=windows[k][1],max_contact_mm=round(gate['metrics']['max_substep_overlap_m']*1000,3),both_grip_s=round(gate['metrics']['overlapping_grasp_s'],3),max_rim_error_px=round(float(np.linalg.norm(np.array(fit['observed_bin_quad'])-fit['projected_bin_quad'],axis=1).max()),2),mean_unchanged_fraction=round(cam['mean_source_fraction'],4))
 for obj in ['sponge','tube']:
  center=np.mean(fit[obj]['box'],axis=0)
  pt=[*fit[obj]['xy'],.037 if obj=='sponge' else .021]
  xyz=np.array(cam['R'])@pt+cam['t'];uv=(np.array(cam['K'])@xyz)[:2]/xyz[2]
  row[obj+'_marker_projection_error_px']=round(float(np.linalg.norm(center-uv)),2)
  y,x=np.indices(a.shape[:2]);roi=(x-uv[0])**2+(y-uv[1])**2<80**2
  def region(im):
   h,s,v=cv.split(cv.cvtColor(im,cv.COLOR_BGR2HSV))
   test=(h>=17)&(h<=43)&(s>85)&(v>102) if obj=='sponge' else (h>=76)&(h<=105)&(s>90)&(v>90)
   return test&roi
  u,v=region(a),region(b)
  row[obj+'_initial_visible_color_iou']=round(float((u&v).sum()/max(1,(u|v).sum())),3)
  row[obj+'_final_yaw_deg']=round(gate['metrics']['obj_'+obj]['projected_long_axis_yaw_deg'],2)
  row[obj+'_final_tilt_deg']=round(gate['metrics']['obj_'+obj]['top_normal_tilt_deg'],2)
  row[obj+'_min_wrench_margin']=round(gate['metrics']['obj_'+obj]['sampled_wrench_margin'],5)
 tiles=[]
 for i,img in enumerate([a,b,e,z]):
  tile=cv.resize(img[63:474,175:771],(282,194),interpolation=cv.INTER_AREA)
  cv.putText(tile,str(k).zfill(5)+' '+['source','robot','source end','robot end'][i],(3,14),0,.42,(250,250,250),1,cv.LINE_AA)
  tiles.append(tile)
 return row,np.hstack(tiles)
if __name__=='__main__':
 rows=[];images=[]
 for k in windows:
  if not(LAB/str(k)/'camera.json').is_file():continue
  row,tile=metrics(k)
  rows.append(row);images.append(tile)
  print(k,row['sponge_initial_visible_color_iou'],row['tube_initial_visible_color_iou'],flush=True)
 for n in range(0,len(images),6):cv.imwrite(str(LAB/('endpoints%d.jpg'%(n//6))),np.vstack(images[n:n+6]),[1,95])
 with (LAB/'measurement.csv').open('w',newline='')as out:
  wr=csv.DictWriter(out,fieldnames=list(rows[0]))
  wr.writeheader();wr.writerows(rows)
