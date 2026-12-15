"""Keyframes, a compact view of the saved spec and the real plate used in rendering."""
from common import (INK, NAVY, TEAL, SLATE, WHITE, CARD, PNAVY, PTEAL, EDGE,
                    EXAMPLE, RES, SHOW, load, photo, video_frame)


def stage(cv,x,y,w,h,k,title,col=NAVY):
    cv.box(x,y,w,h,WHITE,TEAL if k==3 else EDGE,lw=1 if k==3 else .7,r=.062)
    if k==3:
        cv.box(x+.009,y+.009,w-.018,.31,PTEAL,r=.055,z=2)
    cv.box(x+.082,y+.069,.192,.192,col,r=.05,z=3)
    cv.text(x+.178,y+.165,str(k),7.75,'bold',WHITE,'center','center')
    cv.text(x+.335,y+.165,title,7.95,'bold',col,va='center',within=(x,y,w,h))


def top(cv,x,y,w,h,ep):
    assert ep == EXAMPLE['example']
    m = part = EXAMPLE
    indices = EXAMPLE['distilled_frame_indices']
    a = 2.22
    stage(cv,x,y,a,h,1,'Zero-token keyframe distillation')
    for j,i in enumerate(indices):
        xx = x+.085+j*.414
        cv.image(photo(video_frame(ep,i),.398/.406),xx,y+.375,.398,.406,radius=.016,lw=.4)
        cv.text(xx+.199,y+.824,f'f{i}',6.55,'bold',SLATE,'center')
    cv.chip(x+.085,y+1.023,'Farnebäck flow + RANSAC',size=6.55,fc=CARD,color=INK,pad=.051)
    cv.chip(x+1.43,y+1.023,'$0 API cost',size=6.55,fc=PTEAL,color=TEAL,pad=.051)
    cv.arrow((x+a+.013,y+.65),(x+a+.129,y+.65),NAVY,1,ms=6)
    x,w = x+a+.14,w-a-.14
    stage(cv,x,y,w,h,2,'Prompt-cached gpt-6.3-astra reasoning')
    cv.box(x+.09,y+.331,w-.18,.22,PNAVY,r=.03,z=2)
    cv.text(x+.164,y+.44,'system_prompt.txt',7.15,'bold',NAVY,va='center')
    cv.text(x+w-.164,y+.44,'Immutable shared prefix',6.95,color=NAVY,ha='right',va='center')
    objs = ', '.join(EXAMPLE['objects'])
    events = ' → '.join(EXAMPLE['events'])
    box = x+.09,y+.605,w-.18,.61
    cv.box(*box,CARD,EDGE,r=.036,z=2)
    cv.text(x+.164,y+.66,'SelectiveWorldSpec',7.25,'bold',NAVY,within=box)
    for j,s in enumerate([f'active_3d   [{objs}]',
                          f"camera_fit  {EXAMPLE['fovy_deg']}° vertical FOV",
                          f'events      {events}']):
        cv.text(x+.164,y+.807+.122*j,s,6.25,family='DejaVu Sans Mono',within=box)
    return part,m


def reconstruction(cv,x,y,w,h,ep,part,m):
    plate = SHOW/f'{ep}__plate.webp'
    bg = load(RES/'exp1_summary.json')['overall']['mean_background_preservation_ratio']
    stage(cv,x,y,w,h,3,'Selective reconstruction',TEAL)
    cv.text(x+w-.10,y+.165,'Simulate only what the task touches',7.85,'bold',TEAL,'right','center')
    cv.line([x+w/2]*2,[y+.415,y+h-.105],EDGE)
    for k,(title,img,notes) in enumerate([
        ('A   Active 3D physics core', SHOW/f'{ep}__wide_00108.webp',
         ['MJCF','500–800 Hz','Real contact','dynamics']),
        ('B   Preserved photographic plate',plate,
         ['Hand-masked','Stabilized',f'{bg:.1%} mean','pixels kept'])]):
        xx = x+.103+k*w/2
        cv.text(xx,y+.41,title,7.8,'bold',TEAL)
        cv.image(photo(img,1.51/.81,(.11,.05,.9,.94) if not k else None),xx,y+.615,1.51,.81)
        for j,t in enumerate(notes):
            cv.text(xx+1.60,y+.715+.147*j+(.055 if j>1 else 0),t,7.08,
                    'bold' if j==(2 if k else 1) else 'normal',TEAL if j==(2 if k else 1) else INK)
