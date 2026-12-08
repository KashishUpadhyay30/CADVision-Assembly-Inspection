"""Mask-guided, reference-assisted inspection for the supplied fixed-view dataset."""
from pathlib import Path
import argparse, csv, json
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MIN_AREA = 100 # pixels at supplied image resolution
COLORS = {'PRESENT':(46,170,105),'PRESENT_CHANGED':(235,168,45),'ABSENT':(235,65,72),'SUSPECTED_ABSENT':(235,65,72),'REVIEW':(235,168,45),'NOT_VERIFIABLE':(130,145,161)} # RGB

def read(path):
    a=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if a is None: raise ValueError(f'Cannot read {path}')
    return a

def features(a):
    g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g-cv2.GaussianBlur(g,(0,0),5)

def best_match(ref,test,mask,x,y,w,h):
    """Search local translations and rotations of high-pass real reference texture."""
    pad=25; search=25; H,W=mask.shape
    if x<pad+search or y<pad+search or x+w+pad+search>W or y+h+pad+search>H:
        return 0.,0,0,0
    x-=pad;y-=pad;w+=2*pad;h+=2*pad
    a=features(ref[y:y+h,x:x+w]); b=features(test[y-search:y+h+search,x-search:x+w+search])
    z=cv2.erode(mask[y:y+h,x:x+w],np.ones((3,3),np.uint8))
    if z.sum()<30: return 0.,0,0,0
    best=(-1.,0,0,0)
    for angle in range(-180,180,15):
        A=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
        at=cv2.warpAffine(a,A,(w,h)); zt=cv2.warpAffine(z,A,(w,h),flags=cv2.INTER_NEAREST)
        q=cv2.matchTemplate(b,at,cv2.TM_CCORR_NORMED,mask=zt)
        q=np.nan_to_num(q,nan=-1,posinf=-1,neginf=-1)
        _,v,_,(xx,yy)=cv2.minMaxLoc(q)
        if v>best[0]: best=(float(v),angle,xx-search,yy-search)
    return best

def load(data):
    data=Path(data); ref=read(data/'BG_00.png'); cad=read(data/'FG_00.png'); H,W=ref.shape[:2]
    if cad.shape!=ref.shape: raise ValueError('CAD/reference must share the same view and resolution')
    raw=read(data/'Mask_00_00.bmp')
    ids=cv2.resize(raw[:,:,2],(W,H),interpolation=cv2.INTER_NEAREST)
    mapping=json.loads((data/'0000.json').read_text(encoding='utf-8-sig'))
    parts=mapping.get('Mask_00_00.bmp')
    if parts is None:
        if len(mapping)!=1: raise ValueError('Ambiguous JSON mask mapping')
        parts=next(iter(mapping.values()))
    regions=[]
    for part in parts:
        i=int(part['StencilValue']); n,labels,stats,_=cv2.connectedComponentsWithStats((ids==i).astype(np.uint8),8)
        if n==1: regions.append((part,None,None,0)); continue
        k=1+int(np.argmax(stats[1:,4])); x,y,w,h,area=map(int,stats[k]);
        if area<MIN_AREA or min(w,h)<3: regions.append((part,None,None,area)); continue
        # Largest connected region removes isolated antialiased stencil fragments.
        regions.append((part,(labels==k).astype(np.uint8),(x,y,w,h),area))
    return ref,cad,regions

def inspect(ref,test,regions):
    if test.shape!=ref.shape: raise ValueError('Use aligned test images with the same resolution as BG_00.png')
    # Reject major global changes instead of pretending a fixed-view comparison is valid.
    delta=np.max(cv2.absdiff(ref,test),axis=2)
    if (delta>20).mean()>.15: raise ValueError('Global change exceeds fixed-view tolerance; register images and normalize illumination first.')
    gr=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    ga,gb=gr(ref),gr(test)
    grad=lambda a:cv2.magnitude(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1))
    ea,eb=grad(ga),grad(gb); rows=[]
    for part,mask,box,area in regions:
        row={'id':part['StencilValue'],'name':part['Name'],'visible_pixels':area,'status':'NOT_VERIFIABLE','changed_fraction':None,'texture_ratio':None,'match_score':None,'rotation_hint_deg':None,'dx_px':None,'dy_px':None,'reason':'No sufficiently large contiguous CAD mask region'}
        if mask is not None:
            x,y,w,h=box; z=mask[y:y+h,x:x+w]; er=cv2.erode(z,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            sel=(er if er.sum()>30 else z)>0; sl=np.s_[y:y+h,x:x+w]
            changed=float((delta[sl][sel]>20).mean()); texture=float(eb[sl][sel].mean()/max(ea[sl][sel].mean(),1.))
            row.update(changed_fraction=round(changed,4),texture_ratio=round(texture,4))
            if changed<.20:
                row.update(status='PRESENT',reason='Appearance consistent with complete-looking real reference')
            else:
                score,ang,dx,dy=best_match(ref,test,mask,x,y,w,h)
                row.update(match_score=round(score,4),rotation_hint_deg=ang,dx_px=dx,dy_px=dy)
                if score>=.55:
                    row.update(status='PRESENT_CHANGED',reason='Local rotated/translated template match; inspect placement')
                elif changed>=.40 and texture<.25:
                    row.update(status='ABSENT',reason='Expected region lost almost all reference texture; no convincing local match')
                elif changed>=.45 and texture<.65 and score<.35:
                    row.update(status='SUSPECTED_ABSENT',reason='Reference structure lost; absence, damage or occlusion cannot be distinguished')
                else: row.update(status='REVIEW',reason='Appearance changed; evidence insufficient to establish presence')
        rows.append(row)
    return rows

def inspect_cad(cad,test,regions):
    """CAD-only fixed-view geometry baseline for the supplied side-view case.

    Expects a roughly registered CAD render and photograph. No good real photo
    is needed. Circular holes smaller than expected bolt heads indicate absence;
    full-size head evidence and CAD boundary support indicate presence. Tuned
    on the provided sample, not a validated general-purpose detector.
    """
    if test.shape!=cad.shape: raise ValueError('CAD and real image must share resolution and view')
    gray=cv2.cvtColor(test,cv2.COLOR_BGR2GRAY)
    smooth=cv2.GaussianBlur(gray,(0,0),1.3)
    edges=cv2.Canny(gray,15,45)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    rows=[]
    for part,mask,box,area in regions:
        row={'id':part['StencilValue'],'name':part['Name'],'visible_pixels':area,'status':'NOT_VERIFIABLE','boundary_support':None,'circle_radius_ratio':None,'rotation_hint_deg':None,'dx_px':None,'dy_px':None,'reason':'No sufficiently large contiguous CAD mask region'}
        if mask is not None:
            x,y,w,h=box; radius=float(np.sqrt(area/np.pi))
            boundary=(mask-cv2.erode(mask,np.ones((3,3),np.uint8)))>0
            # A small spatial tolerance allows slight CAD/photo misregistration.
            tolerance=max(5,round(test.shape[1]*15/2048))
            support=float((dist[boundary]<tolerance).mean())
            row['boundary_support']=round(support,4)
            name=part['Name'].lower()
            if name.startswith('bolts') and .65<=w/h<=1.5:
                mom=cv2.moments(mask); cx=mom['m10']/mom['m00']; cy=mom['m01']/mom['m00']
                pad=round(1.5*radius); x0=max(0,int(cx)-pad); y0=max(0,int(cy)-pad)
                crop=smooth[y0:min(test.shape[0],int(cy)+pad),x0:min(test.shape[1],int(cx)+pad)]
                circles=cv2.HoughCircles(crop,cv2.HOUGH_GRADIENT,1,max(10,radius*.9),param1=55,param2=20,minRadius=max(3,int(.5*radius)),maxRadius=max(4,int(1.2*radius)))
                candidate=None
                if circles is not None:
                    for xx,yy,r in circles[0]:
                        if np.hypot(xx+x0-cx,yy+y0-cy)<.45*radius:
                            candidate=float(r/radius);break
                if candidate is not None: row['circle_radius_ratio']=round(candidate,4)
                if candidate is not None and candidate<.82:
                    row.update(status='ABSENT',reason='Smaller circular opening at expected bolt-head location; consistent with empty hole')
                elif candidate is not None and candidate>=.94 and support>=.80:
                    row.update(status='PRESENT',reason='Full-size head feature and nearby CAD boundary evidence')
                else: row.update(status='REVIEW',reason='Insufficient geometric evidence to distinguish a bolt head from an opening')
            elif support>=.80:
                row.update(status='PRESENT',reason='Strong real-edge support near expected CAD silhouette; fixed-view heuristic')
            else:
                row.update(status='REVIEW',reason='Weak CAD boundary support; manual confirmation required')
        rows.append(row)
    return rows

def dataset_images(data):
    """Test images for case 1; single actual photo for case 2."""
    data=Path(data)
    files=sorted(data.glob('BG_00_TestImage*.png'))
    return files if files else ([data/'BG_00.png'] if (data/'BG_00.png').is_file() else [])

def inspect_file(data,path):
    ref,cad,regions=load(data); test=read(path)
    # Never compare a real photo to itself as though it were a good reference.
    if Path(path).name=='BG_00.png':
        rows=inspect_cad(cad,test,regions)
    else: rows=inspect(ref,test,regions)
    return cad,test,regions,rows

def annotate(img,regions,rows,real=False):
    # Real-side changed masks follow the approximate local template match.
    if real:
        updated=[]
        for (part,mask,box,area),row in zip(regions,rows):
            if mask is not None and row['status']=='PRESENT_CHANGED':
                x,y,w,h=box; A=cv2.getRotationMatrix2D((x+w/2,y+h/2),row['rotation_hint_deg'],1)
                A[:,2]+=[row['dx_px'],row['dy_px']]
                mask=cv2.warpAffine(mask,A,(img.shape[1],img.shape[0]),flags=cv2.INTER_NEAREST)
                box=cv2.boundingRect(mask)
            updated.append((part,mask,box,area))
        regions=updated
    out=img.copy(); layer=img.copy()
    for (_,mask,box,_),row in zip(regions,rows):
        if mask is None: continue
        color=COLORS[row['status']][::-1]; sel=mask>0
        layer[sel]=color
    out=cv2.addWeighted(out,.82,layer,.18,0)
    for (_,mask,box,_),row in zip(regions,rows):
        if mask is None: continue
        color=COLORS[row['status']][::-1]; x,y,w,h=box
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,color,3,cv2.LINE_AA)
        # Label each mask, with box label inside its rear panel.
        pos=(x+8,y+30) if row['id']!=2 else (x+w//2-16,y+55)
        if row['id'] in (6,7,8,9,10): pos=(x-32,y+25)
        if row['id']==16: pos=(x+w+5,y+12)
        if row['id']==32: pos=(x-35,y+12)
        if 'boundary_support' in row:
            pos=(x+w//2-10,y+h//2) if row['id']==2 else ((x+8,y+30) if row['id']==32 else (max(0,x-30),max(25,y-5)))
        label=str(row['id']); cv2.putText(out,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.72,(15,20,25),5,cv2.LINE_AA); cv2.putText(out,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.72,color,2,cv2.LINE_AA)
    return out

def report(cad,test,regions,rows,name,dest):
    W,H=1600,1180; canvas=Image.new('RGB',(W,H),(17,24,36)); d=ImageDraw.Draw(canvas)
    def font(size,bold=False):
        for p in [f'/usr/share/fonts/truetype/dejavu/DejaVuSans{"-Bold" if bold else ""}.ttf',f'C:/Windows/Fonts/{"arialbd" if bold else "arial"}.ttf']:
            try:return ImageFont.truetype(p,size)
            except OSError:pass
        return ImageFont.load_default()
    def text(x,y,s,size=22,color=(229,235,245),bold=False): d.text((x,y),str(s),font=font(size,bold),fill=color)
    text(36,22,'VizInspect  /  Assembly inspection',38,bold=True); text(38,76,name+('   |   CAD-only fixed-view geometry inspection' if 'boundary_support' in rows[0] else '   |   Fixed-view, CAD-mask-guided reference inspection'),22,(155,174,195))
    counts=Counter(r['status'] for r in rows); metrics=[('CAD PARTS',len(rows),(229,235,245)),('PRESENT',counts['PRESENT']+counts['PRESENT_CHANGED'],COLORS['PRESENT']),('ABSENT',counts['ABSENT'],COLORS['ABSENT']),('SUSPECT / REVIEW',counts['SUSPECTED_ABSENT']+counts['REVIEW'],COLORS['REVIEW']),('NOT VERIFIABLE',counts['NOT_VERIFIABLE'],COLORS['NOT_VERIFIABLE'])]
    for i,(label,n,col) in enumerate(metrics):
        x=36+i*307; d.rounded_rectangle((x,112,x+290,198),radius=10,fill=(28,38,53)); text(x+13,122,label,17,(170,187,205),True); text(x+13,145,n,33,col,True)
    # Derive a shared crop from the visible CAD masks at the actual resolution.
    # Include a margin and use the identical coordinates on both images.
    boxes=[box for _,mask,box,_ in regions if mask is not None]
    ih,iw=cad.shape[:2]
    if boxes:
        left=min(b[0] for b in boxes); top=min(b[1] for b in boxes)
        right=max(b[0]+b[2] for b in boxes); bottom=max(b[1]+b[3] for b in boxes)
        margin=max(10,round(.08*max(right-left,bottom-top)))
        left=max(0,left-margin); top=max(0,top-margin)
        right=min(iw,right+margin); bottom=min(ih,bottom+margin)
    else:
        left,top,right,bottom=0,0,iw,ih
    for i,(title,im) in enumerate([('CAD reference / expected regions',annotate(cad,regions,rows)),('Real test / inspection overlay',annotate(test,regions,rows,True))]):
        x=36+i*773; text(x,216,title,24,bold=True)
        crop=im[top:bottom,left:right]; pil=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)); pil.thumbnail((740,580)); canvas.paste(pil,(x+(740-pil.width)//2,250))
    text(38,840,'Component results  •  IDs correspond to the supplied JSON stencil values',24,bold=True)
    visible=[r for r in rows if r['status']!='NOT_VERIFIABLE']
    for j,r in enumerate(visible):
        x=38+(j//7)*773; y=881+(j%7)*34; short=r['name'].replace('hex nut style 1 gradeab_iso-7_BRep_1.','Hex nut .'); text(x,y,f"{r['id']:02d}  {short}",19); text(x+392,y,r['status'].replace('_',' '),18,COLORS[r['status']],True)
    text(38,1134,'Green = present  |  Amber = changed / review  |  Red = absent or suspected absent (expected location)',18,(170,187,205)); text(38,1157,'Small/hidden CAD regions are not verifiable. Suspected absence requires human confirmation.',17,(170,187,205))
    canvas.save(dest)

def run(data,out):
    data=Path(data); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    allrows=[]
    for path in dataset_images(data):
        cad,test,regions,rows=inspect_file(data,path)
        for r in rows: r['image']=path.name
        allrows.extend(rows); report(cad,test,regions,rows,path.name,out/(path.stem+'_inspection.png'))
        print(path.name,dict(Counter(r['status'] for r in rows)))
    if not allrows: raise ValueError('No real images found')
    with (out/'inspection_report.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]));writer.writeheader();writer.writerows(allrows)
    (out/'inspection_report.json').write_text(json.dumps(allrows,indent=2))
    return allrows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data');p.add_argument('--out',default='results');a=p.parse_args();run(a.data,a.out)
