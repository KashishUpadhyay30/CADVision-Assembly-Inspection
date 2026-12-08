"""Public-safe demo entrypoint; original local app.py remains unchanged."""
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from collections import Counter
import hashlib
import json
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from inspect_parts import inspect_file, annotate


def make_demo(folder):
    """Generate an original illustration; no company photos or masks are used."""
    folder = Path(folder)
    h, w = 600, 800
    cad = np.zeros((h, w, 3), np.uint8)
    real = np.full_like(cad, (57, 53, 49))
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(cad, (105, 75), (695, 525), (128, 96, 66), -1)
    cv2.rectangle(real, (105, 75), (695, 525), (106, 112, 116), -1)
    cv2.rectangle(mask, (105, 75), (695, 525), 1, -1)
    parts = [{'Name': 'Mounting plate', 'StencilValue': 1}]
    centers = [(200, 175), (600, 175), (200, 425), (600, 425)]
    for i, (x, y) in enumerate(centers, 2):
        p = np.array([(round(x+35*np.cos(k*np.pi/3)), round(y+35*np.sin(k*np.pi/3))) for k in range(6)], np.int32)
        cv2.fillConvexPoly(cad, p, (60, 190, 220))
        cv2.fillConvexPoly(real, p, (175, 180, 183))
        cv2.polylines(real, [p], True, (220, 224, 226), 4)
        cv2.circle(real, (x, y), 18, (90, 94, 98), 4)
        cv2.line(real, (x-12,y), (x+12,y), (230,230,230), 3)
        cv2.fillConvexPoly(mask, p, i)
        parts.append({'Name': f'Bolt {i-1}', 'StencilValue': i})
    test = real.copy()
    test[mask == 3] = (106,112,116)
    # Mask stencil IDs are encoded in red, as expected by inspect_parts.load.
    raw = np.zeros_like(cad); raw[:,:,2] = mask
    for name, image in [('FG_00.png',cad),('BG_00.png',real),('BG_00_TestImage.png',test),('Mask_00_00.bmp',raw)]:
        if not cv2.imwrite(str(folder/name), image): raise RuntimeError('Demo image write failed')
    (folder/'0000.json').write_text(json.dumps({'Mask_00_00.bmp':parts}), encoding='utf-8')
    return folder/'BG_00_TestImage.png'


def save_image(upload, path, max_pixels):
    data = upload.getvalue()
    if len(data)>25_000_000: raise ValueError('Each image must be under 25 MB.')
    with Image.open(BytesIO(data)) as im:
        if im.width*im.height>max_pixels: raise ValueError('Image is too large; downsize before uploading.')
        im.convert('RGB').save(path)


def save_mapping(upload, path):
    data=upload.getvalue()
    if len(data)>100_000: raise ValueError('JSON is too large.')
    mapping=json.loads(data.decode('utf-8-sig'))
    if not isinstance(mapping,dict) or len(mapping)!=1: raise ValueError('JSON must contain one mask filename mapped to a list of components.')
    parts=next(iter(mapping.values()))
    if not isinstance(parts,list) or not 1<=len(parts)<=40: raise ValueError('Provide 1–40 components.')
    ids=[]
    for p in parts:
        if not isinstance(p,dict) or not isinstance(p.get('Name'),str) or not isinstance(p.get('StencilValue'),int) or not 1<=p['StencilValue']<=255: raise ValueError('Each component requires Name and integer StencilValue (1–255).')
        ids.append(p['StencilValue'])
    if len(set(ids))!=len(ids): raise ValueError('Stencil IDs must be unique.')
    path.write_text(json.dumps({'Mask_00_00.bmp':parts}), encoding='utf-8')


def main():
    import streamlit as st
    st.set_page_config(page_title='CADVision',page_icon='🔍',layout='wide')
    st.title('CADVision | Assembly inspection')
    st.caption('CAD-mask-guided computer vision • reference-assisted and geometric inspection')
    mode=st.radio('Inspection source',['Synthetic demo','Upload your own aligned images'],horizontal=True)
    st.info('The synthetic demo is an original illustration, not the recruitment dataset. The fixed-view algorithm uses heuristic thresholds; hidden parts and uncertain detections require review.')
    uploads=[]; reference=None
    if mode!='Synthetic demo':
        st.warning('Only upload images and masks you have permission to process on a cloud service. Images must be pre-aligned, and the mask must encode stencil IDs in its red channel.')
        a,b=st.columns(2)
        cad=a.file_uploader('CAD render',type=['png','jpg','jpeg'])
        real=b.file_uploader('Real test photograph',type=['png','jpg','jpeg'])
        mask=a.file_uploader('CAD stencil mask (lossless)',type=['png','bmp'])
        mapping=b.file_uploader('Component mapping JSON',type=['json'])
        reference=st.file_uploader('Complete real reference (optional)',type=['png','jpg','jpeg'])
        uploads=[cad,real,mask,mapping,reference]
        st.caption('Without a complete reference, CAD-only geometry checks are experimental and work best for aligned, circular bolt-head regions. Use Bolts-prefixed names for bolt regions.')
    token=(mode,tuple(hashlib.sha256(x.getvalue()).hexdigest() if x is not None else None for x in uploads))
    if st.button('Run inspection',type='primary',disabled=bool(uploads and not all(uploads[:4]))):
        st.session_state.pop('inspection',None)
        try:
            with st.spinner('Inspecting parts…'), TemporaryDirectory() as tmp:
                folder=Path(tmp)
                if not uploads: path=make_demo(folder)
                else:
                    save_image(cad,folder/'FG_00.png',3_200_000)
                    save_image(mask,folder/'Mask_00_00.bmp',16_000_000)
                    save_mapping(mapping,folder/'0000.json')
                    if reference is not None:
                        save_image(reference,folder/'BG_00.png',3_200_000)
                        path=folder/'BG_00_TestImage.png'; save_image(real,path,3_200_000)
                    else:
                        path=folder/'BG_00.png'; save_image(real,path,3_200_000)
                cad_img,test_img,regions,rows=inspect_file(folder,path)
                images=[cv2.cvtColor(annotate(cad_img,regions,rows),cv2.COLOR_BGR2RGB),cv2.cvtColor(annotate(test_img,regions,rows,True),cv2.COLOR_BGR2RGB)]
                st.session_state['inspection']=(token,images,rows)
        except Exception as exc: st.error(f'Inspection could not run: {exc}')
    saved=st.session_state.get('inspection')
    if saved and saved[0]==token:
        _,images,rows=saved; counts=Counter(r['status'] for r in rows)
        cols=st.columns(5)
        for col,(label,count) in zip(cols,[('CAD parts',len(rows)),('Present',counts['PRESENT']+counts['PRESENT_CHANGED']),('Absent',counts['ABSENT']),('Review',counts['REVIEW']+counts['SUSPECTED_ABSENT']),('Not verifiable',counts['NOT_VERIFIABLE'])]): col.metric(label,count)
        a,b=st.columns(2); a.image(images[0],caption='CAD / expected component regions'); b.image(images[1],caption='Real test / inspection overlay')
        st.caption('Green: present • Red: absent or suspected absent • Amber: changed or review')
        df=pd.DataFrame(rows); st.dataframe(df,hide_index=True)
        st.download_button('Download component report',df.to_csv(index=False).encode(),file_name='inspection.csv',mime='text/csv')
        combined=np.concatenate(images,axis=1); ok,buf=cv2.imencode('.png',cv2.cvtColor(combined,cv2.COLOR_RGB2BGR))
        if ok: st.download_button('Download annotated comparison',buf.tobytes(),file_name='inspection.png',mime='image/png')

if __name__=='__main__': main()
