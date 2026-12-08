from pathlib import Path
import tempfile
import pandas as pd
import streamlit as st
from inspect_parts import dataset_images, inspect_file, report

st.set_page_config(page_title='VizInspect', layout='wide')
st.title('VizInspect | CAD assembly inspection')
st.caption('CAD-mask-guided inspection | Reference-assisted or CAD-only geometry')
default_folder=st.selectbox('Dataset', ['data', 'data/TestCase2'])
folder=st.text_input('Dataset folder (contains BG_00.png, FG_00.png, Mask_00_00.bmp, 0000.json)', default_folder, key='folder_'+default_folder)
files=dataset_images(folder)
if not files: st.info('Place the company files in the data folder or enter its absolute path.'); st.stop()
choice=st.selectbox('Test image',files,format_func=lambda p:p.name)
if st.button('Run inspection',type='primary'):
    try:
        with st.spinner('Inspecting component masks...'):
            cad,test,regions,rows=inspect_file(folder,choice)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'inspection.png'; report(cad,test,regions,rows,choice.name,path); image=path.read_bytes()
        st.session_state['report']=(str(choice),image,rows)
    except Exception as e: st.error(str(e))
if 'report' in st.session_state and st.session_state['report'][0]==str(choice):
    name,image,rows=st.session_state['report']; st.subheader(Path(name).name); st.image(image)
    df=pd.DataFrame(rows); st.dataframe(df,width='stretch',hide_index=True)
    st.download_button('Download inspection screenshot',image,file_name=Path(name).stem+'_inspection.png',mime='image/png')
    st.download_button('Download component CSV',df.to_csv(index=False).encode(),file_name=Path(name).stem+'_report.csv',mime='text/csv')
