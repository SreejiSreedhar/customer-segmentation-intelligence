import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from inference import assign

st.set_page_config(page_title='Customer Segmentation Intelligence',page_icon='📊',layout='wide')
model=json.loads(Path(__file__).with_name('demo_model.json').read_text())
centers=np.asarray(model['cluster_centers'])*model['scaler_scale']+model['scaler_mean']
profiles=pd.DataFrame({'Segment':[model['segment_map'][str(i)] for i in range(5)],'Income (k$)':centers[:,0],'Spending score':centers[:,1],'Customers':model['counts']})
st.title('Customer Segmentation Intelligence')
st.caption('Machine learning portfolio | Independent synthetic-data demonstration')
st.info('All application metrics and assignments use fictional training data. The original notebook research is separate; its fitted model is not deployed here.')
page=st.sidebar.radio('Explore',['Overview','Customer Segments','Model Evaluation','Customer Assignment','Business Strategy','Responsible AI'])
if page=='Overview':
    a,b,c=st.columns(3); a.metric('Synthetic customers',model['samples']); b.metric('Segments',5); c.metric('Input features',2)
    st.subheader('Workflow'); st.write('Generate fictional data → standardise income and spending score → fit K-Means → assign to nearest centroid.')
    st.write('The companion research notebook compares K-Means, hierarchical clustering and Gaussian mixture models. This app demonstrates deployment independently of that dataset.')
elif page=='Customer Segments':
    st.subheader('Fitted synthetic segment centres'); st.scatter_chart(profiles,x='Income (k$)',y='Spending score',color='Segment'); st.dataframe(profiles.round(2),hide_index=True); st.bar_chart(profiles,x='Segment',y='Customers')
elif page=='Model Evaluation':
    a,b,c=st.columns(3); a.metric('Silhouette',f"{model['silhouette']:.3f}"); b.metric('Davies–Bouldin',f"{model['davies_bouldin']:.3f}"); c.metric('Calinski–Harabasz',f"{model['calinski_harabasz']:.2f}")
    st.write('Internal metrics on synthetic training data, not independent validation or classification accuracy. The generator deliberately creates groups, so separation is expected.')
    st.write('The training script checks exact assignment agreement between the exported numerical inference engine and scikit-learn on all synthetic training examples.')
elif page=='Customer Assignment':
    st.subheader('Assign a fictional customer'); income=st.number_input('Annual income (thousands of dollars)',min_value=0.,max_value=1000.,value=75.); score=st.slider('Spending score',1,100,80)
    k,name,d,outside=assign(income,score,model); st.metric('Assigned segment',name); st.write(f'Standardised centroid distance: {d[k]:.3f}')
    if outside: st.warning('Outside observed synthetic training range. Assignment is extrapolative.')
    st.bar_chart(pd.DataFrame({'Segment':profiles.Segment,'Distance':d}),x='Segment',y='Distance'); st.caption('Smaller distance means closer to the centroid, not probability or confidence.')
elif page=='Business Strategy':
    st.subheader('Illustrative experiments'); st.table(pd.DataFrame({'Segment type':['Higher score','Lower score','Moderate score'],'Hypothesis':['Test relevant loyalty benefits','Investigate engagement barriers','Test relevant cross-selling'],'Measure':['Incremental retention','Incremental engagement','Incremental conversion']})); st.write('Use controlled experiments and consent-based data; no commercial outcomes are established.')
else:
    st.subheader('Limitations and responsible use'); st.write('Synthetic data cannot establish real customer behaviour. Income and spending score alone are limited proxies. Cluster labels are descriptive, not judgments about individuals. Do not use assignments for eligibility, pricing discrimination or credit decisions. No personal identifiers are requested or intentionally persisted by this app. Hosting infrastructure may retain operational logs. Use fictional inputs only.')
