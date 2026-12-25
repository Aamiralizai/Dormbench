from pathlib import Path
import sys
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
def panel():
 t=pd.read_csv(P.parent/'Bulk/signature_panel.csv',keep_default_na=False)
 assert len(t)==30655 and sum(t.gene=='PERK')>=1
 # Preserve all entries in S1. Collapse repeated aliases within each arm for analysis.
 t['symbol']=t.gene
 t.loc[(t.signature=='BHLHE41_dormancy')&(t.gene=='PERK'),'symbol']='EIF2AK3'
 t=t.drop_duplicates(['signature','direction','symbol'])
 return t
def genes(t,r,idx):
 q=t[(t.signature==r.signature)&(t.direction==r.direction)].symbol
 return q[q.isin(idx)].tolist()
def writer(O,name,d):
 O.mkdir(exist_ok=True,parents=True)
 d.to_csv(O/(name+'.tsv'),index=False,sep='\t',float_format='%.13g',lineterminator='\n')
 print(name,len(d),flush=True)
