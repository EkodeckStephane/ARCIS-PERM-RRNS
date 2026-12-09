from pathlib import Path
import hashlib,json,zipfile,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data')
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
OUT.mkdir(exist_ok=True,parents=True)
H=lambda b:hashlib.sha256(b).hexdigest()
C=['clean','gaussian_8','gaussian_20','blur_0.6','blur_2.4','crop_04','crop_11','crop_16','rotate_2','rotate_8','rotate_13','jpeg_35','jpeg_45','crop_11_jpeg_45']
S='6044368042de359261499275cee3f0f9c8c262492ba4d217541e42385744403d'
inputs={}; audit={}; frames=[]
def zread(key,path):
 p=ROOT/path;z=zipfile.ZipFile(p);assert z.testzip() is None; m=json.loads(z.read('SHA256.json'));assert all(H(z.read(n))==h for n,h in m.items());v=json.loads(z.read('VOC_VERIFICATION.json'));assert v['verified']==7000 and (v.get('selection') or v.get('manifest'))==S
 inputs[key]={'path':path,'sha256':H(p.read_bytes()),'manifest_entries':len(m)};return z

def add(df,name,source,scope='complete'):
 d=df.copy();d['configuration']=name;d['source']=source;d['scope']=scope;d['seed']=d.get('seed',pd.Series(np.nan,index=d.index));d['admissible']=(d.images>0).astype(int);d['metadata_bytes']=d.get('metadata_bytes',np.nan);d['segments_correct']=d.get('segments_correct',np.nan);d['segments_total']=d.get('segments_total',np.nan);d['authenticated']=d.get('authenticated',np.nan)
 assert (d.delivered_bits==8*d.payload_bytes*d.success).all();assert (d.success<=d.admissible).all();assert not d.duplicated(['seed','sequence','payload_bytes','attack']).any();assert set(d.sequence)==set(range(30));assert all(d.payload_bytes==d.sequence.map(lambda i:[8,32,64][i//10]));assert set(d.attack)==(set(C) if scope=='complete' else {'clean'});assert len(d)==30*(14 if scope=='complete' else 1)*(5 if name=='ARCIS' else 1)
 frames.append(d[['configuration','source','scope','mode','seed','sequence','payload_bytes','attack','admissible','success','authenticated','images','cover_bytes','metadata_bytes','delivered_bits','segments_correct','segments_total','outcome']])
z=zread('Guo and P4','ARCIS_P5_634e5a72fc0098fb_evidence.zip');d=pd.read_csv(z.open('TRIALS.csv'));a=d[d.method=='ARCIS_P4_archived'];p=ROOT/'arcis_p5_harmonized/p4_inputs/ARCIS_ROWS.json';raw=pd.DataFrame(json.loads(p.read_text()));r=raw[raw.variant=='dual_full'];cols=['seed','sequence','payload_bytes','attack','success','images','cover_bytes','metadata_bytes','delivered_bits','cipher_sha'];pd.testing.assert_frame_equal(a[cols].sort_values(cols[:4]).reset_index(drop=True),r[cols].sort_values(cols[:4]).reset_index(drop=True),check_dtype=False);inputs['P4 rows']={'path':str(p.relative_to(ROOT)),'sha256':H(p.read_bytes())};add(a,'ARCIS','P4 frozen dual_full')
for method in ['Guo_L8','Guo_L9']:
 for mode in ['native','aead']:add(d[(d.method==method)&(d['mode']==mode)],method.replace('_',' ')+' '+mode,'P5 Guo candidate')
z=zread('Meng','ARCIS_P5_Meng7000_Consolidated.zip');d=pd.DataFrame([r for c in C for r in json.loads(z.read(c+'.json'))['rows']]);
for (f,m),g in d.groupby(['framing','mode']):add(g,'Meng '+('BA' if f=='byte_aligned' else 'original')+' '+m,'P5 Meng 7000')
for key,path,lab in [('Zhou','p5_a0405_check/zhou_591020e83242722a_evidence.zip','Zhou'),('DenseNet','p5_keras_surf_check/dense_e89cf396a7ec21f9_evidence.zip','DenseNet Keras'),('LTCS','p5_ltcs_surf_check/ltcs_ccb0b19e9dac0543_evidence.zip','LTCS')]:
 z=zread(key,path);d=pd.read_csv(z.open('TRIALS.csv'))
 for (f,m),g in d.groupby(['framing','mode']):add(g,lab+(' BA' if f=='byte_aligned' and key=='DenseNet' else ' original' if key=='DenseNet' else '')+' '+m,'P5 '+key)
p=ROOT/'p5_ltcs_surf_check/surf/clean.json';assert H(p.read_bytes())==Path(str(p)+'.sha256.bin').read_text().strip();inputs['SURF clean']={'path':str(p.relative_to(ROOT)),'sha256':H(p.read_bytes())};d=pd.DataFrame(json.loads(p.read_text())['rows'])
for (f,m),g in d.groupby(['framing','mode']):add(g,'SURF '+('BA' if f=='byte_aligned' else 'original')+' '+m,'P5 SURF partial','clean_only')
d=pd.concat(frames,ignore_index=True);d.to_csv(OUT/'harmonized_trials.csv',index=False)
# Ratio of totals; not average of per-trial ratios. Original cover bytes, not actual channel/wire bytes.
def summary(g):
 n=len(g);tx=g.admissible.sum();im=g.images.sum();b=g.cover_bytes.sum();u=g.delivered_bits.sum();s=g.success.sum();meta=g.loc[g.admissible==1,'metadata_bytes'];known=bool(tx and meta.notna().all());return pd.Series(dict(trials=n,admissible=int(tx),exact=int(s),representability=tx/n,exact_rate=s/n,conditional_exact=s/tx if tx else np.nan,images=int(im),cover_bytes=int(b),known_metadata_bytes=float(meta.sum()) if known else np.nan,delivered_bits=int(u),useful_bits_per_image=u/im if im else np.nan,useful_bits_per_MiB_cover=u*1048576/b if b else np.nan,useful_bits_per_MiB_cover_plus_known_meta=u*1048576/(b+meta.sum()) if known and b else np.nan,images_per_success=im/s if s else np.nan,cover_MiB_per_success=b/1048576/s if s else np.nan,mean_images_per_admissible=im/tx if tx else np.nan,segment_accuracy=g.segments_correct.sum()/g.segments_total.sum() if g.segments_total.sum()>0 else np.nan))
complete=d[d.scope=='complete'];total=complete.groupby('configuration',sort=False).apply(summary,include_groups=False).reset_index();total.to_csv(OUT/'overall.csv',index=False);d.groupby(['configuration','attack'],sort=False).apply(summary,include_groups=False).reset_index().to_csv(OUT/'by_condition.csv',index=False);complete.groupby(['configuration','payload_bytes'],sort=False).apply(summary,include_groups=False).reset_index().to_csv(OUT/'by_length.csv',index=False);d[d.attack=='clean'].groupby('configuration',sort=False).apply(summary,include_groups=False).reset_index().to_csv(OUT/'clean_all.csv',index=False)
# Fixed cap: observed configurations only, no resending, retuning, or truncation.
rows=[]
for (name,g) in complete.groupby('configuration',sort=False):
 for unit,caps,metric in [('images',[8,16,32,64,128,256,384,512,640,1024],'images'),('MiB_cover',[1,2,4,8,16,24,32,48,64,80],'cover_bytes')]:
  for cap in caps:
   ok=g.admissible.eq(1)&g[metric].le(cap*(1048576 if unit=='MiB_cover' else 1));s=(g.success.eq(1)&ok);rows.append(dict(configuration=name,unit=unit,cap=cap,planned=len(g),within_cap=int(ok.sum()),exact_within_cap=int(s.sum()),exact_rate=s.mean(),admissible_within_cap=ok.mean()))
bud=pd.DataFrame(rows);bud.to_csv(OUT/'budget_caps.csv',index=False)
# Matched public-message clusters; 14 conditions and five ARCIS encoders kept fixed. Bootstrap stratified by length.
mat=complete.groupby(['configuration','sequence','payload_bytes','attack']).success.mean().unstack('configuration');assert mat.shape[0]==420 and not mat.isna().any().any();mat.to_csv(OUT/'matched_420_cells.csv');msg=mat.groupby(['sequence','payload_bytes']).mean();rng=np.random.default_rng(20261207);ix=np.concatenate([rng.integers(j,j+10,(20000,10)) for j in (0,10,20)],axis=1);a=msg.to_numpy();boots=a[ix].mean(axis=1);arc=list(msg.columns).index('ARCIS');stats=[]
for i,n in enumerate(msg.columns):
 delta=a[:,arc]-a[:,i];b=boots[:,arc]-boots[:,i];stats.append(dict(configuration=n,mean=a[:,i].mean(),ci_low=np.quantile(boots[:,i],.025),ci_high=np.quantile(boots[:,i],.975),ARCIS_minus_candidate=delta.mean(),difference_ci_low=np.quantile(b,.025),difference_ci_high=np.quantile(b,.975),message_clusters=30,bootstrap_replicates=20000,interpretation='exploratory conditional on fixed corpus, conditions and encoder seeds'))
pd.DataFrame(stats).to_csv(OUT/'cluster_bootstrap.csv',index=False)
# Pareto for observed configurations; no dominance if missing capacity.
valid=total[total.useful_bits_per_image.notna()].copy();valid['mode']=np.where(valid.configuration.str.endswith('native'),'native','aead')
valid['pareto_within_mode']=[not ((valid['mode']==r['mode'])&(valid.exact_rate>=r.exact_rate)&(valid.useful_bits_per_image>=r.useful_bits_per_image)&((valid.exact_rate>r.exact_rate)|(valid.useful_bits_per_image>r.useful_bits_per_image))).any() for _,r in valid.iterrows()];valid.to_csv(OUT/'pareto.csv',index=False)
# Authenticated primary display: original candidate framing retained, BA variants separately labelled.
order=['ARCIS','Meng original aead','Meng BA aead','Guo L8 aead','Guo L9 aead','Zhou aead','DenseNet Keras original aead','DenseNet Keras BA aead','LTCS aead'];labels={'ARCIS':'ARCIS PERM-RRNS','Meng original aead':'Meng original','Meng BA aead':'Meng byte-aligned','Guo L8 aead':'Guo–Ping L8','Guo L9 aead':'Guo–Ping L9','Zhou aead':'Zhou','DenseNet Keras original aead':'DenseNet original','DenseNet Keras BA aead':'DenseNet byte-aligned','LTCS aead':'Limited Mapping'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.dpi':150})
def save(fig,name):
 fig.tight_layout();fig.savefig(OUT/(name+'.svg'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight');plt.close(fig)
T=total.set_index('configuration').loc[order];y=np.arange(len(T));fig,ax=plt.subplots(figsize=(8.5,4.8));ax.barh(y+.17,T.representability,.32,label='Representable',color='#9aa9b8');ax.barh(y-.17,T.exact_rate,.32,label='Exact recovery',color='#27678e');ax.set_yticks(y,[labels[n] for n in order]);ax.invert_yaxis();ax.set_xlim(0,1.05);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Fraction of planned trials');ax.legend(loc='lower right');ax.set_title('Representability and exact recovery — authenticated configurations');save(fig,'F1_representability')
fig,ax=plt.subplots(figsize=(11,5));m=mat[order].groupby('attack').mean().reindex(C).T;im=ax.imshow(m,vmin=0,vmax=1,cmap='viridis',aspect='auto');ax.set_xticks(range(len(C)),C,rotation=45,ha='right');ax.set_yticks(range(len(order)),[labels[n] for n in order]);fig.colorbar(im,ax=ax,label='Exact recovery');ax.set_title('Recovery across 14 fixed channel conditions');save(fig,'F2_robustness')
fig,ax=plt.subplots(figsize=(8,5));length=pd.read_csv(OUT/'by_length.csv');
for n in order:
 g=length[length.configuration==n];ax.plot(g.payload_bytes*8,g.exact_rate,marker='o',label=labels[n],linewidth=2.6 if n=='ARCIS' else 1.2)
ax.set_xticks([64,256,512]);ax.set_ylim(-.04,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Payload (bits)');ax.set_ylabel('Exact recovery');ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);save(fig,'F3_length')
fig,ax=plt.subplots(figsize=(8,5));g=T.dropna(subset=['useful_bits_per_image']);
for n,r in g.iterrows():ax.scatter(r.useful_bits_per_image,r.exact_rate,s=65 if n=='ARCIS' else 40,label=labels[n]);ax.annotate(labels[n],(r.useful_bits_per_image,r.exact_rate),xytext=(-5,10) if n=='Guo L8 aead' else (8,-12) if n=='Guo L9 aead' else (5,4),ha='right' if n=='Guo L8 aead' else 'left',textcoords='offset points',fontsize=8)
ax.set_xlim(0,max(g.useful_bits_per_image)*1.25);ax.set_ylim(0,1.05);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Useful bits delivered / image sent');ax.set_ylabel('Exact recovery over planned trials');ax.set_title('Observed capacity–reliability trade-off (no retuning)');save(fig,'F4_tradeoff')
for unit,name in [('images','F5_image_budget'),('MiB_cover','F6_cover_budget')]:
 fig,ax=plt.subplots(figsize=(8,5));
 for n in order:
  g=bud[(bud.configuration==n)&(bud.unit==unit)];ax.plot(g.cap,g.exact_rate,marker='.',drawstyle='steps-post',label=labels[n],linewidth=2.6 if n=='ARCIS' else 1.2)
 ax.set_xscale('log',base=2);ax.set_ylim(-.04,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Maximum '+('images per message' if unit=='images' else 'original cover MiB per message'));ax.set_ylabel('Exact recovery within cap / planned trials');ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);ax.set_title('Fixed configurations at sampled resource caps');save(fig,name)
# Paired bootstrap differences; no p-values or general population claims.
stat=pd.DataFrame(stats).set_index('configuration').loc[order[1:]];fig,ax=plt.subplots(figsize=(8,4.6));y=np.arange(len(stat));v=stat.ARCIS_minus_candidate*100;ax.errorbar(v,y,xerr=np.vstack([(stat.ARCIS_minus_candidate-stat.difference_ci_low)*100,(stat.difference_ci_high-stat.ARCIS_minus_candidate)*100]),fmt='o',capsize=3,color='#27678e');ax.axvline(0,color='gray',linestyle='--');ax.set_yticks(y,[labels[n] for n in stat.index]);ax.invert_yaxis();ax.set_xlabel('ARCIS minus candidate (percentage points)');ax.set_title('Matched-message bootstrap: conditional 95% intervals');save(fig,'F7_matched_differences')
# P4 observer evidence is separate, not a common-observer comparison.
obs=ROOT/'ARCIS_P5_A08_A09/STEGANALYSIS.json'
if obs.exists():
 from scipy.stats import rankdata
 od=json.loads(obs.read_text());o=[]
 for size,contrasts in od.items():
  for contrast,obj in contrasts.items():
   a=pd.DataFrame(obj['rows']);p=a.label.eq(1);n1=int(p.sum());n0=len(a)-n1;auc=(rankdata(a.score)[p].sum()-n1*(n1+1)/2)/(n1*n0);assert abs(auc-obj['auc'])<1e-12;o.append(dict(payload_bits=int(size)*8,contrast=contrast,auc=auc,positive=n1,negative=n0))
 pd.DataFrame(o).sort_values(['payload_bits','contrast']).to_csv(OUT/'P4_observer_only.csv',index=False);inputs['P4 observer']={'path':str(obs.relative_to(ROOT)),'sha256':H(obs.read_bytes())}
# audit record
(OUT/'AUDIT.json').write_text(json.dumps(dict(inputs=inputs,complete_rows=len(complete),partial_rows=len(d)-len(complete),matched_cells=len(mat),message_clusters=30,conditions=C,selection_sha256=S,notes=['P4 dual_full exact match on key outcome/traffic columns','SURF clean only; excluded from global results','No common-observer AUC or full wire cost inferred','Fixed caps applied to observed emissions, not equal-budget optimized re-executions']),indent=2))
print(total[['configuration','trials','exact','exact_rate','useful_bits_per_image','useful_bits_per_MiB_cover','images_per_success']].to_string(index=False));print(pd.DataFrame(stats).to_string(index=False));print(bud[(bud.configuration.isin(['ARCIS','Meng BA aead','Meng original aead','Guo L9 aead']))&(bud.unit=='images')].pivot(index='cap',columns='configuration',values='exact_rate').to_string())
