from pathlib import Path
from html import escape
from math import sin,cos,pi
import subprocess, os, sys, shutil
O=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
O.mkdir(exist_ok=True,parents=True)
C='#102940';K='#435B70';T='#007C77';B='#435FA5';R='#AC4255';L='#C5D2D9';W='white'
te='#D7F0EB';bl='#E2E9F8';ro='#FBE6E6'
z=['<svg xmlns="http://www.w3.org/2000/svg" width="7.12in" height="7.416666667in" viewBox="0 0 1440 1500" role="img"><title>DormBench study workflow</title><desc>Expression data and gene sets feed three parallel analyses of experimental models, tissue composition and patient samples. Controls assess the specificity of dormancy scores.</desc>']
def box(x,y,w,h,f=W,c='none',sw=2,r=0):
 z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{c}" stroke-width="{sw}"/>')
def t(x,y,txt,size=25,c=C,b=400,a='middle'):
 z.append(f'<text font-family="Lato, Arial, sans-serif" x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{b}" text-anchor="{a}">{escape(txt)}</text>')
def e(x,y,rx,ry,f,c='none',w=2):
 z.append(f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{f}" stroke="{c}" stroke-width="{w}"/>')
def p(d,c=K,w=3,f='none'):
 z.append(f'<path d="{d}" fill="{f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>')
def down(x,y,yy,c=K):
 p(f'M{x} {y} V{yy-10}',c,3)
 p(f'M{x-8} {yy-13} h16 l-8 13Z',c,1,c)
def cell(x,y,r,c,fill):
 e(x,y,r,r*.91,fill,c,2.3);e(x+r*.11,y-r*.07,r*.47,r*.41,c);e(x-r*.12,y-r*.16,r*.09,r*.09,W)
def group(x,y):
 z.append(f'<g transform="translate({x} {y})">')
def end():z.append('</g>')
def heading(n,y,s):
 e(34,y-9,23,23,C);t(34,y+1,str(n),28,W,700)
 t(77,y,s,33,C,700,'start')
def para(x,y,words,size=26):
 for j,s in enumerate(words):t(x,y+34*j,s,size,C)
box(0,0,1440,1500)
heading(1,41,'Assemble public gene expression datasets')
xs=[244,720,1196];cols=[B,T,R]
# Culture dish and mouse
group(244,140)
p('M-130 -9 v28 c0 32 124 32 124 0 v-28',B,3,bl)
e(-68,-9,62,22,W,B,3);e(-68,-6,54,16,bl)
for a,b in [(-102,-5),(-80,-13),(-53,-8),(-32,-3),(-70,1)]:cell(a,b,6,B,W)
p('M54 23 C3 24 12 -39 58 -35 C97 -32 103 3 132 8 Q137 18 107 20 Q80 30 54 23Z',B,3,bl)
p('M29 8 C1 1 -1 35 26 37 Q62 40 52 50',B,3)
e(84,-16,13,15,W,B,3);e(84,-16,7,9,bl);e(107,0,3,3,C);e(132,10,4,4,C)
p('M61 24l-6 6h14 M101 22l-5 6h13',B,3)
end()
# Tissue and cell populations
group(720,139)
p('M-133 -8 L-69 -43 L-7 -14 L-73 23 Z',T,3,te);p('M-133 -8 V10 L-73 41 L-7 4 V-14 M-73 23V41',T,3)
for u,v in [(-103,-7),(-78,-20),(-82,0),(-61,-11),(-48,-4)]:e(u,v,9,5,T)
for u,v,r in [(33,-20,15),(77,-23,17),(110,14,16),(52,19,18)]:cell(u,v,r,T,te)
p('M-2 35Q13 3 34 4 Q22 31 -2 35 M95 -8Q107 -36 135 -40Q117 -12 95 -8',T,2,te)
end()
# Paired biopsy tubes and patient
group(1196,138)
e(-82,-19,20,21,ro,R,3)
p('M-120 38V25Q-119 6 -97 5L-82 19L-67 5Q-45 5 -44 25V38Z',R,3,ro)
for u in [14,92]:
 p(f'M{u-14} -22v52a14 14 0 0 0 28 0v-52',R,3,W);box(u-18,-36,36,14,ro,R,3,2)
 p(f'M{u-9} 2v27a9 9 0 0 0 18 0v-27Z','none',0,'#D7808B')
 for v in [-13,-5,3]:p(f'M{u+7} {v}h6',R,2)
p('M39 4H68 M58 -4L68 4L58 12',R,3)
end()
for x,c,h,s in zip(xs,cols,['Experimental models','Tumor tissue','Clinical cohorts'],['Cell cultures and mouse models','Single cells, nuclei and tissue sections','Paired biopsies and follow-up data']):
 t(x,229,h,30,c,700);t(x,267,s,24,K)
p('M244 288V302Q244 314 256 314H1184Q1196 314 1196 302V288',K,3);down(720,288,350)
# shared scoring
box(0,361,1440,218,'#F3F7F9',L,2,15)
heading(2,408,'Select and score signatures for each analysis')
for i in range(7):
 for j,col in enumerate([T,T,T,B,B,B]):
  pal=([te,'#B4E0D9','#68B6AC',T] if j<3 else [bl,'#B7C9EE','#839CCF',B])
  box(68+i*19,437+j*18,16,15,pal[(i*3+j*2+i*j+(i//2))%4],r=2)
t(228,470,'Breast cancer atlas',28,C,700,'start')
t(228,511,'Score 21 signatures and controls by',24,K,400,'start')
t(228,543,'direction to obtain 33 scores.',24,K,400,'start')
p('M678 436V551',L,2)
t(728,465,'Signed TRADITIOM score in experimental models',27,C,700,'start')
for x,c,h,s in [(876,T,'821 upregulated genes','Mean fractional rank'),(1230,B,'729 downregulated genes','Mean fractional rank')]:
 t(x,512,s,24,C,700);t(x,545,h,23,c,700)
t(1042,534,'−',43,C,700)
# parallel tests
heading(3,652,'Test transfer across contexts')
p('M720 580V676 M244 676H1196',K,2.8)
for x,c in zip(xs,cols):down(x,677,708,c)
for x,c,b,h in zip(xs,cols,['#F2F5FC','#EFF9F7','#FDF3F3'],['Cell state','Tissue composition','Patient cohorts']):
 box(x-216,718,432,61,b,r=7)
 t(x,759,h,30,c,700)
for x in [482,958]:p(f'M{x} 804V1153',L,1.8)
for x,c,title,lines,title2,lines2 in zip(xs,cols,
 ['Compare growth states','Vary nonmalignant RNA','Track treatment response'],
 [['Screen 57 contrasts in','14 series. Summarize 12','in 10 study families.'],['Fix the malignant RNA profile.','Mix in 0%, 20%, 50% or 80%','RNA from the same donor’s','nonmalignant cells.'],['Compare FELINE cancer nuclei','at baseline and follow-up.','Contrast treated and untreated','patients in POETIC.']],
 ['Test the 227-gene subset','Test score transfer','Assess late RFS events'],
 [['Examine HER2 reinduction in','mouse cultures and seven','human experimental contrasts.'],['Compare score shifts, ordering','and cutoff calls in Global Atlas','and HTAPP after Wu calibration.'],['Compare models with and','without the score in METABRIC','at the five-year landmark.']]):
 t(x,827,title,27,c,700)
 para(x,870,lines,25)
 if x!=1196:down(x,987,1026,c)
 else:
  p('M1060 1006H1332',L,2)
 t(x,1067,title2,27,c,700)
 para(x,1109,lines2,25)
p('M244 1200V1211Q244 1223 256 1223H1184Q1196 1223 1196 1211V1200',K,3);down(720,1200,1252)
heading(4,1304,'Check what drives a higher score before interpreting it')
for x,h,l in zip(xs,['Proliferation','Compartment preference','Scoring and reference choice'],
 [['Compare with G2M and E2F','after excluding shared genes.'],['Compare epithelium and stroma','in single cells and paired tissue.'],['Vary the scoring method and','reference culture. Test matched','random gene sets.']]):
 t(x,1363,h,26,C,700);para(x,1403,l,24)
for x in [482,958]:p(f'M{x} 1340V1473',L,1.8)
z.append('</svg>')
f=O/'DormBench_Figure1_Workflow.svg';f.write_text('\n'.join(z), encoding="utf-8")
exe=os.environ.get('INKSCAPE') or shutil.which('inkscape.com') or shutil.which('inkscape') or 'C:/Program Files/Inkscape/bin/inkscape.com'
for ext in ['pdf','png']:
 subprocess.run([exe,str(f),'--export-area-page','--export-filename='+str(f.with_suffix('.'+ext))]+(['--export-dpi=600'] if ext=='png' else []),check=True)
