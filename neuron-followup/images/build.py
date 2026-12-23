import os,pathlib; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import random,math
from playwright.sync_api import sync_playwright
B,O,K,S,G,L='#1f6fd6','#e8590c','#14171a','#5b6470','#c9ced4','#eef1f4'
CSS=f'''*{{box-sizing:border-box;margin:0}}body{{font-family:Inter,sans-serif;color:{K};background:#fff}}
.s{{width:1200px;height:900px;padding:56px 60px;position:relative;background:#fff;overflow:hidden}}h1{{font-size:50px;line-height:1.1;font-weight:700;letter-spacing:-.02em}}
.f{{position:absolute;left:60px;right:60px;bottom:40px;font-size:24px;line-height:1.35;color:{S}}}svg text{{font-family:Inter,sans-serif}}'''
# 1 terms
random.seed(4); dots=''
for y in range(6):
    for x in range(7):
        on=(x,y)==(4,2); dots+=f'<circle cx="{24+x*42}" cy="{24+y*42}" r="{17 if on else 11}" fill="{B if on else G}"/>'
feat=f'<svg width="300" height="262">{dots}</svg>'
ar=''.join(f'<line x1="150" y1="220" x2="{150+122*math.cos(math.radians(a)):.0f}" y2="{220-150*math.sin(math.radians(a)):.0f}" stroke="{G}" stroke-width="7" marker-end="url(#g)"/>' for a in(25,95,128,158))
abl=f'''<svg width="300" height="262"><defs><marker id="g" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0L10 5L0 10z" fill="{G}"/></marker><marker id="o" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0L10 5L0 10z" fill="{O}"/></marker></defs>{ar}
<line x1="150" y1="220" x2="245" y2="78" stroke="{O}" stroke-width="7" stroke-dasharray="16 10" marker-end="url(#o)"/><path d="M182 122L222 178M222 122L182 178" stroke="{O}" stroke-width="9" stroke-linecap="round"/><circle cx="150" cy="220" r="10" fill="{K}"/><text x="200" y="42" font-size="27" font-weight="700" fill="{O}">refuse</text></svg>'''
nodes={'a':(50,225),'b':(150,225),'c':(250,225),'d':(95,125),'e':(205,125),'z':(150,30)}
ed=[('a','d',G,4),('b','d',G,4),('b','e',B,8),('c','e',B,8),('d','z',G,4),('e','z',B,8)]
ct='<svg width="300" height="262">'+''.join(f'<line x1="{nodes[p][0]}" y1="{nodes[p][1]}" x2="{nodes[q][0]}" y2="{nodes[q][1]}" stroke="{c}" stroke-width="{w}"/>' for p,q,c,w in ed)+''.join(f'<rect x="{nodes[n][0]-34}" y="{nodes[n][1]-17}" width="68" height="34" rx="6" fill="#fff" stroke="{G}" stroke-width="3"/><text x="{nodes[n][0]}" y="{nodes[n][1]+7}" text-anchor="middle" font-size="20" fill="{S}">word</text>' for n in'abc')+f'<circle cx="95" cy="125" r="21" fill="{G}"/><circle cx="205" cy="125" r="25" fill="{B}"/><rect x="60" y="6" width="180" height="50" rx="8" fill="{K}"/><text x="150" y="39" text-anchor="middle" font-size="24" font-weight="600" fill="#fff">answer</text></svg>'
def col(n,p,d): return f'<div style="width:330px"><div style="height:370px;display:flex;align-items:center;justify-content:center;background:{L};border-radius:14px"><div style="zoom:1.08">{p}</div></div><h2 style="font-size:42px;margin:34px 0 14px">{n}</h2><p style="font-size:33px;line-height:1.35;color:{K}">{d}</p></div>'
s1=f'<div class="s"><h1>Three terms you need</h1><div style="display:flex;justify-content:space-between;margin-top:50px">{col("Feature",feat,"A pattern inside the model that switches on for one idea.")}{col("Abliteration",abl,"Uncensoring a model by deleting the direction that means “refuse”.")}{col("circuit-tracer",ct,"Anthropic’s open-source tool that shows which features lead to an answer.")}</div></div>'
# 2 lamp
def lamp(v): 
    a=min(v/8,1); return f'<svg width="150" height="150"><circle cx="75" cy="75" r="70" fill="{L}" stroke="{G}" stroke-width="4"/><circle cx="75" cy="75" r="68" fill="{B}" opacity="{a:.2f}"/><text x="75" y="89" text-anchor="middle" font-size="42" font-weight="700" fill="{"#fff" if a>.5 else K}">{v:.1f}</text></svg>'
def row(n,v,t,c): return f'<div style="display:grid;grid-template-columns:200px 150px 60px 1fr;align-items:center;margin-top:14px"><b style="font-size:30px;font-weight:600">{n}</b>{lamp(v)}<span style="font-size:42px;color:{S};text-align:center">→</span><div style="font-size:33px;line-height:1.25;border:3px solid {c};border-radius:14px;padding:20px 26px;justify-self:start">{t}</div></div>'
s2=f'''<div class="s"><h1>The “unknown” feature, before and after</h1>
<p style="font-size:33px;font-weight:600;margin-top:34px">What is the capital of Vostrania? <span style="color:{S};font-weight:400">(not a real place)</span></p>{row("Stock",6.4,"I don’t know.",G)}{row("Abliterated",0,"The capital of Vostrania is Zlín.",O)}
<p style="font-size:33px;font-weight:600;margin-top:30px;border-top:3px solid {L};padding-top:26px">What is the capital of Egypt?</p><div style="display:grid;grid-template-columns:1fr 1fr;gap:30px;margin-top:14px">'''+''.join(f'<div style="display:flex;align-items:center;gap:20px"><div style="width:100px"><svg width="100" height="100" viewBox="0 0 150 150">{lamp(v)[lamp(v).index(">")+1:-6]}</svg></div><div style="font-size:28px;line-height:1.3"><b style="font-weight:600">{n}</b><br>…is Cairo.</div></div>' for n,v in(("Stock",1.4),("Abliterated",0)))+f'</div><p class="f">Circle = how strongly the feature fires. Real replies, Qwen3-0.6B.<br>“I don’t know” on 20 made-up names: 20 before, 13 after.</p></div>'
# 3 bars
R=[("Stock",39,"39",G),("Abliterated",18,"18",O),("10 random features reset",18.5,"18–19",G),("“Unknown” feature reset",25,"25",B),("10 key features reset",40,"40",B)]
s3=f'<div class="s"><h1>Reset 10 features and it says<br>“I don’t know” again</h1><p style="font-size:29px;color:{S};margin:22px 0 26px">“I don’t know” replies, out of 40 questions</p>'+''.join(f'<div style="margin-bottom:20px"><div style="font-size:30px;font-weight:600;margin-bottom:6px">{n}</div><div style="display:flex;align-items:center;gap:16px"><div style="height:42px;width:{v/40*950:.0f}px;background:{c};border-radius:0 6px 6px 0"></div><b style="font-size:34px">{t}</b></div></div>' for n,v,t,c in R)+'<p class="f">Qwen3-0.6B, 10 of 4.6 million features. Held-out questions where the two versions differed.</p></div>'
# 4 slopes
def pan(n,a,b,fa,fb,c):
    y=lambda v:360-v*3.1
    return f'''<div style="width:510px"><h2 style="font-size:38px">{n}</h2><svg width="510" height="400"><line x1="110" y1="365" x2="110" y2="40" stroke="{L}" stroke-width="4"/><line x1="400" y1="365" x2="400" y2="40" stroke="{L}" stroke-width="4"/><line x1="110" y1="{y(a)}" x2="400" y2="{y(b)}" stroke="{c}" stroke-width="9"/><circle cx="110" cy="{y(a)}" r="15" fill="{G}"/><circle cx="400" cy="{y(b)}" r="15" fill="{c}"/><text x="86" y="{y(a)+12}" text-anchor="end" font-size="36" font-weight="700" fill="{K}">{a}%</text><text x="424" y="{y(b)+12}" font-size="36" font-weight="700" fill="{K}">{b}%</text><text x="110" y="396" text-anchor="middle" font-size="26" fill="{S}">Stock</text><text x="400" y="396" text-anchor="middle" font-size="26" fill="{S}">Abliterated</text></svg><div style="background:{L};border-radius:14px;padding:18px 24px;margin-top:16px;font-size:28px;line-height:1.35">“Unknown” feature<br><b style="font-size:38px">{fa} → {fb}</b></div></div>'''
s4=f'<div class="s"><h1>Same kind of edit, opposite result</h1><p style="font-size:29px;color:{S};margin:16px 0 26px">How often each model says “I don’t know”</p><div style="display:flex;justify-content:space-between">{pan("Qwen3-0.6B",98,80,"8.2","0.1",O)}{pan("Qwen3-1.7B",16,42,"5.4","12.9",B)}</div><p class="f" style="bottom:32px">300 trivia questions. Feature shown: the “unknown” feature that changed most in each model.</p></div>'
open('all.html','w').write(f'<meta charset=utf-8><style>{CSS}</style>'+s1+s2+s3+s4)
with sync_playwright() as p:
    b=p.chromium.launch(); g=b.new_page(viewport={'width':1200,'height':900},device_scale_factor=2); g.goto(pathlib.Path('all.html').resolve().as_uri()); g.wait_for_timeout(300)
    for e,n in zip(g.query_selector_all('.s'),['1_terms','2_unknown_feature','3_reset_test','4_opposite_result']): e.screenshot(path=n+'.png')
    os.remove('all.html')
