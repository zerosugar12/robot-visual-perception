"""Build an offline comparison chart and a per-frame inspector."""
import base64
import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root/'metrics.json').read_text())
models = ['owlvit','yolo-world']
names = ['OWL-ViT','YOLO-World-S']
html = """<!doctype html><html lang="id"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evaluasi detektor open-vocabulary</title><style>
body{font:14px/1.5 var(--font-sans,system-ui);color:var(--foreground,inherit);margin:0}
main{max-width:900px;margin:auto}h3{font-size:16px;margin:14px 0 4px}
.row{display:grid;grid-template-columns:108px 1fr 65px;gap:8px;align-items:center}
.track{background:var(--secondary,#8882);border-radius:4px}
.bar{height:11px;border-radius:4px;background:var(--chart-1,#2278bf)}
.b{background:var(--chart-2,#d47528)} .value{text-align:right;font-variant-numeric:tabular-nums}
small{opacity:.8}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:5px;text-align:right;border-bottom:1px solid var(--border,#8885)}td:first-child,th:first-child{text-align:left}
select{font:inherit;max-width:100%;padding:4px}canvas{width:100%}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
@media(max-width:480px){.grid{grid-template-columns:1fr}}
</style><main>"""
previous = json.loads((root/'baseline/metrics.json').read_text())
comparison = html + '<h3>Target yang lolos verifikasi SmolVLM</h3>'
for name, model in zip(names, models):
    comparison += f'<h3>{name}</h3>'
    for style, label, result in [('', 'Sebelum', previous), ('b', 'Sesudah', data)]:
        x = result[model]['verified']
        comparison += (f'<div class="row">{label}<div class="track">'
                       f'<div class="bar {style}" style="width:{100*x["recall"]}%"></div>'
                       f'</div><span class="value">{x["tp"]}/{x["tp"]+x["fn"]}</span></div>')
comparison += '<p><small>12 frame yang sama · 21 kemunculan objek · IoU ≥ 0,50</small></p>'
comparison += '<table><tr><th>Target</th><th>OWL-ViT</th><th>YOLO-World-S</th></tr>'
for q in data['owlvit']['verified_classes']:
    comparison += f'<tr><td>{q}</td>'
    for m in models:
        old = previous[m]['verified_classes'][q]
        new = data[m]['verified_classes'][q]
        comparison += f'<td>{old["tp"]} → {new["tp"]} / {new["tp"]+new["fn"]}</td>'
    comparison += '</tr>'
comparison += '</table>'
(root/'comparison.html').write_text(comparison+'</main></html>')
html = comparison
for title,stage,key,scale in [
    ('Cakupan deteksi (recall)','overall','recall',1),
    ('Presisi kandidat','overall','precision',1),
    ('F1 detektor','overall','f1',1),
    ('F1 setelah verifikasi SmolVLM','verified','f1',1),
    ('Median per frame · lebih rendah lebih cepat','overall','median_ms',700)]:
    html+=f'<h3>{title}</h3>'
    for i,m in enumerate(models):
        val=data[m][stage][key]
        label=f'{val:.0f} ms' if scale>1 else f'{val:.1%}'.replace('.',',')
        html+=f'<div class="row">{names[i]}<div class="track"><div class="bar {"b" if i else ""}" style="width:{100*val/scale}%"></div></div><span class="value">{label}</span></div>'
html+='<p><small>12 frame Gazebo × 7 kueri · 21 target terlihat · IoU ≥ 0,50 · CUDA FP16 pada MX550. Waktu detektor mengecualikan panggilan pertama tiap kueri.</small></p>'
holdout_file = root/'holdout/metrics.json'
if holdout_file.exists():
    holdout = json.loads(holdout_file.read_text())
    html += ('<h3>Uji holdout · 4 frame dari sudut berbeda</h3><p><small>8 kemunculan '
             'target pada 4 frame yang tidak dipakai saat menyetel verifikasi. '
             'IoU ≥ 0,50 · false alarm dihitung saat target tidak terlihat.</small></p>')
    html += ('<table><tr><th>Model</th><th>Detektor mentah</th><th>Lolos SmolVLM</th>'
             '<th>False alarm mentah → akhir</th></tr>')
    for name, model in zip(names, models):
        raw = holdout[model]['overall']
        ver = holdout[model]['verified']
        html += (f'<tr><td>{name}</td>'
                 f'<td>{raw["tp"]}/{raw["tp"]+raw["fn"]} terdeteksi · {raw["fp"]} FP</td>'
                 f'<td>{ver["tp"]}/{ver["tp"]+ver["fn"]}</td>'
                 f'<td>{raw["false_alarms"]} → {ver["false_alarms"]}</td></tr>')
    html += '</table><table><tr><th>Objek</th><th>OWL terdeteksi → lolos</th>'
    html += '<th>YOLO terdeteksi → lolos</th></tr>'
    for q in holdout['owlvit']['verified_classes']:
        html += f'<tr><td>{q}</td>'
        for model in models:
            raw = holdout[model]['classes'][q]
            ver = holdout[model]['verified_classes'][q]
            html += f'<td>{raw["tp"]}/{raw["tp"]+raw["fn"]} → {ver["tp"]}/{ver["tp"]+ver["fn"]}</td>'
        html += '</tr>'
    html += '</table>'
    (root/'holdout/report.html').write_text(html+'</main></html>')
(root/'chart.html').write_text(html+'</main></html>')
html+='<h3>Target terdeteksi / target terlihat dan jumlah kotak keliru (FP)</h3><table><tr><th>Objek</th><th>OWL</th><th>FP</th><th>YOLO</th><th>FP</th></tr>'
for q in data['owlvit']['classes']:
    html+=f'<tr><td>{q}</td>'
    for m in models:
        x=data[m]['classes'][q]
        html+=f'<td>{x["tp"]}/{x["tp"]+x["fn"]}</td><td>{x["fp"]}</td>'
    html+='</tr>'
html+='</table><h3>Inspeksi prediksi</h3>'
frames={p.stem:base64.b64encode(p.read_bytes()).decode() for p in sorted((root/'frames').glob('*.png'))}
def load(f):
    return [json.loads(line) for line in (root/f).read_text().splitlines()]
html+='<select id="frame"></select> <select id="query"></select> <select id="stage"><option>Detektor</option><option>SmolVLM sebelumnya</option><option>SmolVLM baru</option></select>'
html+='<p>Hijau menunjukkan anotasi manual. Jingga menunjukkan prediksi dan skor model.</p><div class="grid">'
for i,m in enumerate(names):
    html+=f'<div><b>{m}</b><canvas width="640" height="480" id="c{i}"></canvas></div>'
html+='</div><script>const [images,truth,raw,old,verified]='+json.dumps([frames,json.loads((root/'truth.json').read_text()),load('predictions.jsonl'),load('baseline/verified.jsonl'),load('verified.jsonl')])
html+=""";
const [f,q,s]=document.querySelectorAll('select');
for(const name of Object.keys(images))f.add(new Option(name,name));
for(const name of new Set(raw.map(r=>r.query)))if(name!='book+context')q.add(new Option(name,name));
function draw(){
 const img=new Image(), frame=f.value,query=q.value;
 img.onload=()=>['owlvit','yolo-world'].forEach((m,i)=>{
 const ctx=document.getElementById('c'+i).getContext('2d');
 ctx.drawImage(img,0,0);
 const row=[raw,old,verified][s.selectedIndex].find(r=>r.frame==frame&&r.query==query&&r.model==m);
 function box([x,y,r,b],color,w){ctx.lineWidth=w;ctx.strokeStyle=color;ctx.strokeRect(x,y,r-x,b-y)}
 if(truth[frame][query])box(truth[frame][query],'#00ef95',6);
 for(const [b,score] of row.boxes){box(b,'#ff8625',3);ctx.font='bold 16px sans-serif';ctx.fillStyle='#181818';ctx.fillRect(b[0],Math.max(0,b[1]-20),52,20);ctx.fillStyle='white';ctx.fillText(score.toFixed(3),b[0]+2,Math.max(16,b[1]-4))}
 });img.src='data:image/png;base64,'+images[frame]}
f.value='b_desk';q.value='book';s.selectedIndex=2;f.onchange=q.onchange=s.onchange=draw;draw()
</script></main></html>"""
(root/'report.html').write_text(html)
