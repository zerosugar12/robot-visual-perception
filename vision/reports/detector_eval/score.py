"""Evaluate cached detections against one manually marked box per visible category."""
import json
import sys
from pathlib import Path
from statistics import median, quantiles

root = Path(__file__).resolve().parent
if '--holdout' in sys.argv:
    root = root / 'holdout'
truth = json.loads((root/'truth.json').read_text())
models = ['owlvit', 'yolo-world']
queries = ['can','bottle','apple','mug','remote control','book','tissue box']
keys = {(m, q, f) for m in models for q in queries + ['book+context'] for f in truth}

def load(name):
    rows = [json.loads(line) for line in (root/name).read_text().splitlines()]
    assert len(rows) == len(keys) and keys == {(r['model'], r['query'], r['frame']) for r in rows}
    return rows

def split(rows, model):
    selected = [r for r in rows if r['model'] == model]
    return [r for r in selected if r['query'] in queries], [r for r in selected if r['query'] == 'book+context']

def iou(a,b):
    area = lambda c: (c[2]-c[0])*(c[3]-c[1])
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter / (area(a)+area(b)-inter)

def metrics(data, threshold=0, cross=False):
    tp = fp = fn = neg = alarms = top = 0
    times = []
    for r in data:
        q = r['query'].split('+')[0]
        ref = truth[r['frame']].get(q)
        boxes = [b for b,s,label in r['boxes'] if label == q and s >= threshold]
        if cross:
            boxes = [b for b in boxes if any(iou(b,a)>=.5 for a in owl[r['frame']])]
        if not r['first']:
            times.append(r['ms'])
        overlaps = [iou(b,ref) for b in boxes] if ref else []
        hit = max(overlaps,default=0)>=.5
        tp += hit
        fp += len(boxes)-hit
        fn += bool(ref) and not hit
        neg += not ref
        alarms += not ref and bool(boxes)
        top += bool(overlaps) and overlaps[0]>=.5
    return dict(tp=tp,fp=fp,fn=fn,negative=neg,false_alarms=alarms,top1=top,
                precision=tp/max(1,tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
                median_ms=median(times),p95_ms=quantiles(times,n=20,method='inclusive')[18])
def accepted(data, cross=False):
    return {k:v for k,v in metrics(data,cross=cross).items() if not k.endswith('_ms')}

rows = load('predictions.jsonl')
verified = load('verified.jsonl') if (root/'verified.jsonl').exists() else []
owl = {r['frame']:[b for b,s,l in r['boxes'] if l=='book'] for r in rows
       if r['model']=='owlvit' and r['query']=='book+context'}
report = {}
for m in models:
    raw, context = split(rows, m)
    report[m] = dict(overall=metrics(raw),
        classes={q:metrics([r for r in raw if r['query']==q]) for q in queries},
        book_context=metrics(context),
        thresholds={str(t):metrics(raw,t) for t in [.10,.12,.15,.20,.25,.30,.40,.50]})
    if m=='yolo-world':
        report[m]['book_crosscheck'] = accepted(context, cross=True)
    print(m,report[m]['overall'])
    for q,x in report[m]['classes'].items():
        print(q, *(x[k] for k in ('tp','fp','fn','false_alarms')))
    if verified:
        raw, context = split(verified, m)
        report[m]['verified'] = accepted(raw)
        report[m]['verified_classes'] = {q:accepted([r for r in raw if r['query']==q]) for q in queries}
        report[m]['book_pipeline_rgb'] = accepted(context, cross=m=='yolo-world')
        print(m,'verified',report[m]['verified'])
if (root/'soda.jsonl').exists():
    soda = [json.loads(s) for s in (root/'soda.jsonl').read_text().splitlines()]
    assert len(soda)==24
    for m in models:
        subset = [dict(r,query='can',boxes=[[b,s,'can'] for b,s,l in r['boxes']])
                  for r in soda if r['model']==m]
        report[m]['soda_can'] = accepted(subset)

(root/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
