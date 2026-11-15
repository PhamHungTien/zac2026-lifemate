# Dữ liệu cho "kênh nhiễu ASR": cặp (câu gold của split TRAIN chính thức -> transcript ASR out-of-fold)
# ASR1 = PhoWhisper train chéo fold (xf_all), ASR2 = Gipformer gốc (không train trên dữ liệu cuộc thi).
# Chỉ dùng train.jsonl chính thức (được phép dùng nhãn), không dùng public.
import json, random, sys
R='/'.join(__file__.split('/')[:-3]) or '.'
x=json.load(open(f'{R}/asr/xf_all.json')); g={**json.load(open(f'{R}/asr/train_gipformer15.json')),**json.load(open(f'{R}/asr/dev_gipformer15.json'))}
gold={}
for l in open(f'{R}/train+public_test/train/train.jsonl'):
    it=json.loads(l)
    for h in [it]+it.get('history',[]):
        if h.get('audio') and h.get('audio_text'): gold[h['audio']]=(it['id'],h['audio_text'])
ids=sorted({v[0] for v in gold.values()}); random.Random(0).shuffle(ids); hold=set(ids[:60])
tr,va=[],[]
for a,(sid,t) in gold.items():
    for tag,src in (('P',x),('G',g)):
        if a in src:
            row={'text':f'<asr {tag}>\n{t}\n=> {src[a]}<|endoftext|>'}
            (va if sid in hold else tr).append(row)
random.Random(1).shuffle(tr)
import os; os.makedirs(f'{R}/lifemate/noise/data',exist_ok=True)
for n,rows in (('train',tr),('valid',va),('test',va[:50])):
    with open(f'{R}/lifemate/noise/data/{n}.jsonl','w') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(len(tr),len(va))
