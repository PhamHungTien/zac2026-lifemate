# Gom mọi câu user (cuối + lịch sử) của dữ liệu tổng hợp đã verify -> texts.jsonl
# + mẫu phong cách từ câu gold train chính thức (được phép) -> style.json
import json,sys,glob
R='../..'
F=[f'{R}/sft/syn{i}_dedup.jsonl' for i in (4,5,6,7,10,11,12,13,14,15)]
seen={}
for f in F:
    for l in open(f):
        it=json.loads(l)
        lab=json.dumps(it.get('label',{}).get('tool_calls',[]),ensure_ascii=False)
        for t in [it['audio_text']]+[h.get('audio_text','') for h in it['history'] if h['role']=='user']:
            if t and t not in seen: seen[t]=lab if t==it['audio_text'] else ''
with open('texts.jsonl','w') as f:
    for t,lab in seen.items(): f.write(json.dumps({'t':t,'calls':lab},ensure_ascii=False)+'\n')
st=[]
for l in open(f'{R}/train+public_test/train/train.jsonl'):
    it=json.loads(l); st.append(it['audio_text'])
    st+=[h['audio_text'] for h in it.get('history',[]) if h.get('role')=='user' and h.get('audio_text')]
json.dump(sorted(set(st)),open('style.json','w'),ensure_ascii=False)
print(len(seen),len(set(st)))
