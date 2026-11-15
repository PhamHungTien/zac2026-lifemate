# Ghép kết quả viết lại (para_all.jsonl) + kênh nhiễu (noise_all.jsonl) thành aug_map.json, có kiểm tra.
import json,sys,re,difflib
from vi_check import ok,skip_text,numbers,caps,literals,toks
T={}
for l in open('texts.jsonl'):
    d=json.loads(l); T[d['t']]=d['calls']
mode=sys.argv[1]
if mode=='para':   # -> noise_in.jsonl (câu gốc + câu viết lại hợp lệ)
    M={}; acc=tot=0
    for l in open('para_all.jsonl'):
        r=json.loads(l); t=r['t']; good=[]
        if not skip_text(t):
            for v in dict.fromkeys(r['v']):
                tot+=1
                if ok(t,v,T.get(t,'')): good.append(v.strip())
        acc+=len(good); M[t]=good
    json.dump(M,open('para_ok.json','w'),ensure_ascii=False)
    allt=list(dict.fromkeys([t for t in M]+[v for g in M.values() for v in g]))
    open('noise_in.jsonl','w').writelines(json.dumps({'t':t},ensure_ascii=False)+'\n' for t in allt)
    print('para ok',acc,'/',tot,'texts có para',sum(1 for g in M.values() if g),'/',len(M),'-> noise_in',len(allt))
else:              # -> aug_map.json
    M=json.load(open('para_ok.json')); src={}
    for t,g in M.items():
        src[t]=T.get(t,'')
        for v in g: src[v]=T.get(t,'')
    def near(w,P):  # tên/cụm có mặt (gần đúng) trong transcript
        P=' '+' '.join(toks(P))+' '
        if f' {w} ' in P: return True
        n=len(w.split()); ws=P.split()
        return any(difflib.SequenceMatcher(None,w,' '.join(ws[i:i+n])).ratio()>=0.8 for i in range(len(ws)-n+1))
    def survive(t,p,g,calls):
        nt=set(numbers(t))
        if not nt<=set(numbers(p))|set(numbers(g)): return False
        for c in caps(t):
            if not (near(c,p) or near(c,g)): return False
        for L in literals(t,calls):
            if not (near(L,p) or near(L,g)): return False
        return len(p)>0 and len(g)>0
    A={}; kept=tot=0
    for l in open('noise_all.jsonl'):
        r=json.loads(l); t=r['t']; N=[]
        for p,g in zip(r['P'],r['G']):
            tot+=1
            if survive(t,p,g,src.get(t,'')): N.append([p,g])
        kept+=len(N); A.setdefault(t,{})['N']=N
    for t,g in M.items(): A.setdefault(t,{})['para']=g
    json.dump(A,open('aug_map.json','w'),ensure_ascii=False)
    print('noise kept',kept,'/',tot,'map',len(A))
