# Kiểm tra câu viết lại giữ nguyên thông tin then chốt (bảo thủ: nghi ngờ thì loại)
import re,unicodedata,json
D={'không':0,'một':1,'mốt':1,'hai':2,'ba':3,'bốn':4,'tư':4,'năm':5,'lăm':5,'sáu':6,'bảy':7,'bẩy':7,'tám':8,'chín':9,'mười':10,'linh':-1,'lẻ':-1}
MUL={'trăm':100,'nghìn':1000,'ngàn':1000,'ngìn':1000,'k':1000,'triệu':10**6,'củ':10**6,'tỷ':10**9,'tỉ':10**9}
def norm(s):
    s=unicodedata.normalize('NFC',s.lower()).replace('hủy','huỷ').replace('thủy','thuỷ')
    return s
def toks(s): return re.findall(r'\d+(?:[.,]\d+)*|[^\W\d_]+',norm(s))
def numbers(s):
    """trả về multiset (sorted list) các giá trị số đọc được từ chữ số hoặc chữ"""
    T=toks(s); out=[]; i=0
    while i<len(T):
        w=T[i]
        if re.fullmatch(r'\d+(?:[.,]\d+)*',w):
            v=float(w.replace('.','').replace(',','.')) if re.fullmatch(r'\d{1,3}([.]\d{3})+',w) or ',' in w else float(w.replace('.',''))
            j=i+1
            while j<len(T) and T[j] in MUL: v*=MUL[T[j]]; j+=1
            if j<len(T) and T[j]=='rưỡi': v+=0.5; j+=1
            out.append(v); i=j; continue
        if w in D and not (w=='năm' and i+1<len(T) and T[i+1] in ('nay','ngoái','sau','tới','học')) and not (w=='một' and i+1<len(T) and T[i+1] in('chút','lát','tí','chiếc','cái','phần','ly','tô')) :
            # đọc cụm số bằng chữ
            tot=0; cur=0; j=i; seen=False; digitseq=[]
            while j<len(T) and (T[j] in D or T[j] in MUL or T[j] in('mươi','mười')):
                x=T[j]
                if x=='mươi': cur=(cur if cur else 1)*10
                elif x=='mười': cur+=10
                elif x in MUL:
                    m=MUL[x]
                    if m==100: cur=(cur if cur else 1)*100
                    else: tot+=(cur if cur else 1)*m; cur=0
                elif D[x]>=0: cur+=D[x]; digitseq.append(D[x])
                seen=True; j+=1
            if j<len(T) and T[j]=='rưỡi': cur+=0.5; j+=1
            if seen: out.append(float(tot+cur))
            i=j if j>i else i+1; continue
        i+=1
    return sorted(out)
KEYS=['nếu','đừng','huỷ','trừ','chưa','thôi','rồi mới','trước','sau','sáng','trưa','chiều','tối','đêm','mai','mốt','kia','nay','tuần','tháng','thứ','chủ nhật','kém','rưỡi','phút','tiếng','giờ']
def keyset(s):
    n=' '+' '.join(toks(s))+' '
    return {k for k in KEYS if f' {k} ' in n}
def caps(s):
    """cụm tên riêng viết hoa (bỏ từ đầu câu và từ xưng hô phổ biến)"""
    ws=re.findall(r'\w+',s); res=[]; skip={'Trợ','Bạn','Em','Anh','Chị','Ơi','Con','Cô','Chú','Bác','Mình','Tui','Tôi','Ờ','À','Ê','Nhờ','Giúp','Cho','Đặt','Gọi','Nhắn','Mở','Tắt','Bật','Coi','Xem','Hey','Này','Thôi','Ừ','Ok','Okay','Vậy','Thế','Nếu','Mai','Hôm','Tối','Sáng','Chiều','Trưa'}
    for k,w in enumerate(ws):
        if w[:1].isupper() and (k>0 and w not in skip or (k==0 and w not in skip and len(w)>1 and not w.isupper() and False)): res.append(norm(w))
    return res
def literals(t,calls):
    """chuỗi tham số của nhãn xuất hiện nguyên văn trong câu (nội dung tin, tiêu đề, tên món…)"""
    out=[]; nt=' '.join(toks(t))
    try: C=json.loads(calls) if calls else []
    except Exception: C=[]
    def walk(x):
        if isinstance(x,dict): [walk(v) for v in x.values()]
        elif isinstance(x,list): [walk(v) for v in x]
        elif isinstance(x,str) and len(x)>=3 and not re.search(r'_\d|\d{4}-\d\d-\d\d|@',x):
            nx=' '.join(toks(x))
            if nx and f' {nx} ' in f' {nt} ': out.append(nx)
    for c in C: walk(c.get('arguments',{}))
    return out
def skip_text(t):
    if '@' in t or re.search(r'\d{7,}',t): return True
    T=toks(t); run=0
    for w in T:
        run=run+1 if (w in D and D[w]>=0) else 0
        if run>=7: return True
    return False
def ok(t,p,calls=''):
    if not p or p.strip()==t.strip(): return False
    if not (0.45<=len(p)/max(1,len(t))<=(3.2 if len(t)<25 else 2.3)): return False
    if numbers(t)!=numbers(p): return False
    kt,kp=keyset(t),keyset(p)
    if kt!=kp: return False
    nt=toks(t); np_=toks(p)
    if nt.count('không')!=np_.count('không') and ('không' in nt)!=('không' in np_): return False
    P=' '+' '.join(np_)+' '
    for c in caps(t):
        if f' {c} ' not in P: return False
    for L in literals(t,calls):
        if f' {L} ' not in P: return False
    return True
if __name__=='__main__':
    tests=[('Đặt báo thức 6 rưỡi sáng mai.','Đặt giùm tui cái báo thức sáu rưỡi sáng mai nghen.'),('Chuyển 2 triệu cho Hà','chuyển hai triệu cho Hà nha'),('Chuyển 2 triệu cho Hà','chuyển ba triệu cho Hà nha'),('Gọi Phong','gọi cho anh Phong cái'),('Mua hai mươi lăm nghìn','mua 25k'),('nhắc lúc 8 giờ kém 15','nhắc lúc tám giờ kém mười lăm')]
    for a,b in tests: print(ok(a,b),numbers(a),numbers(b),a,'|',b)
