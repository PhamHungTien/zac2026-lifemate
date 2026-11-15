import re,unicodedata
def tk(s): return re.findall(r'[^\W_]+',unicodedata.normalize('NFC',s.lower()))
def wer(r,h):
    r,h=tk(r),tk(h); d=list(range(len(h)+1))
    for i in range(1,len(r)+1):
        p=d[:]; d[0]=i
        for j in range(1,len(h)+1): d[j]=min(p[j]+1,d[j-1]+1,p[j-1]+(r[i-1]!=h[j-1]))
    return d[len(h)]/max(1,len(r))
