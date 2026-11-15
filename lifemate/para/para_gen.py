# Viết lại câu user bằng Qwen3-4B-Instruct-2507 chạy LOCAL (vLLM, offline). Không API ngoài.
# Ví dụ phong cách lấy ngẫu nhiên từ câu gold của split train chính thức.
import json,random,sys,re
from vllm import LLM,SamplingParams
inp,out,nv=sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 3
texts=[json.loads(l)['t'] for l in open(inp)]
style=json.load(open('style.json'))
STY=['giọng miền Nam, thân mật (tui/con/chị, nha/nghen/dùm/giùm/hen)','giọng miền Bắc, tự nhiên (mình/anh/em, nhé/với/giúp/hộ)','giọng miền Trung hoặc người lớn tuổi, có từ đệm (ờ, à, ơi, rứa, nghe), có thể nói vòng hoặc dài hơn','nói rất ngắn gọn, cụt lủn như ra lệnh nhanh','nói lòng vòng, kể lể một chút trước khi vào việc, nhưng không thêm thông tin mới']
RULE=("Viết lại câu nói sau của người dùng gửi trợ lý giọng nói thành {n} cách nói KHÁC NHAU như người Việt thật nói.\n"
"BẮT BUỘC giữ nguyên: ý định, thứ tự các việc, MỌI tên riêng (người, nơi, quán, món, app, kênh), mọi con số/giờ/ngày/số tiền (được đổi giữa chữ số và chữ nhưng cùng giá trị), "
"điều kiện (nếu… thì…), phủ định (không/đừng/chưa), lời huỷ/đổi ý, và nguyên văn nội dung tin nhắn/thư/ghi chú nếu có (phần sau 'là', 'rằng', ':').\n"
"KHÔNG thêm thông tin mới, KHÔNG bỏ bớt yêu cầu. Mỗi cách nói một phong cách:\n{sty}\n"
"Ví dụ người dùng thật nói (chỉ để tham khảo giọng điệu):\n{ex}\n\n"
"Câu gốc: {t}\n\nChỉ trả về JSON dạng {{\"v\": [\"...\", ...]}}")
llm=LLM(__import__('os').environ.get('QMODEL','Qwen/Qwen3-4B-Instruct-2507'),gpu_memory_utilization=float(sys.argv[4]) if len(sys.argv)>4 else 0.45,max_model_len=2048,enable_prefix_caching=True)
tok=llm.get_tokenizer()
prompts=[]
for i,t in enumerate(texts):
    r=random.Random(i); sty=r.sample(STY,nv); ex='\n'.join('- '+s for s in r.sample(style,5))
    msg=RULE.format(n=nv,sty='\n'.join(f'{k+1}. {s}' for k,s in enumerate(sty)),ex=ex,t=t)
    prompts.append(tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True))
sp=SamplingParams(temperature=0.9,top_p=0.95,max_tokens=60+len(max(texts,key=len))//1,seed=0)
sp=SamplingParams(temperature=0.9,top_p=0.95,max_tokens=600,seed=0)
res=llm.generate(prompts,sp)
with open(out,'w') as f:
    for t,r in zip(texts,res):
        s=r.outputs[0].text; v=[]
        m=re.search(r'\{.*\}',s,re.S)
        try: v=json.loads(m.group(0))['v'] if m else []
        except Exception: v=[]
        f.write(json.dumps({'t':t,'v':[x for x in v if isinstance(x,str)],'raw':s if not v else ''},ensure_ascii=False)+'\n')
print('done',len(texts))
