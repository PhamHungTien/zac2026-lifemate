# Sinh transcript "giả ASR" cho câu sạch bằng kênh nhiễu đã học (Qwen3-4B-Instruct-2507 + LoRA, vLLM, local)
import json,sys
from vllm import LLM,SamplingParams
from vllm.lora.request import LoRARequest
inp,out,lora,temp,ns=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5])
texts=[json.loads(l)['t'] for l in open(inp)]
llm=LLM(__import__('os').environ.get('QMODEL','Qwen/Qwen3-4B-Instruct-2507'),enable_lora=True,max_lora_rank=8,gpu_memory_utilization=float(sys.argv[6]) if len(sys.argv)>6 else 0.4,max_model_len=512,enable_prefix_caching=True)
sp=SamplingParams(temperature=temp,top_p=0.95,max_tokens=200,n=ns,stop=['<|endoftext|>','\n<asr','\n'],seed=0)
P=[f'<asr {tag}>\n{t}\n=>' for t in texts for tag in 'PG']
res=llm.generate(P,sp,lora_request=LoRARequest('noise',1,lora))
with open(out,'w') as f:
    for i,t in enumerate(texts):
        rp,rg=res[2*i],res[2*i+1]
        f.write(json.dumps({'t':t,'P':[o.text.strip() for o in rp.outputs],'G':[o.text.strip() for o in rg.outputs]},ensure_ascii=False)+'\n')
print('done',len(texts))
