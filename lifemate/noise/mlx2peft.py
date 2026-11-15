import sys,json,os,mlx.core as mx,numpy as np
from safetensors.numpy import save_file
src,dst=sys.argv[1],sys.argv[2]; cfg=json.load(open(os.path.join(os.path.dirname(src),'adapter_config.json')))
w=mx.load(src); out={}; mods=set(); layers=set()
for k,v in w.items():
    a=np.array(v.astype(mx.float32))
    base=k.rsplit('.',1)[0]; mods.add(base.split('.')[-1]); layers.add(int(base.split('.')[2]))
    if k.endswith('lora_a'): out[f'base_model.model.{base}.lora_A.weight']=a.T.copy()
    else: out[f'base_model.model.{base}.lora_B.weight']=a.T.copy()
os.makedirs(dst,exist_ok=True); save_file(out,f'{dst}/adapter_model.safetensors')
r=cfg['lora_parameters']['rank']; sc=cfg['lora_parameters']['scale']
json.dump({'peft_type':'LORA','task_type':'CAUSAL_LM','base_model_name_or_path':cfg['model'],'r':r,'lora_alpha':sc*r,'lora_dropout':0.0,'bias':'none','target_modules':sorted(mods),'layers_to_transform':sorted(layers),'fan_in_fan_out':False,'inference_mode':True},open(f'{dst}/adapter_config.json','w'),indent=1)
print(len(out),sorted(mods),min(layers),max(layers))
