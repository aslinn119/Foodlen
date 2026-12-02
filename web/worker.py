"""One isolated inference process per request: legacy modules use conflicting import names."""
import contextlib,hashlib,json,os,sys
from pathlib import Path

def main():
    request=json.loads(sys.stdin.read());cfg=request['config'];task=request['task'];model=request['model']
    if request['device']=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    for path in cfg.get('extra_python_paths',[]):sys.path.append(path)
    import torch
    torch.set_num_threads(4)
    device='cuda' if request['device']!='cpu' and torch.cuda.is_available() else 'cpu'
    if request['device']=='cuda' and device!='cuda':raise RuntimeError('CUDA不可用，请选择CPU或自动设备。')
    with contextlib.redirect_stdout(sys.stderr):
        if task=='caption':
            spec=cfg['captions'][model];sys.path.insert(0,spec['source']);cp=Path(spec['checkpoint'])
            if model=='v2':
                from predict import predict_caption
                result=predict_caption(request['image'],str(cp),device)
            elif model in ['v4','scst']:
                from model import ViTCaptioner
                from v1_data import eval_transforms
                from PIL import Image
                state=torch.load(cp,map_location='cpu',weights_only=False);c=state['config'];v=state['vocab']
                m=ViTCaptioner(len(v),**{k:c[k] for k in ['pad_id','max_len','d_model','nhead','num_decoder_layers','dim_feedforward','dropout']},pretrained=False)
                backbone=torch.load(spec['backbone'],map_location='cpu',weights_only=True)
                m.vit.load_state_dict({k:t for k,t in backbone.items() if not k.startswith('heads.')},strict=True);m.load_trainable_state_dict(state['trainable_state']);m.to(device).eval()
                with Image.open(request['image']) as im:x=eval_transforms()(im.convert('RGB')).unsqueeze(0).to(device)
                with torch.no_grad():seq=m.generate(x,v['<BOS>'],v['<EOS>'],c['max_len'])[0].tolist()
                inv={i:w for w,i in v.items()};words=[]
                for i in seq[1:]:
                    if i==v['<EOS>']:break
                    if i!=v['<PAD>']:words.append(inv[i])
                result={'caption':' '.join(words)}
            elif model=='v1':
                from model import CaptionModel
                from data import eval_transforms
                from PIL import Image
                state=torch.load(cp,map_location='cpu',weights_only=False);v=state['vocab'];c=state.get('args',{})
                m=CaptionModel(len(v),c.get('embed_dim',256),c.get('hidden_size',512),v['<PAD>']).to(device);m.load_state_dict(state['model']);m.eval()
                with Image.open(request['image']) as im:x=eval_transforms()(im.convert('RGB')).unsqueeze(0).to(device)
                with torch.no_grad():words=m.greedy_decode(x,v,max_len=c.get('max_len',30))[0]
                result={'caption':' '.join(words)}
            else:
                from model import FoodLensV3
                from data import build_transform,find_special
                from PIL import Image
                state=torch.load(cp,map_location='cpu',weights_only=False);v=state['vocab'];m=FoodLensV3(**state['model_config']);m.load_state_dict(state['model_state']);m.to(device).eval()
                with Image.open(request['image']) as im:x=build_transform()(im.convert('RGB')).unsqueeze(0).to(device)
                with torch.no_grad():seq=m.greedy(x,find_special(v,'bos'),find_special(v,'eos'),30)[0].tolist()
                inv={i:w for w,i in v.items()};words=[]
                for i in seq:
                    if i==find_special(v,'eos'):break
                    if i not in [find_special(v,'bos'),find_special(v,'pad')]:words.append(inv[i])
                result={'caption':' '.join(words)}
            result.update(checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest())
        elif task=='nutrition':
            sys.path.insert(0,cfg['task2_root']);from predict import predict_nutrition_verbose
            result=predict_nutrition_verbose(request['image'],model)
        else:
            sys.path.insert(0,cfg['challenge_root'])
            if model=='nutritionverse':
                from challenge_external.nutritionverse_model import NutritionVerseSession
                result=NutritionVerseSession().predict(request['image'])
            else:
                from challenge_external.runtime import predict_intervals
                result=predict_intervals(request['image'],model)
    print(json.dumps({'task':task,'model_id':model,'device':device,'result':result},ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
