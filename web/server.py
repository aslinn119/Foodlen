"""Local-only FoodLens HTTP service. No model weights or uploaded images are public routes."""
import argparse,hashlib,io,json,os,subprocess,sys,tempfile,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
from PIL import Image,UnidentifiedImageError

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent;LOCK=threading.Lock()
LABELS={'caption':{'v1':'V1 原始CNN＋GRU','v2':'V2 词表修复版','v3':'V3 layer4 Transformer','v4':'V4 冻结ViT','scst':'V4 SCST 验证选点版'},'nutrition':{'a':'A CNN＋GRU生成式','b':'B normalized CLIP＋LoRA'},'interval':{'clip':'Omni 历史CLIP','resnet18':'Omni ResNet18','mean':'Omni 均值基线','nutritionverse':'NutritionVerse 餐盘适配'}}
def load_config(path):
    c=json.loads(path.read_text(encoding='utf-8-sig'))
    def expand(v):
        if isinstance(v,str):return str((REPO/v).resolve()) if not Path(v).is_absolute() else v
        if isinstance(v,list):return [expand(x) for x in v]
        if isinstance(v,dict):return {k:expand(x) for k,x in v.items()}
        return v
    return expand(c)
def required(c,task,model):
    if task=='caption':
        s=c.get('captions',{}).get(model,{})
        if not s:return [Path('__not_configured__')]
        return [Path(s['source']),Path(s['checkpoint'])]+([Path(s['backbone'])] if model in ['v4','scst'] else [])
    root=Path(c.get('task2_root' if task=='nutrition' else 'challenge_root','__not_configured__'))
    if task=='nutrition':return [root/'predict.py',root/('checkpoints_caption' if model=='a' else 'checkpoints_lora_mt_normalized')/'best_model.pt',*([root/'clip_model/config.json',root/'ingredients.json'] if model=='b' else [])]
    return [root/'checkpoints/best_model.pt',root/'checkpoints_lora_mt/best_model.pt',root/'clip_model/pytorch_model.bin',root/'challenge_external/results/calibration.json']+([root/'challenge_external/nutritionverse_extension/head.npz'] if model=='nutritionverse' else [])
def catalog(c):return {t:[{'id':m,'label':label,'ready':all(p.exists() for p in required(c,t,m)),'reason':'资源就绪' if all(p.exists() for p in required(c,t,m)) else '尚未配置完整模型资源'} for m,label in models.items()] for t,models in LABELS.items()}
class Handler(BaseHTTPRequestHandler):
    def respond(self,code,obj):
        data=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/api/models':return self.respond(200,catalog(self.server.cfg))
        if path=='/sample.png':
            sample=REPO/'task2/nutrition/demo_images/dish_1556575327.png'
            if not sample.exists():return self.respond(404,{'error':'示例图片未随当前副本提供，请上传自己的图片'})
            data=sample.read_bytes();self.send_response(200);self.send_header('Content-Type','image/png');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
        evaluation_image=REPO/'evaluation/task1_stage2/outputs/judge_four_model/deepseek_web_formal/18/image.jpg'
        evaluation_routes={
            '/evaluation.html': (ROOT/'evaluation.html', 'text/html; charset=utf-8'),
            '/evaluation/task1_stage2/outputs/judge_four_model/deepseek_web_formal/18/image.jpg': (evaluation_image, 'image/jpeg'),
        }
        if path in evaluation_routes:
            asset, content_type=evaluation_routes[path]
            if not asset.is_file():
                return self.respond(404,{'error':'离线评测文件未随当前副本提供'})
            data=asset.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(data)
            return
        if path in ('/', '/index.html'):
            data=(ROOT/'index.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data);return
        return self.respond(404,{'error':'未找到该资源'})
    def do_POST(self):
        parts=urlsplit(self.path)
        if parts.path!='/api/predict':return self.respond(404,{'error':'未找到该接口'})
        # Browser calls must originate from this local UI; do not provide a cross-origin inference API.
        origin=self.headers.get('Origin')
        if origin and origin not in [f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}']:return self.respond(403,{'error':'来源不受支持'})
        try:
            q=parse_qs(parts.query);task=q.get('task',[''])[0];model=q.get('model',[''])[0];device=q.get('device',['auto'])[0]
            if task not in LABELS or model not in LABELS[task] or device not in ['auto','cpu','cuda']:return self.respond(400,{'error':'任务、模型或设备不受支持'})
            size=int(self.headers.get('Content-Length','0'))
            if size<=0 or size>12*1024*1024:return self.respond(413,{'error':'请选择不超过12 MB的图片'})
            if not all(p.exists() for p in required(self.server.cfg,task,model)):return self.respond(503,{'error':'模型资源不完整，请按web/README.md配置权重'})
            if not LOCK.acquire(blocking=False):return self.respond(429,{'error':'已有任务正在推理，请稍后重试'})
            try:
                data=self.rfile.read(size)
                with Image.open(io.BytesIO(data)) as im:
                    if im.width*im.height>20_000_000:raise ValueError('图片像素过大，请缩小到2000万像素以内')
                    im.verify()
                with tempfile.TemporaryDirectory(prefix='request-',dir=self.server.work) as directory:
                    path=Path(directory)/'input.image';path.write_bytes(data)
                    request={'config':self.server.cfg,'image':str(path),'task':task,'model':model,'device':device}
                    start=time.perf_counter();result=subprocess.run([self.server.cfg.get('python',sys.executable),'-X','utf8',str(ROOT/'worker.py')],input=json.dumps(request),text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
                    if result.returncode:
                        print(result.stderr,file=sys.stderr,flush=True);raise RuntimeError('模型运行失败。请核对环境、权重和设备；详细原因见启动终端。')
                    output=json.loads(result.stdout);output.update(elapsed_seconds=round(time.perf_counter()-start,3),image_sha256=hashlib.sha256(data).hexdigest(),filename=q.get('name',['uploaded image'])[0],source='live_inference')
            finally:LOCK.release()
            return self.respond(200,output)
        except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):return self.respond(400,{'error':'图片无效、损坏或尺寸过大，请重新选择普通RGB图片'})
        except subprocess.TimeoutExpired:return self.respond(504,{'error':'推理超过180秒，请检查设备或改用更小模型'})
        except RuntimeError as error:return self.respond(500,{'error':str(error)})
    def log_message(self,fmt,*args):print(fmt%args,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'config.local.json');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    cfg=load_config(a.config if a.config.exists() else ROOT/'config.example.json');s=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);s.cfg=cfg;s.work=ROOT/'.runtime';s.work.mkdir(exist_ok=True)
    print(f'FoodLens http://127.0.0.1:{a.port}',flush=True)
    try:s.serve_forever()
    except KeyboardInterrupt:pass
    finally:s.server_close()
if __name__=='__main__':main()
