"""Loopback-only grounding endpoint with verifiable base/adapter/processor identity."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def group_hash(folder, names):
    files = {name: file_hash(folder/name) for name in sorted(names)}
    if not files:
        raise ValueError('Missing serving artifact files')
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def main():
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    p = argparse.ArgumentParser()
    p.add_argument('--base-model', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--port', type=int, default=18011)
    args = p.parse_args()
    base, adapter = args.base_model.resolve(), args.adapter.resolve()
    identity = dict(base_model_sha256=group_hash(base,[x.name for x in base.glob('*.safetensors')]),
          base_config_sha256=file_hash(base/'config.json'),
          adapter_sha256=group_hash(adapter,['adapter_config.json','adapter_model.safetensors']),
          processor_sha256=group_hash(adapter,[x.name for x in adapter.iterdir()
                  if x.suffix in ('.json','.jinja') and x.name!='adapter_config.json']),
          prompt_contract_sha256=file_hash(Path(__file__).with_name('grounding_contract.py')),
          processor_min_pixels=128*128,processor_max_pixels=512*512)
    processor = AutoProcessor.from_pretrained(str(adapter),local_files_only=True,
                min_pixels=128*128,max_pixels=512*512)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(base),local_files_only=True,
                torch_dtype=dtype,attn_implementation='sdpa').to(args.device)
    model = PeftModel.from_pretrained(model,str(adapter)).eval()
    mutex = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, code, value):
            body = json.dumps(value).encode()
            self.send_response(code);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)

        def do_GET(self):
            if self.path == '/frontend_manifest':
                self.send_json(200,identity)
            elif self.path == '/v1/models':
                self.send_json(200,dict(object='list',data=[dict(id='mask-supervised-qwen',object='model')]))
            else:
                self.send_json(404,dict(error='Unknown route'))

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                return self.send_json(404,dict(error='Unknown route'))
            try:
                length = int(self.headers.get('Content-Length',0))
                if not 0 < length <= 32*1024*1024:
                    raise ValueError('Invalid request size')
                request = json.loads(self.rfile.read(length))
                if request.get('model') != 'mask-supervised-qwen':
                    raise ValueError('Unapproved model alias')
                wire = request['messages']
                if len(wire)!=1 or wire[0]['role']!='user':
                    raise ValueError('Expected one grounding user message')
                content=[];images=[]
                for block in wire[0]['content']:
                    if block['type']=='text':
                        content.append(dict(type='text',text=block['text']))
                    elif block['type']=='image_url':
                        url=block['image_url']['url']
                        if not url.startswith('data:image/png;base64,'):
                            raise ValueError('Only inline PNG images are accepted')
                        image=Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1],validate=True))).convert('RGB')
                        if image.width*image.height>4096*4096:
                            raise ValueError('Image too large')
                        images.append(image);content.append(dict(type='image',image=image))
                    else:
                        raise ValueError('Unsupported multimodal block')
                if len(images)!=2:
                    raise ValueError('Expected catalog and current head RGB only')
                text=processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
                with mutex,torch.inference_mode():
                    inputs=processor(text=[text],images=images,return_tensors='pt').to(args.device)
                    output=model.generate(**inputs,do_sample=False,max_new_tokens=128,use_cache=True)
                    answer=processor.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
                self.send_json(200,dict(model='mask-supervised-qwen',choices=[dict(index=0,
                    message=dict(role='assistant',content=answer),finish_reason='stop')]))
            except Exception as exc:
                self.send_json(400,dict(error=str(exc)))
    print(json.dumps(dict(event='serving',identity=identity,port=args.port)),flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':
    main()
