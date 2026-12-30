from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
import threading,functools,time,json
from playwright.sync_api import sync_playwright
from tokenizers import Tokenizer
root=Path.cwd()
public=root/'web'/'public'
class Handler(SimpleHTTPRequestHandler):
 def end_headers(self):
  self.send_header('Cross-Origin-Opener-Policy','same-origin');self.send_header('Cross-Origin-Embedder-Policy','require-corp');super().end_headers()
 def log_message(self,*a):pass
srv=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(public)))
threading.Thread(target=srv.serve_forever,daemon=True).start()
url='http://127.0.0.1:'+str(srv.server_port)
with sync_playwright() as p:
 browser=p.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu'])
 page=browser.new_page(viewport={'width':1280,'height':800})
 page.on('pageerror',lambda e: print('PAGE ERROR',e,flush=True))
 page.on('console',lambda m: print('CONSOLE',m.type,m.text[:250],flush=True) if m.type=='error' else None)
 page.goto(url,wait_until='domcontentloaded')
 prompt='Lily found a lost puppy named Max. Lily wanted to help Max find his home.'
 tok=Tokenizer.from_file(str(root/'checkpoint_round2'/'tokenizer.json'))
 print('Python tokens', tok.encode(prompt).ids,flush=True)
 js=page.evaluate("""async prompt=>{let worker=new Worker('./story-worker.mjs',{type:'module'});return await new Promise((resolve,reject)=>{worker.onmessage=e=>{if(e.data.type==='tokens'){resolve(e.data);worker.terminate()}else if(e.data.type==='error'){reject(new Error(e.data.error));worker.terminate()}};worker.onerror=e=>reject(e.message);worker.postMessage({type:'tokens',prompt});})}""",prompt)
 print('Browser tokens',js,flush=True);assert js['ids']==tok.encode(prompt).ids
 start=time.perf_counter()
 print('input controls',page.locator('textarea,input').count(),flush=True)
 page.locator('textarea').fill(prompt)
 page.locator('form button[type=submit]').click()
 page.locator('.message.story').wait_for(timeout=240000)
 story=page.locator('.message.story').inner_text()
 print('Desktop generation seconds',round(time.perf_counter()-start,1),story,flush=True)
 assert story.startswith(prompt) and len(story)>len(prompt)+30
 print('Desktop layout',page.evaluate('({scroll:document.documentElement.scrollWidth,client:document.documentElement.clientWidth,canvas:document.querySelectorAll("canvas").length})'),flush=True)
 phone=browser.new_page(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
 phone.goto(url,wait_until='domcontentloaded')
 phone.locator('textarea').fill('A curious rabbit found a key.')
 phone.locator('form button[type=submit]').click()
 phone.locator('.message.story').wait_for(timeout=240000)
 print('Mobile viewport story',phone.locator('.message.story').inner_text(),flush=True)
 print('Mobile layout',phone.evaluate('({scroll:document.documentElement.scrollWidth,client:document.documentElement.clientWidth})'),flush=True)
 assert phone.evaluate('document.documentElement.scrollWidth <= document.documentElement.clientWidth+2')
 browser.close()
srv.shutdown()
print('TEST PASS',flush=True)

