'use strict';
const $=id=>document.getElementById(id);
const clips={blackswan:['天鹅','颈侧水纹','头顶'],goat:['山羊','羊角','石边'],dog:['跑犬','小腿','身侧'],libby:['隔栏奔跑','立柱','前足与头部']};
const synth=Array.from($('synthetic').options,x=>x.value).slice(1);
const layers={raw:'原片',depth:'相对逆深度',ATB:'ATB',query:'初版 Query',before:'修正前',after:'修正后',rackATB:'ATB · 拉焦',pull:'修正后 · 拉焦 1×',strong:'修正后 · 拉焦 1.5×',alpha:'前层覆盖率',back:'后层颜色',near:'近遮挡覆盖率',mask:'跟踪掩码',truth:'合成参考'};
const names={vda:'VDA',dpL:'DP2 L'};
const cfg=new URLSearchParams(location.search);
let code=cfg.get('clip')||'blackswan',prior=cfg.get('p')==='dpL'?'dpL':'vda';
if(!Object.hasOwn(clips,code)&&!synth.includes(code))code='blackswan';
let j=Math.min(25,Math.max(1,parseInt(cfg.get('f'),10)||13))-1;
let mode='six',crop=['s','a','b','n'].includes(cfg.get('crop'))?cfg.get('crop'):'s';
let panel=[],raw=false,point=null,serial=0,timer=null,playing=false;
const memory=new Map(),pending=new Map();
const synthetic=()=>synth.includes(code);
function memo(url){
 if(memory.has(url)){
  const hit=memory.get(url);memory.delete(url);memory.set(url,hit);return Promise.resolve(hit);
 }
 if(pending.has(url))return pending.get(url);
 const job=new Promise((resolve,reject)=>{
  const img=new Image();img.decoding='async';
  img.onload=()=>{
   memory.set(url,img);
   while(memory.size>115)memory.delete(memory.keys().next().value);
   resolve(img);
  };
  img.onerror=()=>reject(Error(url));img.src=url
 }).finally(()=>pending.delete(url));
 pending.set(url,job);return job
}
function frameDir(key){return key==='ATB'&&!synthetic()?'paired/frames/':'frames/'}
function resource(v,i){
 const [p,k]=v.split('/');
 return frameDir(raw?'raw':k)+code+'/'+p+'/'+(raw?'raw':k)+'-'+String(i).padStart(2,'0')+'-'+crop+'.webp'
}
function urlState(){
 let q='?clip='+code+'&f='+(j+1)+'&p='+prior;
 if(crop!=='s'&&!point)q+='&crop='+crop;
 history.replaceState(null,'',q+'#'+mode);
}
function update(){
 $('prior').value=prior;$('synthetic').value=synthetic()?code:'';
 $('raw').setAttribute('aria-pressed',raw);
 for(const b of $('clips').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.code===code);
 for(const b of document.querySelectorAll('[data-mode]')){
  b.setAttribute('aria-pressed',b.dataset.mode===mode);
  b.hidden=synthetic()&&['rack','layers','sweep'].includes(b.dataset.mode);
 }
 for(const b of document.querySelectorAll('button[data-crop]')){
  const k=b.dataset.crop;
  b.setAttribute('aria-pressed',k===crop&&!point);
  if(['a','b'].includes(k))b.textContent=synthetic()?(k==='a'?'局部一':'局部二'):clips[code][k==='a'?1:2];
 }
 const six=panel.length===6;
 $('prior').hidden=six;
 document.querySelectorAll('header a').forEach(a=>{
  if(a.getAttribute('href').startsWith('index.html#')){
   const key=a.getAttribute('href').split('#')[1];
   if(key===mode)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
   a.onclick=e=>{e.preventDefault();setMode(key)};
  }
 });
 $('desc').textContent=raw?'原片对照，点击「原片」返回。':point?'六格和四格共用同一裁块。点击画面返回整帧。':
  mode==='sweep'?'上排 VDA，下排 Depth Pro 2 L。每行从左至右为原片、修正后、ATB，均为同一时刻。':
  six?'上排 VDA，下排 Depth Pro 2 L。'+(synthetic()?'合成连续拉焦。':'固定跟焦，各行使用自己的焦点。'):
  mode==='rack'?'同一段视频，主体跟焦与两档连续拉焦。':mode==='layers'?'灰度越亮，所在位置的前层覆盖率或相对逆深度越高。':'点击每格上方菜单可单独切换方法和先验。';
 $('where').textContent=(point?'自选无损局部':crop==='s'?'整帧预览':crop==='n'?'无损整图':'无损局部')+'　·　'+(synthetic()?'合成参考':'实拍无真值')+'　·　'+(synthetic()?'视频拉焦':['rack','sweep'].includes(mode)?'第 5 至 21 帧移焦':'主体跟焦');
}
function show(el,img){
 const c=el.canvas;
 const [w,h]=point?[320,180]:[img.naturalWidth,img.naturalHeight];
 if(w!==c.width||h!==c.height){c.width=w;c.height=h}
 const ctx=c.getContext('2d',{alpha:false});
 if(point)ctx.drawImage(img,point.x,point.y,w,h,0,0,w,h);else ctx.drawImage(img,0,0);
 const [p,k]=el.select.value.split('/');
 el.box.classList.toggle('focus',!raw&&k==='after');
 el.link.href=frameDir(raw?'raw':k)+code+'/'+p+'/'+(raw?'raw':k)+'-'+String(j).padStart(2,'0')+'-n.webp';
}
let warm=0;
function prefetch(token){
 if(crop==='n')return;
 const todo=[];
 for(let i=1;i<=(playing?5:2);i++)for(const el of panel){
  const url=resource(el.select.value,(j+i)%25);
  if(!memory.has(url)&&!pending.has(url))todo.push(url)
 }
 const more=()=>{
  if(token!==serial||!todo.length||warm>=4)return;
  warm++;memo(todo.shift()).catch(()=>{}).finally(()=>{warm--;more()});
 };
 for(let i=0;i<4;i++)more();
}
async function paint(){
 const token=++serial,t=performance.now(),target=j;
 $('frame').value=target+1;
 $('state').classList.remove('error');
 const delay=setTimeout(()=>{if(token===serial){$('grid').classList.add('waiting');$('state').textContent='读取第 '+(target+1)+' 帧…'}},120);
 try{
  const pictures=await Promise.all(panel.map(e=>memo(resource(e.select.value,target))));
  if(token!==serial)return;
  panel.forEach((e,i)=>show(e,pictures[i]));
  $('counter').textContent=(j+1)+' / 25';
  $('state').textContent=synthetic()||['rack','sweep'].includes(mode)?'移焦 '+Math.round(100*phase(j))+'%':'已同步';
  $('grid').classList.remove('waiting');urlState();prefetch(token);
  clearTimeout(timer);
  if(playing)timer=setTimeout(()=>{j=(target+1)%25;paint()},Math.max(12,1000/+$('speed').value-(performance.now()-t)));
 }catch(e){
  if(token===serial){stop();$('grid').classList.remove('waiting');$('state').classList.add('error');$('state').textContent='读取失败，点击重试';console.error(e)}
 }finally{clearTimeout(delay)}
}
function phase(i){const x=Math.max(0,Math.min(1,(i-4)/16));return x*x*(3-2*x)}
function stop(){playing=false;clearTimeout(timer);$('play').textContent='播放'}
function toggle(){if(playing){stop();return}playing=true;$('play').textContent='暂停';paint()}
function move(to){stop();j=(to+25)%25;paint()}
function chooseCrop(key){
 stop();crop=key;point=null;update();paint()
}
function custom(e){
 if(point||crop==='a'||crop==='b'){chooseCrop('s');return}
 stop();
 const r=e.target.getBoundingClientRect();
 const x=Math.round((e.clientX-r.left)/r.width*1024);
 const y=Math.round((e.clientY-r.top)/r.height*576);
 point={x:Math.max(0,Math.min(704,x-160)),y:Math.max(0,Math.min(396,y-90))};
 crop='n';update();paint()
}
function options(){
 return Object.keys(names).flatMap(p=>Object.keys(layers).filter(k=>{
  return synthetic()?['raw','ATB','before','after','query','truth','depth'].includes(k):k!=='truth'
 }).map(k=>[p+'/'+k,names[p]+' · '+layers[k]]))
}
function card(first,index,count){
 const box=document.createElement('figure'),caption=document.createElement('figcaption'),select=document.createElement('select'),canvas=document.createElement('canvas'),link=document.createElement('a');
 box.style.setProperty('--order',count===6?2*(index%3)+Math.floor(index/3):index);
 select.setAttribute('aria-label','第 '+(index+1)+' 格');
 for(const [value,text]of options())select.add(new Option(text,value));
 select.value=first;
 if(!select.value)throw Error('Unavailable mode '+first);
 link.target='_blank';link.rel='noopener';link.textContent='原图 ↗';link.title='打开当前无损帧';
 canvas.width=704;canvas.height=396;
 select.onchange=()=>{stop();raw=false;update();paint()};canvas.onclick=custom;
 caption.append(select,link);box.append(caption,canvas);
 return {box,canvas,select,link}
}
function setMode(value){
 stop();raw=false;
 if(!['six','four','depth','query','rack','layers','sweep'].includes(value))value='six';
 if(synthetic()&&['rack','layers','sweep'].includes(value))value='six';
 mode=value;
 const groups={
  four:['raw','ATB','before','after'],
  rack:['raw','after','pull','strong'],
  query:['raw','query','before','after'],
  layers:['raw','depth','alpha','back']
 };
 let choices;
 if(['six','depth','sweep'].includes(mode)){
  const keys=mode==='sweep'?['raw','pull','rackATB']:mode==='six'?['before','after','ATB']:['depth','after','ATB'];
  choices=['vda','dpL'].flatMap(p=>keys.map(k=>p+'/'+k));
 }else choices=groups[mode].map(k=>prior+'/'+k);
 const old=panel;
 panel=choices.map((v,i)=>card(v,i,choices.length));
 panel.forEach((v,i)=>{
  const a=old[i]||old[0];
  if(a)v.canvas.getContext('2d').drawImage(a.canvas,0,0,704,396);
 });
 $('grid').classList.add('waiting');$('grid').style.setProperty('--cols',choices.length/2);
 $('grid').replaceChildren(...panel.map(c=>c.box));
 update();paint();
}
function scene(key){point=null;crop=crop==='n'?'s':crop;code=key;setMode(mode)}
for(const [key,[name]] of Object.entries(clips)){
 const b=document.createElement('button');b.dataset.code=key;b.textContent=name;b.onclick=()=>scene(key);$('clips').append(b)
}
for(const b of document.querySelectorAll('[data-mode]'))b.onclick=()=>setMode(b.dataset.mode);
for(const b of document.querySelectorAll('[data-crop]'))b.onclick=()=>chooseCrop(b.dataset.crop);
$('synthetic').onchange=e=>scene(e.target.value||'blackswan');
$('prior').onchange=e=>{prior=e.target.value;setMode(mode)};
$('reset').onclick=()=>setMode(mode);$('state').onclick=paint;
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('main').requestFullscreen();
$('play').onclick=toggle;$('frame').oninput=e=>move(+e.target.value-1);$('next').onclick=()=>move(j+1);$('prev').onclick=()=>move(j-1);
$('raw').onclick=()=>{stop();raw=!raw;update();paint()};
addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key===' '){e.preventDefault();toggle()}
 if(e.key.toLowerCase()==='z')chooseCrop(crop==='s'?'a':'s');
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();move(j+(e.key==='ArrowRight'?1:-1))}
});
addEventListener('hashchange',()=>setMode(location.hash.slice(1)));
setMode(location.hash.slice(1))
