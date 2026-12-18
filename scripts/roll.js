// One shared time and pitch scale for both takes. Velocity is encoded as brightness.
const panel=document.createElement('section');
panel.style.cssText='margin:18px 0 5px;padding-top:13px;border-top:1px solid #424c51';
panel.innerHTML='<div style="font-size:13px;color:#c0cbc9;display:flex;justify-content:space-between;flex-wrap:wrap;gap:5px"><strong></strong><span>长度表示时值，越亮力度越大</span></div><canvas style="display:block;position:static;width:100%;height:125px;margin-top:6px;cursor:crosshair;border-radius:6px"></canvas>';
document.querySelector('article').append(panel);
const rollCanvas=panel.querySelector('canvas');
rollCanvas.onclick=e=>{if(buf.length)jump(Math.min(1,Math.max(0,e.offsetX/rollCanvas.clientWidth))*duration())};
function paintRoll(f){
 const roll=data[i].roll;
 panel.hidden=!roll;
 if(!roll)return;
 const {notes,cc,lo,hi,name,beat}=roll;
 const pen=rollCanvas.getContext('2d'), rect=rollCanvas.getBoundingClientRect(), ratio=Math.min(2,devicePixelRatio||1);
 const w=rect.width,h=rect.height;
 if(!w||!h)return;
 if(rollCanvas.width!==Math.round(w*ratio)||rollCanvas.height!==Math.round(h*ratio)){
   rollCanvas.width=Math.round(w*ratio);rollCanvas.height=Math.round(h*ratio);
 }
 const tag=(which?'B  ':'A  ')+name+(roll.pedal?'  ·  底部横线表示延音踏板':'');
 if(panel.firstChild.firstChild.textContent!==tag)panel.firstChild.firstChild.textContent=tag;
 pen.setTransform(ratio,0,0,ratio,0,0);
 pen.fillStyle='#121619';pen.fillRect(0,0,w,h);
 const x=t=>(t-data[i].start)*w/duration(),unit=(h-20)/(hi-lo+1);
 for(let p=lo;p<=hi;p++){
   pen.fillStyle=p%2?'#202629':'#181d20';
   pen.fillRect(0,3+(hi-p)*unit,w,unit);
 }
 for(let a=Math.ceil(data[i].start/beat)*beat;a<data[i].end;a+=beat){
  pen.fillStyle='#374242';pen.fillRect(x(a),0,1,h);
 }
 pen.fillStyle=which?'#8fdfcb':'#f4ca87';
 for(const [a,b,p,v] of notes[which]){
   pen.globalAlpha=.28+.72*v/127;pen.fillRect(x(a),3+(hi-p)*unit,Math.max(1,x(b)-x(a)-.65),Math.max(1,unit-.7));
 }
 pen.globalAlpha=1;
 for(const [a,b] of cc[which])pen.fillRect(x(a),h-10,x(b)-x(a),5);
 pen.fillStyle='#fff';pen.fillRect(f*w,0,1.7,h);
}
