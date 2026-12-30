'use strict';
const $=id=>document.getElementById(id);
const model=JSON.parse($('weights').textContent);
const node=(tag,cls,text)=>{const a=document.createElement(tag);a.className=cls;a.textContent=text;return a;};
const initial={topics:['макет','ролик'],people:['Дима','Аня','Лена','Кирилл'],turns:[
 {speaker:'Дима',text:'Макет делает Аня.',reply:0},
 {speaker:'Аня',text:'Макет сдаём 12 мая.',reply:0},
 {speaker:'Лена',text:'Может, макет на 15 мая?',reply:0},
 {speaker:'Дима',text:'А ролик возьмёт Кирилл?',reply:0},
 {speaker:'Аня',text:'Да, переносим.',reply:3},
 {speaker:'Кирилл',text:'Договорились!',reply:4},
 {speaker:'Дима',text:'Ролик отдаём 18 мая.',reply:0}
]};
let chat,custom,accepted,step,output;
const fields={owner:'Ответственный',due:'Срок'};
const labels={offered:'Предложение',accepted:'Принято',rejected:'Отклонено',cleared:'Отменено',committed:'Решение',ignored:''};
function show(ids){
  document.querySelectorAll('.msg').forEach((el,i)=>el.classList.toggle('selected',ids.includes(i+1)));
  $('m'+ids[0])?.scrollIntoView({block:'nearest'});
}
function chip(ids,txt){
  const btn=node('button','link',txt||'№ '+ids.join(' + '));
  btn.onclick=()=>show(ids);return btn;
}
function render(){
  const cur={...chat,turns:chat.turns.slice(0,step)};
  const name=$('method').value;
  output=Trace.predict(cur,name==='rule'||name==='last'?null:model,name);
  $('amount').textContent='Участников — '+chat.people.length+' · Сообщений — '+chat.turns.length;
  $('time').max=chat.turns.length;$('time').value=step;
  $('prev').disabled=!step;$('next').disabled=step===chat.turns.length;
  $('step').textContent=step+' из '+chat.turns.length;
  $('fork').hidden=custom;
  $('accept').setAttribute('aria-pressed',String(accepted));
  $('reject').setAttribute('aria-pressed',String(!accepted));
  const pos=$('stream').scrollTop;
  $('stream').replaceChildren();
  chat.turns.forEach((t,i)=>{
    const row=node('div','msg'+(i>=step?' later':''),'');row.id='m'+(i+1);
    row.append(node('span','avatar a'+(chat.people.indexOf(t.speaker)%4),t.speaker[0]));
    const meta=node('div','meta',''),box=node('div','','');
    meta.append(node('strong','',t.speaker),node('span','','№'+(i+1)));
    if(t.reply){let btn=chip([t.reply],'↳ №'+t.reply);btn.classList.add('quoted');meta.append(btn);}
    meta.append(node('span','tag',labels[output.history[i]?.result]||''));
    box.append(meta,node('div','body',t.text));row.append(box);$('stream').append(row);
  });
  $('stream').scrollTop=pos;
  $('cards').replaceChildren();
  for(const t of chat.topics){
    const card=node('div','card',''),line=node('div','fields','');
    card.append(node('h3','',t[0].toUpperCase()+t.slice(1)));
    for(const f in fields){
      const slot=output.state[t+'.'+f],field=node('div','field','');
      field.append(node('div','minor',fields[f]),node('div','value'+(slot.value?'':' empty'),
        slot.value||(slot.support.length?'Отменено':'Не решено')));
      if(slot.support.length)field.append(chip(slot.support));
      line.append(field);
    }
    card.append(line);$('cards').append(card);
  }
  $('pending').replaceChildren();
  for(const e of output.pending){
    const p=node('div','','Обсуждается · '+e.topic+' → '+e.value+' ');
    p.append(chip([e.id]));$('pending').append(p);
  }
}
function reset(){
  chat=structuredClone(initial);custom=false;accepted=true;step=chat.turns.length;
  $('method').value='rule';render();$('stream').scrollTop=0;
}
function flip(yes){
  accepted=yes;chat.turns[4].text=yes?'Да, переносим.':'Нет, оставляем как есть.';
  step=Math.max(5,step);render();show([3,5]);
}
function jump(n){
  step=Math.max(0,Math.min(n,chat.turns.length));render();
  $('m'+(step||1))?.scrollIntoView({block:'nearest'});
}
$('time').oninput=e=>jump(Number(e.target.value));
$('prev').onclick=()=>jump(step-1);$('next').onclick=()=>jump(step+1);
$('method').onchange=render;$('reset').onclick=reset;
$('accept').onclick=()=>flip(true);$('reject').onclick=()=>flip(false);
$('edit').onclick=()=>{
  for(const key of ['topics','people'])$(key).value=chat[key].join(', ');
  $('lines').value=chat.turns.map(t=>t.speaker+(t.reply?'>'+t.reply:'')+': '+t.text).join('\n');
  $('error').textContent='';$('dialog').showModal();
};
$('cancel').onclick=$('close').onclick=()=>$('dialog').close();
$('apply').onclick=()=>{
  try{
    function list(id){
      let items=$(id).value.split(',').map(s=>s.trim()).filter(Boolean);
      if(!items.length||items.length>16||items.some(s=>s.length>60||/[.:>]/.test(s))||
         new Set(items.map(x=>x.toLowerCase())).size!==items.length)
        throw Error('Укажите от 1 до 16 имён и задач без повторов. В каждом названии допустимо до 60 символов без точек, двоеточий и знака >.');
      return items;
    }
    const people=list('people'),topics=list('topics');
    const lines=$('lines').value.trim().split(/\r?\n/);
    if(lines.length>300)throw Error('Максимум 300 сообщений.');
    const turns=lines.map((l,i)=>{
      const m=l.trim().match(/^([^>:]+?)(?:>(\d+))?\s*:\s*(.+)$/);
      if(!m||m[3].length>1000)throw Error('Строка '+(i+1)+'. Укажите имя и текст через двоеточие. В сообщении может быть до 1000 символов.');
      const speaker=m[1].trim(),reply=Number(m[2]||0);
      if(!people.includes(speaker))throw Error('Добавьте «'+speaker+'» в список участников.');
      if(m[2]&&(reply<1||reply>i))throw Error('Строка '+(i+1)+'. Укажите номер одного из сообщений выше.');
      return {speaker,reply,text:m[3]};
    });
    chat={people,topics,turns};step=turns.length;custom=true;
    $('dialog').close();render();$('stream').scrollTop=0;
  }catch(e){$('error').textContent=e.message;}
};
$('export').onclick=()=>{
  const text=JSON.stringify({method:$('method').value,messages:step,state:output.state,
    open:output.pending.map(({id,key,value})=>({id,key,value}))},null,2);
  const a=node('a','','');
  a.href=URL.createObjectURL(new Blob([text],{type:'application/json'}));
  a.download='decisions.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
reset();
