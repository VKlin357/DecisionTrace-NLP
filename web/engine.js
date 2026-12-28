/* Identical inference code for the browser and the benchmark. No access to gold fields. */
'use strict';
const Trace = (() => {
  const clean = s => s.toLowerCase().replace(/ё/g, 'е').replace(/\s+/g,' ').trim();
  const esc = s => s.replace(/[.*+?^$\x7b\x7d()|[\]\\]/g,'\\$&');
  const weeks = [
    'понедельник понедельнику понедельника','вторник вторника вторнику',
    'среда среду среде среды','четверг четверга четвергу',
    'пятница пятницу пятницы пятнице','суббота субботу субботе субботы',
    'воскресенье воскресенья воскресенью'
  ];
  const days = new Map(weeks.flatMap(x=>x.split(' ').map(y=>[y,x.split(' ')[0]])));
  const dateRE = new RegExp('(?<![а-я0-9])(?:[0-3]?\\d\\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)|[0-3]?\\d[./][01]?\\d(?:[./]\\d{2,4})?|завтра|послезавтра|сегодня|'+[...days.keys()].join('|')+')(?![а-я0-9])','gu');
  const fieldKey = s => /дедлайн|дат[ауые]|срок|числ[оа]|когда/.test(s)?'due':
    /ответственн|исполнител|назначен|никто|кто /.test(s)?'owner':null;

  function findItems(raw, vocabulary) {
    // Match complete words. Support common Russian endings, including task labels in oblique case.
    const all=[];
    for(const word of vocabulary){
      const base=clean(word);
      if(!base) continue;
      const root=base.replace(/[аяьыи]$/,'');
      const pattern=esc(base)+(root.length>=3 ? '|'+esc(root)+'(?:а|у|е|ы|и|ой|ом|ю|ам|ов|ей)?':'');
      const re=new RegExp('(?<![a-zа-я0-9])(?:'+pattern+')(?![a-zа-я0-9])','gu');
      for(const m of raw.matchAll(re)) all.push({value:word,index:m.index,text:m[0]});
    }
    return all.sort((a,b)=>a.index-b.index || b.text.length-a.text.length);
  }

  function extract(turn, topics, people) {
    const raw=clean(turn.text);
    const tasks=findItems(raw,topics), names=findItems(raw,people);
    const times=Array.from(raw.matchAll(dateRE),m=>({value:days.get(m[0])||m[0],text:m[0],index:m.index}));
    let who=names.at(-1)?.value;
    if (/(?:^|[^а-я])(?:я|мне|меня|сам[а]?|беру|возьму|сделаю|подхвачу|заберу|отвечаю|пишу|соберу)(?![а-я])/.test(raw)
       && (!who || /(?:^|[^а-я])я (?:тогда |могу )?(?:беру|возьму|заберу|подхвачу|сделаю)|на мне/.test(raw))) who=turn.speaker;
    let field=times.length?'due':who?'owner':fieldKey(raw);
    const val=times.length?times.at(-1).value:who;
    let masked=raw;
    const marks=[...tasks.map(x=>({...x,mask:'#'})),...names.map(x=>({...x,mask:'@'})),...times.map(x=>({...x,mask:'$'}))];
    let border=raw.length;
    for(const m of marks.sort((a,b)=>b.index-a.index || b.text.length-a.text.length)){
      if(m.index+m.text.length<=border){
        masked=masked.slice(0,m.index)+m.mask+masked.slice(m.index+m.text.length);
        border=m.index;
      }
    }
    return {raw, masked, topic:tasks[0]?.value, value:val, field, times, names};
  }

  function rule(e) {
    const s=e.raw;
    if (/отменя|сним[ае]|снят|сняли|аннулир|больше не отвечает|не назначен|без (?:срок|дат|дедлайн|ответственн|исполнител)|никто не отвечает|убираем (?:дат|срок|исполнител)|отменили|нет (?:срок|дедлайн)/.test(s)) return 'clear';
    if (/^(?:нет|не[ ,!]|не$|пас[ ,!]|против|неа|отбой|отклони|отклоня|отказыва|оставим|оставляем|сохраняем|без изменений|ничего не|давайте без)|не переносим|не двига|не подойд|не пойдет|не вывезу/.test(s)) return 'no';
    if (/^напомн|раньше|кто-нибудь|висит|цитирую|запись|(?:^| )говорили|обсуждали/.test(s)) return 'noise';
    if (e.value && /\?|предлага|давайте|как насчет|может|(?:^| )мб |(?:^| )го |могу |если бы|как вам|есть иде|есть предлож|голосую|хотел|попробуем/.test(s)) return 'ask';
    if (/^(?:ок(?:ей)?|да|ага|хорошо|идет|договорились|принято|соглас[еоан]|подтвержда|давай|утверд|по рукам|устраивает|поддерж|берем|пусть будет|так и сделаем|фиксируем)/.test(s) && !e.topic && !e.times.length) return 'yes';
    if (e.value && (e.topic || e.times.length || /беру|сделаю|на мне|подхвачу|отвеча|возьму|пишу/.test(s))) return 'set';
    return 'noise';
  }

  function learned(masked, model) {
    const txt=' '+masked+' ', counts=new Map();
    for(let n=2;n<=5;n++) for(let i=0;i+n<=txt.length;i++){
      const g=txt.slice(i,i+n);
      if(Object.hasOwn(model.v,g)) counts.set(g,(counts.get(g)||0)+1);
    }
    const s=model.bias.slice(), z=Array(s.length).fill(0);
    let norm=0;
    for(const [g,count] of counts){
      const row=model.v[g], tf=count*row[0];
      norm+=tf*tf;
      for(let j=0;j<s.length;j++) z[j]+=row[j+1]*tf;
    }
    const scores=s.map((b,j)=>b+z[j]/(Math.sqrt(norm)||1));
    const max=Math.max(...scores);
    const probs=scores.map(x=>Math.exp(x-max));
    return {act:model.classes[scores.indexOf(max)],p:1/probs.reduce((a,b)=>a+b,0),
            polarity: scores[model.classes.indexOf('yes')]-scores[model.classes.indexOf('no')]};
  }

  function predict(input,model,method='hybrid',threshold=model?.threshold,actions=null) {
    const {topics,people,turns}=input;
    const state={},pending=new Map(),history=[], chain=new Map();
    for(const task of topics) for(const f of ['owner','due']) state[task+'.'+f]={value:null,support:[]};
    let recent=topics.length===1 ? topics[0] : null;
    const links=method!=='unlinked';
    for(let j=0;j<turns.length;j++){
      const turn=turns[j], id=j+1, e=extract(turn,topics,people);
      const ref=links?Number(turn.reply)||0:0;
      const target=ref?chain.get(ref):[...pending.keys()].at(-1);
      const proposal=pending.get(target);
      const topic=e.topic || (ref?history[ref-1]?.topic:null) || recent;
      let key=topic&&e.field?topic+'.'+e.field:null;
      const vote=rule(e);
      const ml=model && !actions && !['rule','last'].includes(method) ? learned(e.masked,model):null;
      let act=actions?actions[j]:method==='rule'?vote:method==='last'?(e.value?'set':'noise'):
        method==='linear'?ml.act:ml.p>=threshold?ml.act:vote;
      // A short explicit response with no new slot can resolve an offer.
      // Compare only the two polarity logits when neither classifier has a usable answer.
      if ((method==='hybrid'||method==='unlinked') && proposal && ref &&
          !e.topic && !e.times.length && !e.names.length && act==='noise' &&
          e.raw.split(' ').length<=5 && !e.raw.includes('?')) {
        act=ml.polarity>0?'yes':'no';
      }
      const event={id,topic,key,act,value:e.value||null,result:'ignored',ref};
      if (act==='yes'||act==='no') {
        event.value=null;
        if(proposal){
          event.topic=proposal.topic;
          event.value=proposal.value;
          event.key=proposal.key;
          event.parent=target;
          event.result=act==='yes'?'accepted':'rejected';
          pending.delete(target);
          if(act==='yes') state[proposal.key]={value:proposal.value,support:[target,id]};
        }
      } else if (act!=='noise' && key && (act==='clear'||e.value)){
        // A newer explicit event for the same field retires obsolete open offers.
        for(const [k,p] of pending) if(p.key===key) pending.delete(k);
        if(act==='ask'){
          pending.set(id,event);
          chain.set(id,id);
          event.result='offered';
        } else {
          event.value=act==='clear'?null:e.value;
          state[key]={value:event.value,support:[id]};
          event.result=act==='clear'?'cleared':'committed';
        }
      } else if (ref && proposal) chain.set(id,target);
      if(event.topic && act!=='noise') recent=event.topic;
      history.push(event);
    }
    return {state,history,pending:[...pending.values()]};
  }
  return {extract,predict,rule,learned};
})();
if(typeof module!=='undefined') module.exports=Trace;
