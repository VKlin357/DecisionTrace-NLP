const assert=require('node:assert/strict');
const Trace=require('../web/engine.js');
const model=require('../web/model.json');
const people=['Саша','Коля','Яна'];
const topics=['эскиз','книга'];
const turns=[
  ['эскиз: отвечает Коля'],['книга: срок 5 августа'],
  ['Может, эскиз возьмёт Яна?'],['книга на 8 августа?'],
  ['Да',3],['Нет',4]
].map(([text,reply=0])=>({text,reply,speaker:people[0]}));
const run=(t)=>Trace.predict({turns:t,topics,people},model);
const v=run(turns);
assert.deepEqual(v.state['эскиз.owner'],{value:'Яна',support:[3,5]});
assert.deepEqual(v.state['книга.due'],{value:'5 августа',support:[2]});
assert.equal(v.pending.length,0);
assert.deepEqual(run(turns.slice(0,4)).state['эскиз.owner'],{value:'Коля',support:[1]});
assert.equal(run(turns.slice(0,4)).pending.length,2);
assert.deepEqual(run([...turns,{speaker:'Яна',text:'Эскиз пока без исполнителя'}]).state['эскиз.owner'],{value:null,support:[7]});
console.log('Tracker tests passed');
