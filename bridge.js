'use strict';
const Trace=require('./web/engine.js');
const req=JSON.parse(require('fs').readFileSync(0,'utf8'));
const result=req.rows.map(({topics,people,turns},i)=>{
  const input={topics,people,turns};
  if(req.action==='mask') return turns.map(t=>Trace.extract(t,topics,people).masked);
  if(req.action==='verify') return turns.map(t=>Trace.learned(Trace.extract(t,topics,people).masked,req.model));
  return Trace.predict(input,req.model,req.method,req.threshold,req.actions?.[i]).state;
});
process.stdout.write(JSON.stringify(result));
