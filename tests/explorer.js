/* Offline checks on the exact payload embedded in the presentation. */
'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const html = fs.readFileSync('study.html','utf8');
const data = JSON.parse(html.match(/id="records">([^<]+)<\/script>/)[1]);
assert.deepEqual(data.followup,JSON.parse(fs.readFileSync('results/extension/summary.json','utf8')));
assert.equal(data.cases.length,160);
for (const [j,key] of ['rules','rules_flat','ensemble','routing_frozen','routing_lora','flat_lora'].entries()) {
  let hits=0, both=0;
  for (const pair of data.cases) {
    const pos=pair.keys.indexOf(pair.focus);
    assert.ok(pos>=0);
    const [a,b]=pair.variants;
    assert.notEqual(a.gold[pos],b.gold[pos]);
    const choices=pair.variants.map(item=>item.predictions[j][pos]);
    if (key.includes('flat')) assert.equal(choices[0],choices[1]);
    const count=choices.filter((choice,index)=>choice===pair.variants[index].gold[pos]).length;
    hits+=count;
    both+=Number(count===2);
  }
  assert.equal(hits,data.ru[key].focus,key);
  assert.equal(both,data.ru[key].both,key);
}
for (const id of html.matchAll(/byId\('(\w+)'\)/g)) assert.ok(html.includes('id="'+id[1]+'"'),id[1]);
assert.ok(!html.includes('/*RECORDS*/'));
assert.equal(new Set([...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1])).size,
             [...html.matchAll(/ id="([^"]+)"/g)].length);
console.log('Verified all 160 pairs under six methods and the follow-up tables.');
