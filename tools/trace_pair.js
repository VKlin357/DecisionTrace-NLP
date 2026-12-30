/* Replay the reply-link experiment with live rules and saved H100 choice scores. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const tracker = require('../web/engine.js');
const read = file => fs.readFileSync(path.resolve(__dirname, '..', file), 'utf8');
const rows = read('data/routing.jsonl').trim().split(/\r?\n/).map(line => JSON.parse(line));
const choiceRuns = JSON.parse(read('results/extension/routing.json'));
const rules = JSON.parse(read('results/v2/routing_control.json'));
const totals = JSON.parse(read('results/v2/ru.json')).routing;
const qwen = JSON.parse(read('results/extension/summary.json')).qwen.routing;
const selected = Number(process.argv[2] ?? 1);
assert.equal(rows.length, 320);
if (!Number.isInteger(selected) || selected < 1 || selected > rows.length / 2 || process.argv.length > 3) {
  console.error('Укажите номер пары от 1 до 160. Например, node tools/trace_pair.js 1');
  process.exit(2);
}

function decode(record, id) {
  const {choices, logits} = record;
  assert.equal(record.id, id);
  assert.ok(logits.length > 0 && logits.length === choices.length && logits.every(Number.isFinite));
  return choices[logits.indexOf(Math.max(...logits))];
}

const methods = ['rules', 'frozen', 'lora'];
const labels = {rules:'Правила', frozen:'Qwen3-8B', lora:'Qwen3-8B + LoRA'};
const modes = ['flat', 'routing'];
const correct = new Map();
for (const mode of modes) {
  for (const method of methods) correct.set(mode + method, {answers:0, pairs:0});
  for (const method of ['frozen', 'lora']) assert.equal(choiceRuns[mode][method].length, rows.length);
}
const noLinks = turns => turns.map(turn => ({...turn, reply:0}));
function predict(row, index, mode) {
  const {people, topics, turns, id, focus} = row;
  const flat = mode === 'flat';
  const input = {people, topics, turns:flat ? noLinks(turns) : turns};
  const live = tracker.predict(input, null, 'rule').state[focus];
  const saved = rules[flat ? 'rules_flat' : 'rules'][index];
  assert.equal(saved.id, id);
  assert.deepEqual(live, saved.state[focus], id);
  const runs = choiceRuns[mode];
  assert.deepEqual(runs.frozen[index].choices, runs.lora[index].choices);
  return {rules:live.value, frozen:decode(runs.frozen[index],id), lora:decode(runs.lora[index],id)};
}

function showPair(pair, gold, predictions) {
  const [a,b] = pair;
  const [task,field] = a.focus.split('.');
  console.log('Пара ' + selected + ' · ' + task + ' · ' + (field === 'owner' ? 'исполнитель' : 'срок'));
  a.turns.forEach((turn,i) => {
    const right = b.turns[i].reply;
    const link = turn.reply === right ? '' : '   [А → ' + turn.reply + ', Б → ' + right + ']';
    console.log((i+1) + '. ' + turn.speaker + ' — ' + turn.text + link);
  });
  const print = (title, items) => console.log(title + '   ' + items.map(v => v ?? 'нет решения').join(' / '));
  console.log('\nОтветы в порядке А / Б');
  print('Эталон', gold);
  print('Номера реплик', pair.map(row => row.gold[row.focus].support.join(' + ')));
  for (const method of methods) {
    for (const mode of modes) {
      print(labels[method] + (mode === 'flat' ? ' без ссылок' : ' со ссылками'),
            predictions[mode].map(row => row[method]));
    }
  }
}

for (let i=0; i<rows.length; i+=2) {
  const pair = rows.slice(i,i+2);
  const [a,b] = pair;
  assert.equal(a.pair,b.pair);
  assert.equal(a.focus,b.focus);
  assert.deepEqual(noLinks(a.turns),noLinks(b.turns));
  assert.notDeepEqual(a.turns,b.turns);
  const gold = pair.map(row => row.gold[row.focus].value);
  assert.notEqual(gold[0],gold[1]);
  const predictions = {};
  for (const mode of modes) {
    const results = pair.map((row,j) => predict(row,i+j,mode));
    predictions[mode] = results;
    if (mode === 'flat') assert.deepEqual(results[0],results[1]);
    for (const method of methods) {
      const hits = results.filter((result,j) => result[method] === gold[j]).length;
      const sum = correct.get(mode + method);
      sum.answers += hits;
      sum.pairs += Number(hits === 2);
    }
  }
  if (i/2 + 1 === selected) showPair(pair, gold, predictions);
}

console.log('\nОбе версии решены верно, пар из 160 · без ссылок → со ссылками');
for (const method of methods) {
  const flat = correct.get('flat' + method);
  const linked = correct.get('routing' + method);
  const target = method === 'rules'
    ? [totals.rules_flat.focus, totals.rules.focus, totals.rules.both]
    : [qwen[method].flat_correct, qwen[method].correct, qwen[method].both];
  assert.deepEqual([flat.answers,linked.answers,linked.pairs],target);
  assert.equal(flat.pairs,0);
  console.log(labels[method] + '   ' + flat.pairs + ' → ' + linked.pairs);
}
console.log('Правила пересчитаны. Ответы Qwen восстановлены по сохранённым оценкам вариантов на H100.');
