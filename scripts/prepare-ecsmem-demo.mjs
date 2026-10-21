import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const root = fileURLToPath(new URL('../', import.meta.url));
const source = path.join(root, 'docs/qualitative_figure_data_2026-10-10/qualitative_cases.jsonl');
const cases = (await readFile(source, 'utf8')).trim().split('\n').map(JSON.parse);
const picked = [
  ['alps', cases.find(x => x.dataset === 'AlpsBench' && x.states.length >= 10), '条件化偏好与用户事实'],
  ['membench', cases.find(x => x.selection_label === 'state_update_success'), '事件地点与更新轨迹'],
  ['locomo', cases.find(x => x.dataset === 'LoCoMo'), '长期对话实体与事件'],
];
const examples = picked.map(([id, c, label]) => {
  if (!c?.states?.length) throw new Error(`Missing archived case ${id}`);
  return { id, name: label, dataset: c.dataset, source: `qualitative_cases.jsonl :: ${c.case_id} :: ${c.source_run}`,
    snapshot: { version: 1, sessionId: c.case_id, states: c.states, facts: c.facts || [] } };
});
const destination = path.join(root, 'ui/server/data/ecsmem/examples.json');
await mkdir(path.dirname(destination), { recursive: true });
await writeFile(destination, JSON.stringify(examples));
console.log(examples.map(x => ({ dataset: x.dataset, states: x.snapshot.states.length, session: x.snapshot.sessionId })));
