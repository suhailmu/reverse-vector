// The browser code must do exactly what the terminal code does: same guesses, same number of tests, same bits.
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
const core = await createRequire(import.meta.url)('../build/web/core.js')();
const model = fs.readFileSync('models/tiny.rvm'), at = core._malloc(model.length);
core.HEAPU8.set(model, at); core._rv_load(at, model.length); core._free(at);
const text = (name, types, ...args) => core.ccall(name, 'string', types, args), d = core._rv_size();
let started = performance.now();
core._rv_read_words(0, core._rv_words());
console.log(`  dictionary of ${core._rv_words()} words: ${((performance.now() - started) / 1000).toFixed(1)} seconds`);
const bits = new DataView(new ArrayBuffer(4)), hex = n => (n >>> 0).toString(16).padStart(8, '0'), raw = v => (bits.setFloat32(0, v), bits.getUint32(0));
let failed = 0, tests = 0; started = performance.now();
for (const [rule, generations, attempts, phrase] of [['change', 6, 2, 'he was born in london in 1984'], ['stay', 9, 2, 'please cancel my order and refund the money'], ['change', 30, 1, 'the train leaves at seven']]) {
  const target = core.ccall('rv_embed', 'number', ['string'], [phrase]) / 4;
  core.HEAPF32.copyWithin(core._rv_target() / 4, target, target + d);
  const lines = [];
  for (let i = 0; i < attempts; i++) {
    core._rv_begin(i, +(rule === 'stay'), 7319);
    for (let g = 1; g <= generations && !core._rv_over(i); g++) {
      const planned = core._rv_plan(i);
      let sign = 2166136261, from = 0, ran;
      while (ran = core._rv_test(i, 300)) {   // other chunks than in the terminal, same result
        const p = core._rv_results(i, from) / 4;
        for (const v of core.HEAPF32.slice(p, p + 3 * ran)) sign = Math.imul(sign ^ raw(v), 16777619);
        from += ran;
      }
      tests += from; core._rv_settle(i);
      // The place on the bullseye has to come from the test of the guess itself.
      for (let k = 0; k < from; k++) if (text('rv_test_text', ['number', 'number'], i, k) === text('rv_guess', ['number'], i)) {
        const r = core._rv_results(i, k) / 4, own = [...core.HEAPF32.slice(r + 1, r + 3)], p = core._rv_place(i) / 4;
        if (own.some((v, j) => v !== core.HEAPF32[p + j])) { failed++; console.log('  the place of the guess is not from its own test'); }
        break;
      }
      const guess = text('rv_guess', ['number'], i), width = core.HEAPF32[core.ccall('rv_write', 'number', ['string', 'number', 'number'], [guess, i, 7319]) / 4];
      lines.push(`${i} ${g} ${planned} ${hex(sign)} ${hex(raw(core._rv_likeness(i)))} ${hex(raw(width))} ${core._rv_found(i)}${core._rv_over(i)} ${guess}`);
    }
  }
  const native = execFileSync('build/trace', ['models/tiny.rvm', rule, generations, attempts, phrase], { encoding: 'utf8' }).trim().split('\n');
  const same = native.length === lines.length && native.every((l, i) => l === lines[i]);
  if (!same) { failed++; const i = native.findIndex((l, i) => l !== lines[i]); console.log('  terminal:', native[i], '\n  browser: ', lines[i]); }
  console.log(`  ${same ? 'same' : 'DIFFERENT'}: ${rule}, "${phrase}", ${lines.length} generations, last: ${lines.at(-1).split(' ').slice(7).join(' ')}`);
}
console.log(`test_wasm: ${failed ? 'FAILED' : 'ok'}, ${Math.round(tests / (performance.now() - started) * 1000)} tests per second`);
process.exit(failed ? 1 : 0);
