// Cosine similarity of the first text with each other text, by the same code as the page.
// Usage: node tools/compare.mjs "first text" "second text" ...
import fs from 'node:fs';
import { createRequire } from 'node:module';
const core = await createRequire(import.meta.url)('../build/web/core.js')();
const model = fs.readFileSync(new URL('../models/tiny.rvm', import.meta.url)), at = core._malloc(model.length);
core.HEAPU8.set(model, at); core._rv_load(at, model.length); core._free(at);
const d = core._rv_size(), embed = t => { const p = core.ccall('rv_embed', 'number', ['string'], [t]) / 4; return core.HEAPF32.slice(p, p + d); };
const [first, ...others] = process.argv.slice(2), v = embed(first);
console.log(`"${first}" [${[...v.slice(0, 6)].map(x => x.toFixed(3)).join(', ')}, ...]`);
for (const t of others) console.log(embed(t).reduce((s, x, i) => s + x * v[i], 0).toFixed(4), t);
