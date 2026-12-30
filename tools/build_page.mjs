// Puts the compiled C++ and the model into the page, so that one file opens with a double click.
// Usage: node tools/build_page.mjs web/index.html build/web/core.js models/tiny.rvm web/dist/reverse-vector.html
import fs from 'node:fs';
const [, , page, core, model, output] = process.argv;
const fill = (html, tag, text) => {
  if (html.split(tag).length !== 2) throw new Error('not found exactly once: ' + tag);
  if (/<\/script|<!--/i.test(text)) throw new Error('this text would end the script tag');
  return html.replace(tag, () => tag.replace(/ src="[^"]*"/, '').replace('></script>', () => '>' + text + '</script>'));
};
let html = fs.readFileSync(page, 'utf8');
html = fill(html, '<script src="core.js" id="core"></script>', fs.readFileSync(core, 'utf8'));
html = fill(html, '<script type="text/plain" id="model"></script>', fs.readFileSync(model).toString('base64'));
fs.writeFileSync(output, html);
console.log(output, (fs.statSync(output).size / 1e6).toFixed(1) + ' MB');
