// Opens a page in headless Chrome in real time: node drive.js CHROME URL WIDTH HEIGHT SCREENSHOT READY_EXPRESSION
const { spawn } = require('child_process'), fs = require('fs'), os = require('os'), path = require('path');
const [chrome, url, width, height, shot, ready] = process.argv.slice(2), home = fs.mkdtempSync(path.join(os.tmpdir(), 'chrome-'));
const p = spawn(chrome, ['--no-sandbox', '--remote-debugging-pipe', `--user-data-dir=${home}`, '--use-angle=swiftshader', '--enable-unsafe-swiftshader', 'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
let n = 0, rest = '';
const waiting = new Map();
const send = (method, params = {}, sessionId) => new Promise((ok, no) => { const id = ++n; waiting.set(id, [ok, no]); p.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + '\0'); });
p.stdio[4].on('data', d => {
  rest += d; let at;
  while ((at = rest.indexOf('\0')) >= 0) {
    const m = JSON.parse(rest.slice(0, at)); rest = rest.slice(at + 1);
    if (m.id) { const [ok, no] = waiting.get(m.id); waiting.delete(m.id); m.error ? no(new Error(m.error.message)) : ok(m.result); }
    else if (m.method === 'Runtime.exceptionThrown') console.log('EXCEPTION', m.params.exceptionDetails.text, m.params.exceptionDetails.exception?.description);
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') console.log('CONSOLE', JSON.stringify(m.params.args.map(a => a.value)));
  }
});
(async () => {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' }), { sessionId: s } = await send('Target.attachToTarget', { targetId, flatten: true });
  await send('Runtime.enable', {}, s); await send('Page.enable', {}, s);
  await send('Emulation.setDeviceMetricsOverride', { width: +width, height: +height, deviceScaleFactor: 1, mobile: +width < 500 }, s);
  await send('Page.navigate', { url }, s);
  const run = async e => (await send('Runtime.evaluate', { expression: e, returnByValue: true }, s)).result.value;
  const start = Date.now(); let done = false;
  while (!(done = await run(ready).catch(() => false)) && Date.now() - start < 100000) await new Promise(r => setTimeout(r, 200));
  await new Promise(r => setTimeout(r, 700));
  console.log(done ? 'ready' : 'TIMED OUT', 'after', ((Date.now() - start) / 1000).toFixed(1), 's');
  console.log(await run("document.getElementById('log')?.textContent || 'overflow ' + (document.documentElement.scrollWidth - document.documentElement.clientWidth)"));
  fs.writeFileSync(shot, Buffer.from((await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: +width < 1000 && !url.includes('test'), ...(+width < 1000 && !url.includes('test') ? { clip: { x: 0, y: 0, width: +width, height: await run('document.documentElement.scrollHeight'), scale: 1 } } : {}) }, s)).data, 'base64'));
  p.kill(); process.exit(done ? 0 : 1);
})().catch(e => { console.log('FAILED', e.message); p.kill(); process.exit(1); });
