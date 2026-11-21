/* Optional local browser QA. Starts its own loopback app; npm install playwright
 * and its Chromium build in your development environment if not already present.
 * Screenshots and downloads go outside the deliverable by default.
 */
'use strict';
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { spawn } = require('node:child_process');

const PORT = Number(process.env.PHOTO_MEASURE_QA_PORT || 8765);
const BASE = process.env.PHOTO_MEASURE_QA_URL || `http://127.0.0.1:${PORT}`;
const OUTPUT = path.resolve(process.env.PHOTO_MEASURE_QA_OUTPUT || path.join(__dirname, '..', '..', 'vision-qa'));
const errors = [];
const results = [];

async function idle(page) {
  await page.waitForFunction(() => !document.body.classList.contains('busy'), { timeout: 30000 });
  const failed = await page.locator('#message').evaluate(el => el.classList.contains('error'));
  assert.equal(failed, false, await page.locator('#message').innerText());
}
async function click(page, selector) { await page.locator(selector).click(); await idle(page); }
async function noOverflow(page, label) {
  const size = await page.evaluate(() => ({ viewport: window.innerWidth, document: document.documentElement.scrollWidth }));
  assert.ok(size.document <= size.viewport + 1, `${label} horizontal overflow: ${JSON.stringify(size)}`);
}
async function statuses(page) {
  const values = await page.locator('.item-card .status').allTextContents();
  return values.reduce((counts, item) => { counts[item] = (counts[item] || 0) + 1; return counts; }, {});
}
async function exportReport(page, filename) {
  const downloadEvent = page.waitForEvent('download');
  await page.locator('#save-report').click();
  const download = await downloadEvent;
  assert.equal(download.suggestedFilename(), 'photo-measure-report.json');
  const destination = path.join(OUTPUT, filename);
  await download.saveAs(destination);
  const report = JSON.parse(await fs.readFile(destination, 'utf8'));
  assert.equal(report.schema_version, 'photo-measure-vision/1');
  assert.equal(report.review_required, true);
  return report;
}
function observe(page) {
  page.on('pageerror', error => errors.push(error.message));
}

(async () => {
  await fs.mkdir(OUTPUT, { recursive: true });
  let browser, server;
  try {
    if (!process.env.PHOTO_MEASURE_QA_URL) {
      server = spawn(process.env.CODEX_PRIMARY_RUNTIME_PYTHON || 'python3', ['-m', 'photo_measure_vision', 'serve', '--port', String(PORT)], { cwd: path.resolve(__dirname, '..'), stdio: 'ignore' });
      let healthy = false;
      for (let attempt = 0; attempt < 60; attempt++) {
        if (server.exitCode !== null) throw new Error('Local QA server exited before becoming healthy');
        try { healthy = (await fetch(BASE + '/health')).ok; } catch (_) { /* Wait for local bind. */ }
        if (healthy) break;
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      if (!healthy) throw new Error('Local QA server did not become healthy');
    }
    let executablePath = process.env.PHOTO_MEASURE_CHROMIUM;
    if (!executablePath) {
      try { await fs.access(chromium.executablePath()); executablePath = chromium.executablePath(); }
      catch (_) {
        try { await fs.access('/usr/bin/chromium'); executablePath = '/usr/bin/chromium'; }
        catch (_) { /* Let Playwright provide its missing-browser diagnostic. */ }
      }
    }
    browser = await chromium.launch({ headless: true, executablePath });
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, acceptDownloads: true });
    const page = await context.newPage(); observe(page);
    await page.goto(BASE, { waitUntil: 'networkidle' });
    assert.equal(await page.locator('#analyze').isDisabled(), true);
    await noOverflow(page, 'desktop initial');

    await click(page, '#demo');
    await click(page, '#analyze');
    assert.equal(await page.locator('.item-card').count(), 6);
    assert.deepEqual(await statuses(page), { 'peer consistent': 5, 'different': 1 });
    assert.equal(await page.locator('.item-card.flagged').count(), 1);
    await noOverflow(page, 'desktop compare');
    await page.screenshot({ path: path.join(OUTPUT, 'desktop-compare.png'), fullPage: true });
    results.push('Desktop still comparison: six objects, five consistent and one different.');

    await click(page, '[data-mode="measure"]');
    assert.equal(await page.locator('#save-report').isDisabled(), true);
    await click(page, '#analyze');
    const measurements = await page.locator('.measure-value').allTextContents();
    assert.equal(measurements.filter(value => value === '100.0 × 60.0 mm').length, 5);
    assert.equal(measurements.filter(value => value === '80.0 × 60.0 mm').length, 1);
    assert.deepEqual(await statuses(page), { measured: 6 });
    results.push('Measure mode: five 100.0 × 60.0 mm items, one 80.0 × 60.0 mm item.');

    await click(page, '#good-demo');
    await click(page, '#analyze');
    for (const id of ['item-001', 'item-002', 'item-003']) await page.locator(`[data-reference-id="${id}"]`).check();
    await page.locator('#reviewer').fill('Synthetic UI QA operator');
    await page.locator('#approve').check();
    await click(page, '#enroll');
    assert.equal(await page.locator('#bank-tag').innerText(), 'LOADED');
    assert.equal(await page.locator('#save-bank').isDisabled(), false);
    results.push('Reference workflow: independently approve three selected synthetic items and build a bank.');

    await click(page, '[data-mode="inspect"]');
    await click(page, '#demo');
    await click(page, '#analyze');
    assert.deepEqual(await statuses(page), { 'reference consistent': 5, 'suspected difference': 1 });
    const report = await exportReport(page, 'desktop-inspection-report.json');
    assert.equal(report.validation_status, 'synthetic');
    assert.deepEqual(report.summary.status_counts, { 'reference-consistent': 5, 'suspected-difference': 1 });
    await page.screenshot({ path: path.join(OUTPUT, 'desktop-inspect.png'), fullPage: true });
    results.push('Inspect mode: approved bank yields five reference-consistent items and one suspected difference; JSON export verified.');

    await click(page, '[data-mode="compare"]');
    await click(page, '#video-demo');
    await click(page, '#analyze');
    assert.equal(await page.locator('#frame').getAttribute('max'), '5');
    assert.deepEqual(await statuses(page), { 'peer consistent': 5, 'different': 1 });
    await page.locator('#frame').focus();
    await page.locator('#frame').press('End');
    await idle(page);
    await page.waitForFunction(() => document.querySelector('#frame-label').textContent === '2.50 s');
    const videoReport = await exportReport(page, 'desktop-video-report.json');
    assert.equal(videoReport.frames.length, 6);
    assert.equal(videoReport.tracks.length, 6);
    assert.ok(videoReport.tracks.every(track => track.observations === 6));
    await noOverflow(page, 'desktop video');
    await page.screenshot({ path: path.join(OUTPUT, 'desktop-video.png'), fullPage: true });
    results.push('Video mode: six sampled frames, six provisional tracks; frame slider reaches 2.50 seconds and export preserves six observations per track.');
    await context.close();

    const mobileContext = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, isMobile: true, hasTouch: true, acceptDownloads: true });
    const mobile = await mobileContext.newPage(); observe(mobile);
    await mobile.goto(BASE, { waitUntil: 'networkidle' });
    await noOverflow(mobile, 'mobile initial');
    await click(mobile, '#demo');
    await click(mobile, '#analyze');
    assert.deepEqual(await statuses(mobile), { 'peer consistent': 5, 'different': 1 });
    await noOverflow(mobile, 'mobile results');
    await mobile.screenshot({ path: path.join(OUTPUT, 'mobile-compare.png'), fullPage: true });
    await mobile.locator('.canvas-panel').screenshot({ path: path.join(OUTPUT, 'mobile-canvas.png') });
    results.push('Mobile 390 × 844: sample comparison and result cards work without horizontal overflow.');

    await mobile.locator('#file').setInputFiles(path.join(__dirname, '..', 'examples', 'batch_scene.png'));
    await idle(mobile);
    await mobile.locator('#comparable').check();
    await click(mobile, '#analyze');
    assert.deepEqual(await statuses(mobile), { 'peer consistent': 5, 'different': 1 });
    assert.equal((await mobile.locator('.measure-value').allTextContents()).filter(text => text.endsWith(' px')).length, 6);
    const uploaded = await exportReport(mobile, 'mobile-upload-report.json');
    assert.equal(uploaded.validation_status, 'unvalidated');
    assert.ok(uploaded.objects.every(object => object.metrics.width_m === undefined));
    results.push('Mobile file upload: photo input is analyzed in pixels until explicitly calibrated; upload is not mislabeled synthetic.');
    await mobileContext.close();

    assert.deepEqual(errors, [], `Browser JavaScript errors: ${errors.join('; ')}`);
    await fs.writeFile(path.join(OUTPUT, 'ui-validation.json'), JSON.stringify({ success: true, results, javascript_errors: errors, screenshots_directory: OUTPUT }, null, 2) + '\n');
    console.log(JSON.stringify({ success: true, checks: results, javascript_errors: errors, output: OUTPUT }, null, 2));
  } finally {
    if (browser) await browser.close();
    if (server) server.kill('SIGTERM');
  }
})().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
