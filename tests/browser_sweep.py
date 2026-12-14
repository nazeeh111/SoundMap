"""Smoke-test the installed command's public demo in an offline Chromium page.

Usage: python tests/browser_sweep.py path/to/fresh-demo/index.html
The optional Playwright dependency is only needed for this browser check.
"""
from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright


def check(browser, path, width):
    page = browser.new_page(viewport=dict(width=width, height=900), offline=True, reduced_motion='reduce')
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    expect(page.get_by_role('heading', name='Compare frequency bands')).to_be_visible()
    expect(page.get_by_text('Synthetic two-tone demo.', exact=False)).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert page.locator('img').evaluate_all(
        'images => images.length === 2 && images.every(i => i.complete && i.naturalWidth > 0 && i.alt)')
    for href in page.locator('a').evaluate_all('links => links.map(a => a.getAttribute("href"))'):
        assert (path.parent / href).is_file(), href
    page.keyboard.press('Tab')
    expect(page.get_by_role('link', name='Sweep data (JSON)')).to_be_focused()
    page.keyboard.press('Tab')
    expect(page.locator('summary').first).to_be_focused()
    assert page.locator('summary').first.evaluate('s => getComputedStyle(s).outlineStyle !== "none"')
    page.keyboard.press('Enter')
    expect(page.get_by_text('Bin centers (Hz)', exact=False).first).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.keyboard.press('Tab')
    expect(page.get_by_role('link', name='Explore map for band 1')).to_be_focused()
    page.keyboard.press('Enter')
    page.wait_for_url('**/band-01/map.html')
    expect(page.get_by_text('Strongest grid point', exact=False).first).to_be_visible()
    assert not errors, errors
    page.close()
    print(f'Checked first result, files, expansion and map navigation at {width} px')


if __name__ == '__main__':
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(channel='chrome')
        try:
            for width in (320, 768, 1280):
                check(chromium, Path(sys.argv[1]).resolve(), width)
        finally:
            chromium.close()
