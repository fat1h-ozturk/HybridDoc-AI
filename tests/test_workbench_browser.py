"""Optional real-browser regressions: install playwright and Chrome to run."""
from pathlib import Path
import json
import re
import os
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import pytest

pytest.importorskip("streamlit")
fitz = pytest.importorskip("pymupdf")
playwright = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]


def _chromium_executable():
    with playwright.sync_playwright() as driver:
        managed = driver.chromium.executable_path
    if Path(managed).is_file():
        return managed
    installed = shutil.which('google-chrome') or shutil.which('chromium')
    if installed:
        return installed
    pytest.skip('Install Chromium with: python -m playwright install chromium')


def _script_finished(frame):
    from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

    if not isinstance(frame, bytes):
        return False
    message = ForwardMsg()
    message.ParseFromString(frame)
    return (message.WhichOneof('type') == 'script_finished'
            and message.script_finished == ForwardMsg.FINISHED_SUCCESSFULLY)


class BrowserWorkbench:
    """Wait for the server round trip before using newly rendered controls."""

    def __init__(self, page, url, ready_text='Demo PDF'):
        self.page = page
        sockets = []
        page.on('websocket', lambda connection: sockets.append(connection))
        page.goto(url)
        playwright.expect(page.get_by_text(ready_text, exact=True)).to_be_visible()
        self.socket = next(socket for socket in sockets if '/_stcore/stream' in socket.url)

    def change(self, action):
        with self.socket.expect_event('framereceived', predicate=_script_finished, timeout=10000):
            action()
        playwright.expect(self.page.locator('[data-testid="stApp"]')).to_have_attribute(
            'data-test-script-state', 'notRunning')

    def select(self, label, option):
        control = self.page.get_by_role('combobox', name=label, exact=True)
        control.evaluate("""async el => {
            el.scrollIntoView({block: 'center', behavior: 'instant'});
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }""")
        # Wait for filtered options before selecting: Enter can otherwise commit
        # the previous highlighted option while the query is still updating.
        control.fill(option)
        control.press('ArrowDown')
        target = self.page.get_by_role('option', name=option, exact=True)
        playwright.expect(target).to_be_visible()
        self.change(target.click)
        self.page.keyboard.press('Escape')
        playwright.expect(control).to_have_value(option)

    def open_options(self, label):
        control = self.page.get_by_role('combobox', name=label, exact=True)
        # Drain queued ancestor scroll events before they can dismiss the popup.
        control.evaluate("""async el => {
            el.scrollIntoView({block: 'center', behavior: 'instant'});
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }""")
        control.fill('')
        # Use the focused input so viewport scrolling cannot dismiss a menu
        # between reading aria-expanded and clicking its toggle button.
        control.press('ArrowDown')
        playwright.expect(self.page.get_by_role('listbox')).to_be_visible()

    def click(self, text):
        self.change(lambda: self.page.get_by_text(text, exact=True).click())

    def enter_key(self, value):
        key = self.page.get_by_role('textbox', name='API anahtarı (yalnızca bu oturum)', exact=True)
        key.fill(value)
        self.change(lambda: key.press('Enter'))


@pytest.fixture
def answer_browser(tmp_path, request):
    chrome = _chromium_executable()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    requests = tmp_path / 'requests.jsonl'
    environment = {k: v for k, v in os.environ.items()
                   if k not in ('GROQ_API_KEY', 'GEMINI_API_KEY', 'OPENAI_API_KEY',
                                'HYBRIDDOC_GEMINI_MODELS', 'HYBRIDDOC_OPENAI_MODELS')}
    environment['HYBRIDDOC_BROWSER_REQUEST_LOG'] = str(requests)
    app = getattr(request, 'param', 'workbench')
    environment['HYBRIDDOC_BROWSER_APP'] = app
    with (tmp_path / 'server.log').open('w') as output:
        server = subprocess.Popen([
            sys.executable, '-m', 'streamlit', 'run', 'tests/browser_answer_fixture.py',
            '--server.address', '127.0.0.1', '--server.port', str(port),
            '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
            '--client.toolbarMode', 'minimal'], cwd=ROOT, env=environment,
            stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    with urlopen(url + '/_stcore/health', timeout=1) as response:
                        assert response.status == 200
                    break
                except (URLError, TimeoutError):
                    if server.poll() is not None or time.monotonic() >= deadline:
                        pytest.fail('Streamlit did not start: ' + (tmp_path / 'server.log').read_text())
                    time.sleep(.1)
            with playwright.sync_playwright() as driver:
                browser = driver.chromium.launch(executable_path=chrome, args=['--no-sandbox'])
                try:
                    page = browser.new_page(viewport={'width': 1440, 'height': 1100})
                    page.set_default_timeout(10000)
                    yield BrowserWorkbench(page, url, 'Örnek PDF' if app == 'assistant' else 'Demo PDF'), requests
                finally:
                    (tmp_path / 'browser-text.txt').write_text(page.locator('body').inner_text())
                    browser.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)


@pytest.mark.parametrize('provider,destination,host', [
    ('Groq API', 'Groq', 'api.groq.com'),
    ('Gemini API', 'Google', 'generativelanguage.googleapis.com'),
])
def test_cloud_answer_key_reset_and_safe_auth_error_in_browser(answer_browser, provider, destination, host):
    app, requests = answer_browser
    page = app.page
    def sent():
        return [json.loads(line) for line in requests.read_text().splitlines()] if requests.exists() else []

    app.click('Demo PDF')
    question = page.get_by_role('textbox', name='Soru / belge sözcükleri', exact=True)
    question.fill('source passages')
    app.change(lambda: question.press('Enter'))
    app.click('Kaynakları ara')
    app.click('Cevap üretimini etkinleştir')
    if provider == 'Gemini API':
        app.select('Sağlayıcı', provider)
        playwright.expect(page.get_by_role('link', name=f'Resmi {provider} anahtar sayfası', exact=True)).to_be_visible()
    app.open_options('Gönderilecek kaynaklar')
    app.change(lambda: page.get_by_role('option').first.click())
    page.keyboard.press('Escape')
    app.select('Onay türü', 'Tam pasajı kaynak olarak kullan')
    app.click('Gösterilen tam pasajı kaynak olarak onaylıyorum')
    playwright.expect(page.get_by_text('Bu tam pasajı kullanıcı onayladı; uygulama doğrulamadı. association=not_inferred korunur.', exact=True)).to_be_visible()
    key = page.get_by_role('textbox', name='API anahtarı (yalnızca bu oturum)', exact=True)
    playwright.expect(key).to_have_attribute('type', 'password')
    app.enter_key('fake-success-browser')
    playwright.expect(page.get_by_text('API yapılandırması hazır', exact=False)).to_be_visible()
    consent_text = f'Bu belge için önizlemedeki soru ve kaynakların {destination}’a gönderilmesine onay veriyorum.'
    consent = page.get_by_role('checkbox', name=consent_text, exact=True)
    generate = page.get_by_role('button', name='Cevap üret', exact=True)
    playwright.expect(consent).not_to_be_checked()
    playwright.expect(generate).to_be_disabled()
    assert sent() == []
    app.click(consent_text)
    playwright.expect(generate).to_be_enabled()
    assert sent() == []
    app.click('Cevap üret')
    answer = page.get_by_text('SİMÜLASYON: Kaynak pasajları belgeden tam alıntılardır.', exact=True)
    playwright.expect(answer).to_be_visible()
    assert len(sent()) == 1 and sent()[0]['host'] == host
    assert sent()[0]['question'] == 'source passages' and sent()[0]['sources'] == 1

    app.enter_key('fake-denied-browser')
    playwright.expect(answer).to_have_count(0)
    playwright.expect(consent).not_to_be_checked()
    playwright.expect(generate).to_be_disabled()
    assert len(sent()) == 1
    app.click(consent_text)
    app.click('Cevap üret')
    playwright.expect(page.get_by_text('API erişimi reddedildi.', exact=False)).to_be_visible()
    assert [entry['status'] for entry in sent()] == [200, 401]
    playwright.expect(page.get_by_text('raw provider error', exact=False)).to_have_count(0)

    other = 'Gemini API' if provider == 'Groq API' else 'Groq API'
    app.select('Sağlayıcı', other)
    playwright.expect(page.get_by_role('link', name=f'Resmi {other} anahtar sayfası', exact=True)).to_be_visible()
    playwright.expect(key).to_have_value('')
    playwright.expect(generate).to_be_disabled()
    app.enter_key('fake-clear-browser')
    app.click('Anahtarı temizle (ortam kullanımını da kapat)')
    playwright.expect(key).to_have_value('')
    playwright.expect(page.get_by_role('checkbox', name='Alan boşsa seçili sağlayıcının ortam anahtarını kullan', exact=True)).not_to_be_checked()
    assert len(sent()) == 2


def test_clear_demo_then_upload_uses_uploaded_document(tmp_path):
    chrome = _chromium_executable()
    upload = tmp_path / "replacement.pdf"
    with fitz.open() as document:
        document.new_page().insert_text((40, 70), "Replacement nebula document")
        document.save(upload)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "apps/workbench.py",
         "--server.address", "127.0.0.1", "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                with urlopen(f"{url}/_stcore/health", timeout=1) as response:
                    assert response.status == 200
                break
            except (URLError, TimeoutError):
                if server.poll() is not None or time.monotonic() >= deadline:
                    pytest.fail("Streamlit did not start")
                time.sleep(0.1)
        with playwright.sync_playwright() as driver:
            browser = driver.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
            try:
                page = browser.new_page()
                page.goto(url)
                page.get_by_text("Demo PDF", exact=True).click()
                playwright.expect(page.get_by_text("Dosya: workbench_demo.pdf", exact=False)).to_be_visible()
                page.get_by_role("button", name="Oturumu temizle", exact=True).click()
                playwright.expect(page.locator('input[type="file"]')).to_be_attached()
                playwright.expect(page.get_by_text("Dosya:", exact=False)).to_have_count(0)
                page.locator('input[type="file"]').set_input_files(upload)
                playwright.expect(page.get_by_text("Dosya: replacement.pdf | 1 sayfa", exact=True)).to_be_visible()
                playwright.expect(page.get_by_role("radio", name="PDF yükle", exact=True)).to_be_checked()
                playwright.expect(page.get_by_role("tabpanel", name="Tam sayfa metni").get_by_text(
                    "Replacement nebula document", exact=True)).to_be_visible()
            finally:
                browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)


@pytest.mark.parametrize('answer_browser', ['assistant'], indirect=True)
@pytest.mark.parametrize('provider,host', [('Gemini API', 'generativelanguage.googleapis.com'),
                                         ('OpenAI API', 'api.openai.com')])
def test_assistant_cloud_consent_success_and_key_reset_in_browser(answer_browser, provider, host):
    app, ledger = answer_browser
    page = app.page
    def sent():
        return [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    app.select('Cevap sağlayıcısı', provider)
    expected_model = 'gemini-3.5-flash-lite' if provider == 'Gemini API' else 'gpt-6-luna'
    playwright.expect(page.get_by_role('combobox', name='Bulut modeli', exact=True)).to_have_value(expected_model)
    key = page.get_by_role('textbox', name='API anahtarı · yalnızca bu oturum', exact=True)
    playwright.expect(key).to_have_attribute('type', 'password')
    question = page.get_by_role('textbox', name='Belgeye ne sormak istersiniz?', exact=True)
    question.fill('source passages')
    app.change(lambda: question.press('Enter'))
    app.click('Kaynakları bul')
    generate = page.get_by_role('button', name='Pasajları onayla ve cevapla', exact=True)
    playwright.expect(generate).to_be_disabled()
    key.fill('fake-success-browser')
    app.change(lambda: key.press('Enter'))
    playwright.expect(generate).to_be_disabled()
    consent = page.get_by_role('checkbox', name=re.compile('^Bu soru ve seçili tam pasajların'))
    assert sent() == []
    app.click(consent.get_attribute('aria-label'))
    playwright.expect(generate).to_be_enabled()
    assert sent() == []
    app.click('Pasajları onayla ve cevapla')
    answer = page.get_by_text('SİMÜLASYON: Kaynak pasajları belgeden tam alıntılardır.', exact=True)
    playwright.expect(answer).to_be_visible()
    assert len(sent()) == 1 and sent()[0]['host'] == host
    assert sent()[0]['question'] == 'source passages' and sent()[0]['sources'] == 1
    playwright.expect(page.get_by_role('button', name='Cevabı ve kaynakları indir', exact=True)).to_be_visible()
    key.fill('fake-denied-browser')
    app.change(lambda: key.press('Enter'))
    playwright.expect(answer).to_have_count(0)
    playwright.expect(consent).not_to_be_checked()
    playwright.expect(generate).to_be_disabled()
    app.click(consent.get_attribute('aria-label'))
    app.click('Pasajları onayla ve cevapla')
    playwright.expect(page.get_by_text('API erişimi reddedildi.', exact=False)).to_be_visible()
    assert [r['status'] for r in sent()] == [200, 401]
    playwright.expect(page.get_by_text('raw provider error', exact=False)).to_have_count(0)
    app.select('Cevap sağlayıcısı', 'Gemini API' if provider == 'OpenAI API' else 'OpenAI API')
    playwright.expect(key).to_have_value('')
    playwright.expect(consent).not_to_be_checked()
    playwright.expect(generate).to_be_disabled()
    page.screenshot(path=str(ledger.parent/'assistant-cloud.png'), full_page=True)
    assert len(sent()) == 2
