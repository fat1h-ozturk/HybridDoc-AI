"""PDF assistant with explicit local or cloud generation. Run: python -m streamlit run apps/assistant.py"""
import hashlib
from pathlib import Path
import sys
import time

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import answers
from src.assistant import answer_export, reviewed_evidence
from src.workbench import open_upload

st.set_page_config(page_title='HybridDoc · PDF Asistanı', page_icon='📄', layout='wide')
st.html('''<style>
.block-container {max-width:1100px; padding-top:2rem;}
h1 {letter-spacing:-.05em; font-size:2.8rem !important;}
[data-testid="stSidebar"] {background:#f2f5f9;}
[data-testid="stSidebar"] h2 {font-size:1.25rem;}
.stButton button[kind="primary"] {background:#2563eb; border-color:#2563eb;}
</style>''')


def clear_answer():
    for key in ('assistant_answer', 'assistant_export', 'assistant_evidence', 'assistant_error'):
        st.session_state.pop(key, None)


def invalidate_answer():
    clear_answer()
    st.session_state['assistant_consent'] = False


def clear_credentials():
    invalidate_answer()
    st.session_state['assistant_api_key'] = ''
    st.session_state['assistant_use_env'] = False


def change_provider():
    clear_credentials()
    for key in ('assistant_model', 'assistant_gemini_model', 'assistant_openai_model'):
        st.session_state.pop(key, None)


def clear_search():
    invalidate_answer()
    for key in ('assistant_results', 'assistant_selected', 'assistant_search_question', 'assistant_elapsed'):
        st.session_state.pop(key, None)


with st.sidebar:
    st.markdown('## HybridDoc')
    st.caption('Yerel arama · seçtiğiniz modelle cevap')
    source = st.radio('Belge', ['Örnek PDF', 'PDF yükle'], key='assistant_source', on_change=clear_search)
    if source == 'PDF yükle':
        upload = st.file_uploader('PDF dosyası', type=['pdf'], max_upload_size=20,
                                  key=f"assistant_upload_{st.session_state.get('assistant_epoch', 0)}")
        name, data = (upload.name, upload.getvalue()) if upload else (None, None)
    else:
        name, data = 'workbench_demo.pdf', (ROOT/'sample_docs/workbench_demo.pdf').read_bytes()
    st.divider()
    st.markdown('### Cevap modeli')
    provider = st.selectbox('Cevap sağlayıcısı', ['Ollama', 'Gemini API', 'OpenAI API'],
                            key='assistant_provider', on_change=change_provider)
    cloud = provider != 'Ollama'
    api_key, key_ready = '', True
    try:
        models = (answers.ollama_models() if not cloud else
                  answers.gemini_models() if provider == 'Gemini API' else answers.openai_models())
        if not cloud:
            models.sort(key=lambda name: name != 'qwen3:1.7b')
        inventory_error = None
    except answers.AnswerError as exc:
        models, inventory_error = [], str(exc)
    model_key = {'Ollama': 'assistant_model', 'Gemini API': 'assistant_gemini_model',
                 'OpenAI API': 'assistant_openai_model'}[provider]
    model = st.selectbox('Bulut modeli' if cloud else 'Yerel model', models, index=0 if models else None,
                         placeholder='Henüz model hazır değil', key=model_key, on_change=invalidate_answer)
    if model != st.session_state.get('assistant_resolved_model'):
        invalidate_answer()
        st.session_state['assistant_resolved_model'] = model
    if cloud:
        destination = 'Google Gemini' if provider == 'Gemini API' else 'OpenAI'
        st.caption(f'{destination}: soru ve seçtiğiniz tam pasajlar yalnızca gönderim onayı ve cevapla düğmesiyle '
                   'bu sağlayıcıya gönderilir. API kullanımı ücret/kotaya tabidir; sohbet aboneliğinden ayrıdır.')
        st.text_input('API anahtarı · yalnızca bu oturum', type='password',
                      key='assistant_api_key', on_change=invalidate_answer)
        st.checkbox('Sunucunun ortam API anahtarını kullan', value=False,
                    key='assistant_use_env', on_change=invalidate_answer)
        st.button('API anahtarını temizle', key='assistant_clear_key', on_click=clear_credentials)
        st.caption('Anahtar oturum belleğinde tutulur; indirmelere eklenmez. Ortam anahtarı ayrıca etkinleştirilmelidir.')
        key_url = ('https://aistudio.google.com/apikey' if provider == 'Gemini API'
                   else 'https://platform.openai.com/api-keys')
        st.markdown(f'[Resmi API anahtarı sayfası]({key_url})')
        api_key = st.session_state.get('assistant_api_key', '')
        if not api_key and st.session_state.get('assistant_use_env', False):
            api_key = None
        try:
            resolved_key = answers.resolve_api_key(provider, api_key)
            key_fingerprint = hashlib.sha256(resolved_key.encode()).hexdigest()
        except answers.AnswerError as exc:
            key_ready, key_fingerprint = False, None
            st.info(str(exc))
        if key_fingerprint != st.session_state.get('assistant_key_fingerprint'):
            invalidate_answer()
            st.session_state['assistant_key_fingerprint'] = key_fingerprint
        if inventory_error:
            st.warning(inventory_error)
    else:
        if models:
            st.success('Yerel model hazır · API anahtarı gerekmez')
        else:
            st.warning('Yerel cevap modeli hazır değil')
            st.caption(inventory_error or 'Ollama içinde yerel bir model bulunamadı.')
            st.code('ollama serve\n# Ayrı terminalde:\nollama pull qwen3:1.7b', language='bash')
        st.button('Model durumunu yenile', key='assistant_refresh')
    with st.expander('Arama ayarları'):
        engine = st.selectbox('Arama yöntemi', ['hybrid', 'bm25', 'dense'],
            format_func=lambda x: {'hybrid': 'Hibrit · sözcük + anlam', 'bm25': 'BM25 · sözcük', 'dense': 'E5 · anlam'}[x],
            key='assistant_engine', on_change=clear_search)
        st.caption('Hibrit arama iki sıralamayı birleştirir. Kaynak sırası, cevap doğruluğu değildir.')
    if st.button('Oturumu temizle', key='assistant_clear', use_container_width=True):
        epoch = st.session_state.get('assistant_epoch', 0) + 1
        st.session_state.clear()
        st.session_state['assistant_epoch'] = epoch
        st.rerun()
    st.caption('PDF araması bu bilgisayarda yapılır. ' +
               ('Bulut cevabı için her gönderimi ayrıca onaylayın.' if cloud else 'Ollama ile soru ve pasajlar yerelde kalır.'))

st.title('Belgenize sorun.')
st.markdown('PDF’in içinden bulun. Kaynağını görün. Türkçe cevap alın.')
identity = (name, hashlib.sha256(data).hexdigest()) if data else None
if identity != st.session_state.get('assistant_identity'):
    clear_search()
    st.session_state.pop('assistant_doc', None)
    st.session_state.pop('assistant_load_error', None)
    st.session_state['assistant_identity'] = identity
    if data:
        try:
            with st.spinner('Belge okunuyor…'):
                st.session_state['assistant_doc'] = open_upload(name, data)
        except ValueError as exc:
            st.session_state['assistant_load_error'] = str(exc)
if st.session_state.get('assistant_load_error'):
    st.error(st.session_state['assistant_load_error'])
if 'assistant_doc' not in st.session_state:
    st.info('Soldan PDF’inizi yükleyin. En çok 20 MiB ve 200 sayfa.')
    st.stop()
doc = st.session_state['assistant_doc']
st.caption(f'{doc.file_name} · {len(doc.native_pages)} sayfa · Yerel çalışma')
if not any(p['text'].strip() for p in doc.native_pages):
    st.warning('Bu PDF’te okunabilir metin katmanı yok. Taranmış sayfalar için OCR gerekir; metin katmanı olan bir PDF yükleyin.')

question = st.text_input('Belgeye ne sormak istersiniz?', placeholder='Örneğin: Belgelerim buluta gönderiliyor mu?',
                         key='assistant_question', on_change=clear_search, max_chars=2000)
search = st.button('Kaynakları bul', type='primary', key='assistant_search', use_container_width=True)
if source == 'Örnek PDF' and not st.session_state.get('assistant_results'):
    st.caption('Demoda deneyin: “Belgelerim buluta gönderiliyor mu?” veya “Kaynak pasajları nasıl gösterilir?”')
if search:
    clear_search()
    started = time.monotonic()
    try:
        with st.spinner('Belgede aranıyor… İlk anlamsal arama modeli yüklerken biraz sürebilir.'):
            st.session_state['assistant_results'] = doc.search(question, engine=engine)
        st.session_state['assistant_search_question'] = question
        st.session_state['assistant_elapsed'] = time.monotonic() - started
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        if engine != 'bm25':
            st.info('Arama ayarlarından BM25 seçebilirsiniz. E5 hazırlığı: python -m src.embeddings.local_e5 --download')
answer_area = st.container()
results = st.session_state.get('assistant_results')
if results is not None:
    st.divider()
    if not results:
        st.info('Eşleşen pasaj bulunamadı. Farklı sözcükler deneyin veya tam sayfa metnini inceleyin.')
    else:
        evidence, omitted = answers.build_evidence(results)
        by_id = {item['id']: item for item in evidence}
        choices = [item['id'] for item in evidence if not answers.math_evidence_issue(item)]
        st.subheader('Cevabın kaynakları')
        st.caption(f"{len(results)} pasaj bulundu · {st.session_state['assistant_elapsed']:.1f} saniye. "
                   'Cevap için kullanılacak pasajları seçip aşağıda inceleyin.')
        selected = st.multiselect('Kullanılacak pasajlar', choices, default=choices[:1],
            format_func=lambda sid: f"Sayfa {by_id[sid]['page']} · {by_id[sid]['text'][:70]}",
            key='assistant_selected', on_change=invalidate_answer)
        crops_ready = True
        for n, item in enumerate(evidence, 1):
            if item['id'] not in selected:
                continue
            with st.container(border=True):
                st.markdown(f"**Kaynak {n} · Sayfa {item['page']}**")
                st.text(item['text'])
                if item.get('source_bbox'):
                    try:
                        st.image(doc.source_crop({'page_number': item['page'],
                            'source_context': {'bbox': item['source_bbox']}}),
                            caption=f"Özgün PDF kesiti · Sayfa {item['page']}")
                    except Exception:
                        crops_ready = False
                        st.warning('Kaynak görüntüsü açılamadı; bu kaynağı seçimden çıkarın.')
                else:
                    crops_ready = False
                    st.warning('Bu pasajın kaynak görüntüsü yok; cevaplamak için seçimden çıkarın.')
        if omitted or len(choices) < len(evidence):
            st.warning('Bazı pasajlar boyut veya formül kısıtları nedeniyle cevap seçimine alınmadı. Tam sayfa metni aşağıda açık.')
        st.caption('Düğmeye basarak gösterilen tam pasajların cevapta kullanılmasını onaylarsınız. '
                   'Bu onay, belirsiz etiket–değer ilişkilerini doğrulamaz; formüller çözülmez.')
        consent = False
        if cloud:
            with st.expander('Gönderilecek soru ve kaynak verisi'):
                try:
                    st.code(answers.request_preview(question, reviewed_evidence(results, question, selected)), language='json')
                except answers.AnswerError as exc:
                    st.info(str(exc))
            consent = st.checkbox(
                f'Bu soru ve seçili tam pasajların {destination} / {model} modeline gönderilmesini onaylıyorum.',
                key='assistant_consent', on_change=clear_answer)
            st.caption('Bu onay yalnızca mevcut soru, belge, kaynak seçimi ve model içindir. '
                       'Gönderim aşağıdaki cevapla düğmesine basıldığında yapılır.')
        if st.button('Pasajları onayla ve cevapla', type='primary', key='assistant_generate',
                     disabled=not (model and selected and crops_ready and (not cloud or (consent and key_ready))), use_container_width=True):
            clear_answer()
            try:
                selected_evidence = reviewed_evidence(results, question, selected)
                with st.spinner(f'{destination} cevap hazırlıyor…' if cloud else 'Yerel model cevap hazırlıyor…'):
                    if cloud:
                        answer = answers.generate_answer(provider, model, question, selected_evidence,
                                                         consent=consent, api_key=api_key)
                    else:
                        answer = answers.generate_answer('Ollama', model, question, selected_evidence)
                st.session_state['assistant_answer'] = answer
                st.session_state['assistant_evidence'] = selected_evidence
                st.session_state['assistant_export'] = answer_export(answer, selected_evidence, question, doc.file_name)
            except answers.AnswerError as exc:
                st.session_state['assistant_error'] = str(exc)
with answer_area:
    if st.session_state.get('assistant_error'):
        st.error(st.session_state['assistant_error'])
    if 'assistant_answer' in st.session_state:
        answer = st.session_state['assistant_answer']
        st.subheader('Cevap' if answer['status'] == 'answered' else 'Kaynaklar bu soru için yeterli değil')
        st.text(answer['answer'])
        for citation in answer['citations']:
            item = next(s for s in st.session_state['assistant_evidence'] if s['id'] == citation['source_id'])
            with st.expander(f"Alıntı · Sayfa {item['page']}", expanded=True):
                st.text(citation['quote'])
        st.caption('Alıntılar gönderilen metinle eşleştirildi. Cevabı kaynağıyla karşılaştırın.')
        st.download_button('Cevabı ve kaynakları indir', st.session_state['assistant_export'],
                           file_name='hybriddoc-cevap.md', mime='text/markdown')
with st.expander('Belgenin tam metnini incele'):
    page = st.selectbox('Sayfa', range(1, len(doc.native_pages)+1), key='assistant_page')
    st.text(doc.native_pages[page-1]['text'] or 'Bu sayfada native metin yok.')
    st.download_button('Tüm sayfa metinlerini indir', doc.native_export(), file_name='belge-metni.txt')
