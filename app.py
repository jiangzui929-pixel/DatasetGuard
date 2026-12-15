from pathlib import Path
import hashlib
import json

import streamlit as st

from guard import Review, detect, export, key, load_review, metrics, read_jsonl, save_review


ROOT = Path(__file__).parent
REVIEW_PATH = ROOT / 'private_data' / 'reviews.json'

st.set_page_config(page_title='DatasetGuard | 数据质量工作台', page_icon='🛡️', layout='wide')
st.markdown("""
<style>
    :root { --ink: #172b4d; --muted: #64748b; --line: #e2e8f0; --accent: #176b87; }
    .stApp { background: #f5f7fa; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,247,250,.92); }
    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
    [data-testid="stMetric"] {
        background: #fff; border: 1px solid var(--line); border-radius: 12px;
        padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,.035);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    .hero { padding: 8px 0 18px; }
    .eyebrow { color: var(--accent); font-size: .76rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .hero h1 { margin: 4px 0; color: var(--ink); font-size: 2rem; }
    .hero p { color: var(--muted); margin: 0; }
    .side-brand { color: var(--ink); font-size: 1.25rem; font-weight: 750; padding: 10px 0 2px; }
    .side-sub { color: var(--muted); font-size: .82rem; padding-bottom: 18px; }
    .stButton > button, .stDownloadButton > button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="side-brand">🛡️ DatasetGuard</div><div class="side-sub">训练数据质量工作台</div>', unsafe_allow_html=True)
    st.subheader('数据来源')
    demo = st.checkbox('使用内置验收样例', value=True)
    uploads = []
    if not demo:
        uploads = [
            st.file_uploader('训练集 JSONL', type=['jsonl'], key='train_upload'),
            st.file_uploader('测试集 JSONL', type=['jsonl'], key='test_upload'),
        ]
    threshold = st.slider('候选相似度阈值', 0.0, 1.0, .35, .05)
    st.caption('低阈值会发现更多候选，也可能增加误报。')
    st.divider()
    st.caption('数据仅在本机处理；审核记录只保存样本 ID 和决策，不保存文本。')

if demo:
    raw = [(ROOT / 'samples' / f'{split}.jsonl').read_text(encoding='utf-8')
           for split in ('train', 'test')]
else:
    if not all(uploads):
        st.info('请在左侧上传训练集和测试集 JSONL 文件。')
        st.stop()
    try:
        raw = [file.getvalue().decode('utf-8-sig') for file in uploads]
    except UnicodeError:
        st.error('文件必须使用 UTF-8 编码。')
        st.stop()


@st.cache_data
def scan(raw_data, similarity_threshold):
    train_rows, test_rows = map(read_jsonl, raw_data)
    if len(train_rows) * len(test_rows) > 2_000_000:
        raise ValueError('首版限制：跨集合样本对不得超过 200 万。')
    return train_rows, test_rows, detect(train_rows, test_rows, similarity_threshold)


try:
    train, test, matches = scan(raw, threshold)
except ValueError as error:
    st.error(str(error))
    st.stop()

signature = hashlib.sha256(
    json.dumps([raw, threshold], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
).hexdigest()
if st.session_state.get('signature') != signature:
    try:
        st.session_state.review = load_review(REVIEW_PATH, signature)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.session_state.signature = signature
review = st.session_state.review

st.markdown("""
<div class="hero">
  <div class="eyebrow">DATA QUALITY · CROSS-SPLIT AUDIT</div>
  <h1>数据泄漏检查</h1>
  <p>识别训练集与测试集的重复及高相似样本，所有删除操作均需人工确认。</p>
</div>
""", unsafe_allow_html=True)

reviewed_count = sum(pair in review.decisions for pair in map(key, matches))
duplicate_count = sum(decision == 'duplicate' for decision in review.decisions.values())
keep_count = sum(decision == 'keep' for decision in review.decisions.values())
pending_count = max(0, len(matches) - reviewed_count)
metric_columns = st.columns(4)
for column, label, value in zip(
        metric_columns,
        ('训练样本', '测试样本', '待审核候选', '已确认重复'),
        (len(train), len(test), pending_count, duplicate_count)):
    column.metric(label, value)

if matches:
    progress = reviewed_count / len(matches)
    st.progress(progress, text=f'审核进度：{reviewed_count} / {len(matches)}')
else:
    st.success('当前阈值下未发现候选对。')


def persist_review(updated_review):
    try:
        save_review(REVIEW_PATH, signature, updated_review)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.session_state.review = updated_review


overview_tab, review_tab, export_tab = st.tabs(['总览', '人工审核', '导出'])
with overview_tab:
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader('本次扫描')
        st.write(f'**比较范围：** {len(train):,} × {len(test):,} = {len(train) * len(test):,} 个样本对')
        st.write(f'**相似度阈值：** {threshold:.2f}')
        st.write(f'**已标记保留：** {keep_count}')
        st.info('字符级 TF-IDF 与规范化精确匹配用于筛选候选，不代表语义等价。风险标记仅提示关键数字或条件词变化。')
    with right:
        st.subheader('审核概况')
        st.write(f'待审核 **{pending_count}** · 重复 **{duplicate_count}** · 保留 **{keep_count}**')
        if demo:
            with (ROOT / 'samples' / 'labels.json').open(encoding='utf-8') as file:
                truth = {tuple(pair) for pair in json.load(file)['duplicates']}
            universe = {(a['id'], b['id']) for a in train for b in test}
            st.caption('内置合成标注集评估')
            st.json(metrics({key(match) for match in matches}, truth, universe))

with review_tab:
    heading, actions = st.columns([3, 1])
    heading.subheader('候选样本审核')
    if actions.button('撤销最近操作', disabled=not review.history, use_container_width=True):
        updated = Review.from_dict(review.to_dict())
        updated.undo()
        persist_review(updated)
        st.rerun()

    filter_choice = st.selectbox('显示候选', ['全部', '待审核', '已确认重复', '已标记保留'], label_visibility='collapsed')
    filter_decision = {'待审核': None, '已确认重复': 'duplicate', '已标记保留': 'keep'}.get(filter_choice, 'all')
    visible_matches = [
        match for match in matches
        if filter_decision == 'all' or review.decisions.get(key(match)) == filter_decision
    ]
    if not visible_matches:
        st.caption('此筛选条件下没有候选。')

    for match in visible_matches:
        pair = key(match)
        decision = review.decisions.get(pair, 'pending')
        status = {'pending': '待审核', 'duplicate': '已确认重复', 'keep': '已标记保留'}[decision]
        title = f"{match['train_id']}  ↔  {match['test_id']}  ·  相似度 {match['score']:.2f}  ·  {status}"
        with st.expander(title, expanded=bool(match['risk'])):
            if match['risk']:
                st.warning('检测到数字或条件词差异，请特别核对样本含义。')
            train_column, test_column = st.columns(2)
            train_column.caption(f"训练集 · {match['train_source']}")
            train_column.write(match['train_text'])
            test_column.caption(f"测试集 · {match['test_source']}")
            test_column.write(match['test_text'])
            st.caption(f"判定线索：{match['reason']}")
            train_id = hashlib.sha1(json.dumps(pair, ensure_ascii=False).encode('utf-8')).hexdigest()
            duplicate_column, keep_column = st.columns(2)
            if duplicate_column.button('确认重复', key=f'duplicate_{train_id}', use_container_width=True):
                updated = Review.from_dict(review.to_dict())
                updated.set(pair, 'duplicate')
                persist_review(updated)
                st.rerun()
            if keep_column.button('标记保留', key=f'keep_{train_id}', use_container_width=True):
                updated = Review.from_dict(review.to_dict())
                updated.set(pair, 'keep')
                persist_review(updated)
                st.rerun()

with export_tab:
    st.subheader('清洗结果导出')
    st.write('仅移除至少一组样本对已被人工确认为重复的测试集记录。训练集和上传文件保持不变。')
    st.write(f'待审核候选：**{pending_count}** · 将移除测试样本：**{len({test_id for (train_id, test_id), decision in review.decisions.items() if decision == "duplicate"})}**')
    st.download_button(
        '下载清洗数据与审核清单',
        export(train, test, matches, review),
        'datasetguard_export.zip',
        'application/zip',
        use_container_width=True,
    )
    st.caption('ZIP 包含 train_clean.jsonl、test_clean.jsonl、changes.jsonl 和 summary.json。')
