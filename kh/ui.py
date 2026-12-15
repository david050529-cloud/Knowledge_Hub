"""Streamlit interface for Knowledge Hub.

Run with ``kh web`` or ``streamlit run app.py``.  The page is intentionally
single-user and local: no analytics, login, or remote asset is required.
"""

from __future__ import annotations

import dataclasses
import html
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.components.v1 import html as component_html

from kh import __version__
from kh.config import create_default_files, load_settings
from kh.errors import KnowledgeHubError
from kh.graph import graph_stats, render_graph_html
from kh.library import Library

st.set_page_config(
    page_title="Knowledge Hub",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stToolbar"] { visibility: hidden; height: 0; }
    .stAppDeployButton { display: none; }
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
    .kh-subtitle { color: #475569; font-size: 0.95rem; }
    .kh-chip {
        display: inline-block; padding: 0.12rem 0.55rem; margin: 0.15rem 0.25rem 0.15rem 0;
        border-radius: 999px; background: #eef2ff; color: #3730a3; font-size: 0.8rem;
    }
    .kh-muted { color: #64748b; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _escape_markdown(value: Any) -> str:
    text = str(value or "")
    for char in "\\`*_{}[]()#+-.!|>":
        text = text.replace(char, "\\" + char)
    return text


def _authors_text(authors: list[str], limit: int = 4) -> str:
    if not authors:
        return "未知作者"
    shown = ", ".join(authors[:limit])
    return shown + (" et al." if len(authors) > limit else "")


def _show_ingest_results() -> None:
    results = st.session_state.get("ingest_results") or []
    if not results:
        return
    with st.expander("上次入库结果", expanded=False):
        for item in results:
            if item.get("error"):
                st.error(f"{item.get('original_filename') or item.get('path')}: {item['error']}")
            else:
                st.markdown(
                    f"**{_escape_markdown(item.get('title'))}**  "
                    f"`#{item.get('doc_id')}`  · {item.get('status')}  · "
                    f"分析 {item.get('analysis_status')} · 向量 {item.get('embedding_status')}"
                )
                for warning in item.get("warnings", []):
                    st.caption(f"注意：{warning}")


def _render_extraction(document: dict[str, Any]) -> None:
    extraction = document.get("extraction") or {}
    question = extraction.get("research_question")
    if question:
        st.markdown(f"**研究问题**  \n{question}")
    fields = [
        ("methods", "方法与实验"),
        ("datasets", "数据集"),
        ("metrics", "评估指标"),
        ("experiments", "实验与结果"),
        ("novelty", "创新点"),
        ("research_gap", "研究空白"),
        ("limitations", "局限性"),
        ("future_work", "未来工作"),
    ]
    for key, label in fields:
        values = extraction.get(key) or []
        if isinstance(values, str):
            values = [values]
        if not values:
            continue
        st.markdown(f"**{label}**")
        st.markdown("\n".join(f"- {value}" for value in values))
    if not any(extraction.get(key) for key, _ in fields) and not question:
        st.info("本篇没有结构化抽取字段；可以点击“重新分析”或使用 `kh reanalyze`。")
    with st.expander("查看原始 JSON"):
        st.json(extraction)


def _render_document(library: Library, document: dict[str, Any]) -> None:
    analysis_status = document.get("analysis_status")
    if analysis_status == "llm":
        st.caption("✨ 摘要与结构化字段由大模型生成，请人工复核关键事实。")
    elif analysis_status in {"heuristic", "heuristic_fallback"}:
        st.warning(
            "未使用大模型（或大模型调用失败），当前摘要由本地规则抽取。"
            + (f"\n\n原因：{document.get('analysis_error')}" if document.get("analysis_error") else "")
        )

    meta_bits = [
        str(part)
        for part in (
            document.get("year"),
            document.get("venue"),
            document.get("domain"),
            document.get("doi"),
        )
        if part
    ]
    if meta_bits:
        st.caption(" · ".join(meta_bits))
    st.markdown(f"**作者**：{_escape_markdown(_authors_text(document.get('authors') or []))}")
    tags = document.get("tags") or []
    if tags:
        st.markdown(
            "".join(f'<span class="kh-chip">{html.escape(str(tag))}</span>' for tag in tags),
            unsafe_allow_html=True,
        )
    embedding_status = document.get("embedding_status")
    if embedding_status and embedding_status not in {"ok"}:
        st.caption(f"向量状态：{embedding_status}")
    st.divider()
    st.markdown(document.get("summary_markdown") or "_暂无摘要_")
    st.divider()
    st.markdown("### 结构化分析")
    _render_extraction(document)

    with st.expander("文件与索引信息"):
        st.code(
            "\n".join(
                [
                    f"PDF: {document.get('source_path')}",
                    f"Markdown: {document.get('summary_path')}",
                    f"SHA-256: {document.get('sha256')}",
                    f"页数: {document.get('page_count')}",
                    f"分析状态: {analysis_status}",
                    f"向量模型: {document.get('embedding_model')}",
                ]
            ),
            language="text",
        )

    left, right = st.columns([1, 1])
    with left:
        st.download_button(
            "下载 Markdown 摘要",
            data=document.get("summary_markdown") or "",
            file_name=f"{document.get('id')}-{document.get('sha256', '')[:8]}.md",
            mime="text/markdown",
        )
    with right:
        if st.button("重新分析这篇文献", key=f"reanalyze-{document['id']}"):
            with st.spinner("正在重新分析，可能需要几十秒..."):
                try:
                    result = library.reanalyze(
                        int(document["id"]),
                        use_llm=library.settings.llm.provider != "mock",
                        use_embeddings=False,
                    )
                    st.success(f"已更新：{result.title}")
                    st.rerun()
                except KnowledgeHubError as exc:
                    st.error(f"重新分析失败：{exc}")


def _sidebar(library: Library) -> None:
    settings = library.settings
    with st.sidebar:
        st.markdown("## 📚 Knowledge Hub")
        st.caption(f"本地优先 · v{__version__}")
        try:
            stats = library.stats()
        except Exception:  # noqa: BLE001 - sidebar must still render
            stats = {"documents": 0, "chunks": 0, "internal_citations": 0}
        col1, col2 = st.columns(2)
        col1.metric("文献", stats["documents"])
        col2.metric("文本块", stats["chunks"])
        col1, col2 = st.columns(2)
        col1.metric("引用边", stats["internal_citations"])
        col2.metric("领域", stats.get("domains", 0))

        st.divider()
        st.markdown("#### 模型与隐私")
        llm_provider = settings.llm.provider
        if llm_provider == "mock":
            st.write("LLM：离线启发式（mock）")
        else:
            st.write(f"LLM：{llm_provider} · {settings.llm.model}")
            st.caption(f"地址：{settings.llm_endpoint.url}（{settings.llm_endpoint.label}）")
        st.write(f"Embedding：{settings.embedding.provider} · {settings.embedding.model}")
        st.caption(
            f"地址：{settings.embedding_endpoint.url or '离线'}（{settings.embedding_endpoint.label}）"
        )
        st.caption(
            f"远端 LLM 允许：{settings.privacy.allow_remote_llm} · "
            f"远端 Embedding 允许：{settings.privacy.allow_remote_embedding}"
        )
        if settings.uses_defaults:
            st.warning("未找到 config.toml，正在使用内置默认配置。")
        st.caption(f"配置：{settings.config_source or settings.config_path}")
        st.divider()
        st.caption(
            "默认仅允许本机地址。PDF、摘要和向量保存在本地 data 目录；"
            "只有你显式允许的模型或 embedding 服务会收到文本。"
        )


def main() -> None:
    try:
        settings = load_settings()
    except KnowledgeHubError as exc:
        st.error(f"配置加载失败：{exc}")
        st.stop()

    if settings.uses_defaults:
        st.warning("尚未找到 config.toml，当前使用内置默认配置。建议先运行 `kh init` 再按需修改。")
        if st.button("在当前目录生成配置模板"):
            files = create_default_files(Path.cwd())
            st.success("已生成：" + "、".join(path.name for path in files))
            st.rerun()

    for warning in settings.endpoint_warnings():
        st.warning(warning)

    try:
        library = Library(settings)
    except KnowledgeHubError as exc:
        st.error(f"无法初始化知识仓库：{exc}")
        st.stop()

    _sidebar(library)
    st.title("科研知识仓库")
    st.markdown(
        '<div class="kh-subtitle">本地保存 PDF、Markdown 摘要、结构化抽取、向量与引用网络；'
        "大模型与 embedding 后端可在配置中切换。</div>",
        unsafe_allow_html=True,
    )
    _show_ingest_results()

    ingest_tab, library_tab, search_tab, graph_tab = st.tabs(["入库", "文献库", "检索", "引用图谱"])

    with ingest_tab:
        st.markdown("### 导入 PDF")
        uploaded = st.file_uploader("选择一个或多个 PDF", type=["pdf"], accept_multiple_files=True)
        use_llm = st.checkbox(
            "使用大模型生成 Markdown 概要并抽取方法与实验",
            value=settings.llm.provider != "mock",
            disabled=settings.llm.provider == "mock",
            help="关闭后只运行本地规则抽取，不发送任何文本。",
        )
        use_embeddings = st.checkbox(
            "生成向量索引",
            value=True,
            help="向量化会使用配置中的 embedding 服务；离线哈希模式不会联网。",
        )
        if settings.llm.provider == "ollama":
            with st.expander("本机 Ollama 尚未准备？"):
                st.code(
                    "ollama pull qwen2.5:7b-instruct\nollama pull nomic-embed-text\n"
                    "# 修改 config.toml 中的 model / embedding.model 以匹配你拉取的模型",
                    language="powershell",
                )
        if st.button("开始入库", type="primary", disabled=not uploaded):
            results: list[dict[str, Any]] = []
            with st.status("正在处理 PDF...", expanded=True) as status:
                for file in uploaded or []:
                    st.write(f"- {file.name}")
                    try:
                        result = library.add_pdf_bytes(
                            file.getvalue(),
                            file.name,
                            use_llm=use_llm,
                            use_embeddings=use_embeddings,
                        )
                        results.append(dataclasses.asdict(result))
                    except Exception as exc:  # noqa: BLE001 - keep processing the remaining files
                        results.append({"original_filename": file.name, "error": str(exc)})
                        st.write(f"  失败：{exc}")
                status.update(label="入库流程结束", state="complete")
            st.session_state["ingest_results"] = results
            st.rerun()
        st.caption(
            "同一 PDF 按 SHA-256 去重。分析在后台请求模型，界面会等待；"
            "批量导入建议使用 CLI，后续可在此基础上升级任务队列。"
        )

    with library_tab:
        st.markdown("### 文献库")
        domains = library.get_domains()
        domain = st.selectbox("研究领域筛选", ["全部"] + domains)
        documents = library.list_documents(domain=None if domain == "全部" else domain, limit=1000)
        keyword = st.text_input("按标题筛选", key="library-filter")
        if keyword:
            documents = [d for d in documents if keyword.casefold() in str(d["title"]).casefold()]
        if not documents:
            st.info("还没有文献。在“入库”页上传 PDF，或运行 `kh add ./papers`。")
        else:
            options = {
                int(document["id"]): (
                    f"#{document['id']} · {document['title']}"
                    + (f" ({document['year']})" if document.get("year") else "")
                )
                for document in documents
            }
            doc_id = st.selectbox("选择文献查看", list(options), format_func=lambda value: options[value])
            document = library.get_document(doc_id)
            if document:
                _render_document(library, document)

    with search_tab:
        st.markdown("### 检索")
        with st.form("search-form"):
            query = st.text_area(
                "关键词或问题",
                placeholder="例如：哪些文献使用 Transformer 处理时序预测？",
                height=84,
            )
            col1, col2, col3 = st.columns([1.4, 1, 1])
            mode = col1.radio(
                "检索模式",
                ["hybrid", "keyword", "semantic"],
                format_func=lambda value: {
                    "hybrid": "混合（推荐）",
                    "keyword": "全文 FTS5",
                    "semantic": "语义向量",
                }[value],
                horizontal=True,
            )
            domain_filter = col2.selectbox("领域", ["全部"] + domains, key="search-domain")
            limit = col3.number_input("返回条数", min_value=1, max_value=50, value=10, step=1)
            year_col1, year_col2 = st.columns(2)
            year_from_text = year_col1.text_input("起始年份（可选）", placeholder="1990")
            year_to_text = year_col2.text_input("结束年份（可选）", placeholder="2030")
            submitted = st.form_submit_button("检索", type="primary")
        if submitted:
            st.session_state["search_result"] = None
            if not query.strip():
                st.error("请先输入检索词。")
            else:
                year_from: int | None = None
                year_to: int | None = None
                try:
                    year_from = int(year_from_text) if year_from_text.strip() else None
                    year_to = int(year_to_text) if year_to_text.strip() else None
                except ValueError:
                    st.error("年份必须是整数。")
                if year_from is not None and not 1800 <= year_from <= 2200:
                    st.error("起始年份应在 1800–2200 之间。")
                elif year_to is not None and not 1800 <= year_to <= 2200:
                    st.error("结束年份应在 1800–2200 之间。")
                elif year_from is not None and year_to is not None and year_from > year_to:
                    st.error("起始年份不能晚于结束年份。")
                else:
                    with st.spinner("正在检索..."):
                        try:
                            outcome = library.search(
                                query,
                                mode=mode,
                                limit=int(limit),
                                domain=None if domain_filter == "全部" else domain_filter,
                                year_from=year_from,
                                year_to=year_to,
                            )
                            st.session_state["search_result"] = outcome
                        except KnowledgeHubError as exc:
                            st.session_state["search_result"] = None
                            st.error(f"检索失败：{exc}")
        outcome = st.session_state.get("search_result")
        if outcome:
            for warning in outcome.warnings:
                st.warning(warning)
            if not outcome.results:
                st.info("没有找到结果。可以换用混合模式，或检查 embedding 与索引模型是否一致。")
            else:
                st.caption(f"{len(outcome.results)} 条结果 · 模式：{outcome.mode}")
                for index, result in enumerate(outcome.results, start=1):
                    with st.container(border=True):
                        st.markdown(f"#### {index}. {_escape_markdown(result.title)}")
                        meta = " · ".join(
                            str(part)
                            for part in (
                                result.year,
                                result.venue,
                                result.domain,
                            )
                            if part
                        )
                        if meta:
                            st.caption(meta)
                        st.caption(_authors_text(result.authors))
                        if result.tags:
                            st.caption("标签：" + " · ".join(result.tags))
                        if result.snippet:
                            st.write(result.snippet)
                        if result.chunk and result.chunk != result.snippet:
                            with st.expander("语义匹配片段"):
                                st.write(result.chunk)
                        with st.expander("结果来源"):
                            st.json(result.sources)

    with graph_tab:
        st.markdown("### 引用关系网络")
        st.caption("箭头 A → B 表示 A 引用了 B；节点越大表示在本库中被引越多；颜色区分研究领域。")
        include_external = st.checkbox("把未收录的参考文献也作为外部节点显示（可能很多）")
        if st.button("生成 / 刷新图谱", type="primary"):
            with st.spinner("正在构建引用网络..."):
                graph = library.graph(include_external=include_external)
                graph_html = render_graph_html(graph)
                stats = graph_stats(graph)
                st.session_state["graph_html"] = graph_html
                st.session_state["graph_stats"] = stats
        graph_html = st.session_state.get("graph_html")
        stats = st.session_state.get("graph_stats")
        if graph_html:
            if stats:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("节点", stats["nodes"])
                col2.metric("内部文献", stats["internal_documents"])
                col3.metric("边", stats["edges"])
                col4.metric("库内引用", stats["internal_citations"])
                for item in stats.get("top_cited", []):
                    st.caption(f"被引最多：{item['title']}（{item['cited_by']}）")
            component_html(graph_html, height=780, scrolling=True)
            st.download_button(
                "下载独立 HTML 图谱",
                data=graph_html,
                file_name="citation_graph.html",
                mime="text/html",
            )
        else:
            st.info("点击上方按钮生成图谱。生成的是单个 HTML 文件，vis-network 资源已内嵌，可离线打开。")

    st.divider()
    st.caption(
        "本地优先：数据目录、SQLite、向量与摘要文件都在本机。"
        "云端模型/embedding 只有在 config.toml 中显式允许后才会接收文献文本。"
    )


if __name__ == "__main__":
    main()
