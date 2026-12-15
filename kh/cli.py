"""Command-line entry points for Knowledge Hub."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    create_default_files,
    load_settings,
)
from .errors import KnowledgeHubError
from .graph import graph_to_json, write_graph_html
from .library import Library, discover_pdfs

logger = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    return str(value)


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))


def _load_library(args: argparse.Namespace) -> Library:
    settings = load_settings(args.config or getattr(args, "global_config", None))
    return Library(settings)


def _configure_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def build_parser() -> argparse.ArgumentParser:
    config_parent = argparse.ArgumentParser(add_help=False)
    config_parent.add_argument("--config", metavar="PATH", help="指定 config.toml")

    parser = argparse.ArgumentParser(
        prog="kh",
        description="本地优先、LLM 辅助的科研文献知识仓库",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "开始使用：\n"
            "  kh init\n"
            "  kh doctor\n"
            "  kh add ./papers --recursive\n"
            "  kh search \"Transformer 时序\"\n"
            "  kh web\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", dest="global_config", metavar="PATH", help="指定 config.toml")
    parser.add_argument("--debug", action="store_true", help="显示调试日志和异常堆栈")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init",
        parents=[config_parent],
        help="在当前目录生成 config.toml 与 taxonomy.toml",
    )
    init_parser.add_argument("directory", nargs="?", default=".", help="目标目录（默认当前目录）")
    init_parser.add_argument("--force", action="store_true", help="覆盖已有配置文件")
    init_parser.set_defaults(func=cmd_init)

    add_parser = subparsers.add_parser(
        "add",
        aliases=["ingest"],
        parents=[config_parent],
        help="导入 PDF 并执行解析、摘要、分块和索引",
    )
    add_parser.add_argument("paths", nargs="+", help="PDF 文件或目录")
    add_parser.add_argument("--recursive", action="store_true", help="递归扫描目录中的 PDF")
    add_parser.add_argument("--no-llm", action="store_true", help="不调用大模型，只做本地摘要")
    add_parser.add_argument("--no-embed", action="store_true", help="不生成向量索引")
    add_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出结果")
    add_parser.set_defaults(func=cmd_add)

    list_parser = subparsers.add_parser(
        "list",
        aliases=["ls"],
        parents=[config_parent],
        help="列出文献",
    )
    list_parser.add_argument("--domain", help="按研究领域筛选")
    list_parser.add_argument("--limit", type=int, default=100, help="最多显示条数")
    list_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出结果")
    list_parser.set_defaults(func=cmd_list)

    show_parser = subparsers.add_parser(
        "show",
        parents=[config_parent],
        help="查看单篇文献的摘要与结构化分析",
    )
    show_parser.add_argument("doc_id", type=int)
    show_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    show_parser.add_argument("--full", action="store_true", help="JSON 输出中同时包含全文")
    show_parser.set_defaults(func=cmd_show)

    search_parser = subparsers.add_parser(
        "search",
        parents=[config_parent],
        help="全文 / 向量 / 混合检索",
    )
    search_parser.add_argument("query", help="检索词或自然语言问题")
    search_parser.add_argument(
        "--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid", help="检索模式"
    )
    search_parser.add_argument("--limit", type=int, help="返回条数")
    search_parser.add_argument("--domain", help="按研究领域筛选")
    search_parser.add_argument("--year-from", type=int, help="起始年份")
    search_parser.add_argument("--year-to", type=int, help="结束年份")
    search_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    search_parser.set_defaults(func=cmd_search)

    graph_parser = subparsers.add_parser(
        "graph",
        parents=[config_parent],
        help="生成引用关系交互式 HTML 图",
    )
    graph_parser.add_argument("--out", help="输出 HTML 路径（默认 data/exports/citation_graph.html）")
    graph_parser.add_argument("--include-external", action="store_true", help="把库外未匹配参考文献也画入图中")
    graph_parser.add_argument("--open", action="store_true", help="生成后打开浏览器")
    graph_parser.add_argument("--json", action="store_true", dest="as_json", help="同时输出图数据 JSON")
    graph_parser.set_defaults(func=cmd_graph)

    reindex_parser = subparsers.add_parser(
        "reindex",
        parents=[config_parent],
        help="重建 FTS 索引和/或当前 embedding 模型向量",
    )
    reindex_group = reindex_parser.add_mutually_exclusive_group()
    reindex_group.add_argument("--fts-only", action="store_true", help="只重建 SQLite FTS5")
    reindex_group.add_argument("--embeddings-only", action="store_true", help="只重建向量")
    reindex_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    reindex_parser.set_defaults(func=cmd_reindex)

    reanalyze_parser = subparsers.add_parser(
        "reanalyze",
        parents=[config_parent],
        help="重新分析已有文献（不重新解析 PDF）",
    )
    reanalyze_parser.add_argument("doc_ids", nargs="*", type=int, help="文献 ID；省略时配合 --all")
    reanalyze_parser.add_argument("--all", action="store_true", help="重新分析全部文献")
    reanalyze_parser.add_argument("--no-llm", action="store_true", help="使用本地摘要")
    reanalyze_parser.add_argument("--embed", action="store_true", help="同时重建这些文献的向量")
    reanalyze_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    reanalyze_parser.set_defaults(func=cmd_reanalyze)

    resolve_parser = subparsers.add_parser(
        "resolve",
        parents=[config_parent],
        help="重新解析并匹配参考文献",
    )
    resolve_parser.set_defaults(func=cmd_resolve)

    doctor_parser = subparsers.add_parser(
        "doctor",
        parents=[config_parent],
        help="检查配置、依赖和数据状态",
    )
    doctor_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    doctor_parser.set_defaults(func=cmd_doctor)

    web_parser = subparsers.add_parser(
        "web",
        parents=[config_parent],
        help="启动本地 Streamlit 界面",
    )
    web_parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机）")
    web_parser.add_argument("--port", type=int, default=8501, help="端口")
    web_parser.add_argument("--no-browser", action="store_true", help="只启动服务，不自动打开浏览器")
    web_parser.set_defaults(func=cmd_web)

    stats_parser = subparsers.add_parser(
        "stats",
        parents=[config_parent],
        help="显示文献库统计",
    )
    stats_parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    stats_parser.set_defaults(func=cmd_stats)

    return parser


def cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.directory).expanduser().resolve()
    created = create_default_files(target, overwrite=args.force)
    settings = load_settings(config_path=target / "config.toml", cwd=target)
    settings.ensure_directories()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    for path, state in created.items():
        action = "已生成" if state == "created" else "已存在（未覆盖）"
        print(f"{action}: {path}")
    print(f"数据目录: {settings.data_dir}")
    print("下一步：按需编辑 config.toml 和 taxonomy.toml，然后运行 `kh doctor`。")
    if settings.uses_defaults:
        print("警告：未能读取配置，当前使用内置默认值。", file=sys.stderr)
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    library = _load_library(args)
    try:
        paths = discover_pdfs(args.paths, recursive=args.recursive)
    except KnowledgeHubError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    if not paths:
        print("没有找到 PDF 文件。", file=sys.stderr)
        return 2

    outcomes: list[dict[str, Any]] = []
    failed = False
    for path in paths:
        print(f"处理 {path} ...")
        try:
            result = library.add_pdf(
                path,
                use_llm=not args.no_llm,
                use_embeddings=not args.no_embed,
            )
            outcomes.append(dataclasses.asdict(result))
            print(
                f"  [{result.status}] #{result.doc_id} {result.title}\n"
                f"  分析: {result.analysis_status} · 向量: {result.embedding_status}"
            )
            for warning in result.warnings:
                print(f"  注意: {warning}", file=sys.stderr)
        except KnowledgeHubError as exc:
            failed = True
            outcomes.append({"path": str(path), "status": "failed", "error": str(exc)})
            print(f"  失败: {exc}", file=sys.stderr)
        except Exception as exc:
            failed = True
            outcomes.append({"path": str(path), "status": "failed", "error": str(exc)})
            print(f"  失败（内部错误）: {exc}", file=sys.stderr)
            if args.debug:
                logger.exception("导入失败")
    if args.as_json:
        _print_json(outcomes)
    return 1 if failed else 0


def cmd_list(args: argparse.Namespace) -> int:
    library = _load_library(args)
    documents = library.list_documents(domain=args.domain, limit=args.limit)
    if args.as_json:
        _print_json(documents)
        return 0
    if not documents:
        print("文献库为空。")
        return 0
    for document in documents:
        authors = ", ".join((document.get("authors") or [])[:3])
        suffix = " et al." if len(document.get("authors") or []) > 3 else ""
        fields = " · ".join(
            str(part)
            for part in (
                document.get("year"),
                document.get("domain"),
                document.get("analysis_status"),
            )
            if part
        )
        print(f"[{document['id']}] {document['title']}")
        if authors:
            print(f"     {authors}{suffix}")
        if fields:
            print(f"     {fields}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    library = _load_library(args)
    document = library.get_document(args.doc_id)
    if not document:
        print(f"文献不存在：{args.doc_id}", file=sys.stderr)
        return 2
    if args.as_json:
        payload = dict(document)
        if not args.full:
            payload.pop("full_text", None)
        _print_json(payload)
    else:
        print(document.get("summary_markdown") or "(暂无摘要)")
        print("\n---")
        print(f"分析状态: {document.get('analysis_status')}")
        if document.get("analysis_error"):
            print(f"分析提示: {document.get('analysis_error')}")
        print(f"向量状态: {document.get('embedding_status')}")
        print(f"文件: {document.get('source_path')}")
        if document.get("summary_path"):
            print(f"摘要文件: {document.get('summary_path')}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    library = _load_library(args)
    try:
        outcome = library.search(
            args.query,
            mode=args.mode,
            limit=args.limit,
            domain=args.domain,
            year_from=args.year_from,
            year_to=args.year_to,
        )
    except KnowledgeHubError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    if args.as_json:
        _print_json(dataclasses.asdict(outcome))
    else:
        for warning in outcome.warnings:
            print(f"注意: {warning}", file=sys.stderr)
        if not outcome.results:
            print("没有找到相关文献。")
            return 0
        for index, result in enumerate(outcome.results, start=1):
            authors = ", ".join(result.authors[:3])
            if len(result.authors) > 3:
                authors += " et al."
            meta = " · ".join(
                str(part) for part in (result.year, result.domain, result.sources.get("rrf")) if part
            )
            print(f"[{index}] {result.title}")
            if authors:
                print(f"    {authors}")
            if meta:
                print(f"    {meta}")
            if result.snippet:
                print(f"    {result.snippet[:700]}")
    if args.as_json and outcome.warnings:
        for warning in outcome.warnings:
            print(f"注意: {warning}", file=sys.stderr)
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    library = _load_library(args)
    graph = library.graph(include_external=args.include_external)
    output = Path(args.out) if args.out else library.settings.export_dir / "citation_graph.html"
    write_graph_html(graph, output)
    stats = library.graph_stats(include_external=args.include_external)
    if args.as_json:
        _print_json({"output": str(output.resolve()), "graph": graph_to_json(graph)})
    else:
        print(f"已生成引用图: {output.resolve()}")
        print(
            f"节点 {stats['nodes']} · 内部文献 {stats['internal_documents']} · "
            f"边 {stats['edges']} · 库内引用 {stats['internal_citations']}"
        )
        for item in stats.get("top_cited", []):
            print(f"  被引最多: {item['title']} ({item['cited_by']})")
    if args.open:
        webbrowser.open(output.resolve().as_uri())
    return 0


def cmd_reindex(args: argparse.Namespace) -> int:
    library = _load_library(args)
    rebuild_fts = not args.embeddings_only
    rebuild_vectors = not args.fts_only
    result: dict[str, Any] = {}
    if rebuild_fts:
        result["fts_documents"] = library.rebuild_fts()
    if rebuild_vectors:
        result["embeddings"] = library.reembed_all()
    if args.as_json:
        _print_json(result)
    else:
        if rebuild_fts:
            print(f"FTS 已重建：{result['fts_documents']} 篇文献")
        if rebuild_vectors:
            embedding_result = result["embeddings"]
            print(
                f"向量已重建：{embedding_result['documents']} 篇 / "
                f"{embedding_result['chunks']} 块 · 失败 {embedding_result['failed']}"
            )
            for warning in embedding_result.get("warnings", []):
                print(f"注意: {warning}", file=sys.stderr)
    embedding_result = result.get("embeddings") or {}
    return 1 if embedding_result.get("failed") else 0


def cmd_reanalyze(args: argparse.Namespace) -> int:
    library = _load_library(args)
    doc_ids = args.doc_ids
    if args.all:
        doc_ids = [int(item["id"]) for item in library.list_documents(limit=100000)]
    if not doc_ids:
        print("请提供文献 ID，或使用 --all。", file=sys.stderr)
        return 2

    outcomes: list[dict[str, Any]] = []
    failed = False
    for doc_id in doc_ids:
        print(f"重新分析 #{doc_id} ...")
        try:
            result = library.reanalyze(
                doc_id,
                use_llm=not args.no_llm,
                use_embeddings=args.embed,
            )
            outcomes.append(dataclasses.asdict(result))
            print(
                f"  {result.title}\n  分析: {result.analysis_status} · 向量: {result.embedding_status}"
            )
            for warning in result.warnings:
                print(f"  注意: {warning}", file=sys.stderr)
        except KnowledgeHubError as exc:
            failed = True
            outcomes.append({"doc_id": doc_id, "status": "failed", "error": str(exc)})
            print(f"  失败: {exc}", file=sys.stderr)
    if args.as_json:
        _print_json(outcomes)
    return 1 if failed else 0


def cmd_resolve(args: argparse.Namespace) -> int:
    library = _load_library(args)
    print(json.dumps(library.resolve_references(), ensure_ascii=False, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    library = _load_library(args)
    stats = library.stats()
    if args.as_json:
        _print_json(stats)
    else:
        print(f"文献: {stats['documents']}")
        print(f"文本块: {stats['chunks']}")
        print(f"参考文献条目: {stats['references']}")
        print(f"库内引用边: {stats['internal_citations']}")
        print(f"研究领域: {stats['domains']}")
        for model in stats.get("embedding_models", []):
            print(f"向量模型: {model['model']} ({model['n']} chunks)")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    settings = load_settings(args.config or getattr(args, "global_config", None))
    library = Library(settings)
    stats = library.stats()
    warnings = settings.endpoint_warnings()
    checks: dict[str, Any] = {
        "config": str(settings.config_source or settings.config_path),
        "uses_defaults": settings.uses_defaults,
        "data_dir": str(settings.data_dir),
        "database": str(settings.database_path),
        "documents": stats["documents"],
        "chunks": stats["chunks"],
        "references": stats["references"],
        "internal_citations": stats["internal_citations"],
        "taxonomy_labels": library.taxonomy,
        "llm_provider": settings.llm.provider,
        "llm_model": settings.llm.model,
        "llm_endpoint": settings.llm_endpoint.url,
        "llm_scope": settings.llm_endpoint.label,
        "embedding_provider": settings.embedding.provider,
        "embedding_model": settings.embedding.model,
        "embedding_endpoint": settings.embedding_endpoint.url,
        "embedding_scope": settings.embedding_endpoint.label,
        "allow_remote_llm": settings.privacy.allow_remote_llm,
        "allow_remote_embedding": settings.privacy.allow_remote_embedding,
        "faiss_installed": _module_available("faiss"),
        "streamlit_installed": _module_available("streamlit"),
        "warnings": warnings,
    }
    if args.as_json:
        _print_json(checks)
    else:
        print(f"配置: {checks['config']}")
        if settings.uses_defaults:
            print("  (使用内置默认配置；建议先运行 kh init)")
        print(f"数据目录: {checks['data_dir']}")
        print(f"文献/文本块/引用: {stats['documents']} / {stats['chunks']} / {stats['references']}")
        print(f"分类标签: {', '.join(library.taxonomy)}")
        print(
            f"LLM: {settings.llm.provider} {settings.llm.model} "
            f"[{settings.llm_endpoint.label}] {settings.llm_endpoint.url or 'offline'}"
        )
        print(
            f"Embedding: {settings.embedding.provider} {settings.embedding.model} "
            f"[{settings.embedding_endpoint.label}] {settings.embedding_endpoint.url or 'offline'}"
        )
        print(f"隐私策略: allow_remote_llm={settings.privacy.allow_remote_llm}, "
              f"allow_remote_embedding={settings.privacy.allow_remote_embedding}")
        print(
            "可选组件: "
            f"faiss={checks['faiss_installed']}, streamlit={checks['streamlit_installed']}"
        )
        for warning in warnings:
            print(f"注意: {warning}", file=sys.stderr)
        if not warnings:
            print("配置检查通过。")
    return 0


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def cmd_web(args: argparse.Namespace) -> int:
    settings = load_settings(args.config or getattr(args, "global_config", None))
    settings.ensure_directories()
    if importlib.util.find_spec("streamlit") is None:
        print("Streamlit 未安装。请运行：python -m pip install -e \".[ui]\"", file=sys.stderr)
        return 2
    ui_path = Path(__file__).resolve().parent / "ui.py"
    env = dict(os.environ)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    # Headless avoids Streamlit's first-run email prompt.  We open the browser
    # ourselves once the health endpoint answers.
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    if settings.config_source:
        env["KH_CONFIG"] = str(settings.config_source)
    else:
        env.pop("KH_CONFIG", None)
    open_host = "127.0.0.1" if args.host in {"0.0.0.0", "::", ""} else args.host
    url = f"http://{open_host}:{args.port}"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_path),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    print(f"启动界面：{url}")
    try:
        process = subprocess.Popen(command, env=env)
    except OSError as exc:
        print(f"无法启动 Streamlit：{exc}", file=sys.stderr)
        return 2
    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url, process),
            daemon=True,
        ).start()
    try:
        return int(process.wait())
    except KeyboardInterrupt:
        process.terminate()
        return 0


def _open_browser_when_ready(url: str, process: subprocess.Popen[bytes]) -> None:
    health_url = f"{url}/_stcore/health"
    for _ in range(40):
        if process.poll() is not None:
            return
        try:
            with urllib.request.urlopen(health_url, timeout=1) as response:
                if response.status == 200:
                    break
        except OSError:
            time.sleep(0.5)
    else:
        if process.poll() is not None:
            return
    try:
        webbrowser.open(url)
    except webbrowser.Error:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(bool(getattr(args, "debug", False)))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130
    except KnowledgeHubError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            logger.exception("知识仓库操作失败")
        return 2
    except Exception as exc:
        print(f"内部错误：{exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            logger.exception("未处理异常")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
