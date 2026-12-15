"""Configuration loading, path resolution and privacy-aware endpoint metadata."""

from __future__ import annotations

import os
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .errors import ConfigError
from .privacy import EndpointInfo, classify_endpoint

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "templates"
DEFAULT_CONFIG = TEMPLATE_DIR / "config.toml"
DEFAULT_TAXONOMY = TEMPLATE_DIR / "taxonomy.toml"

SUPPORTED_LLM_PROVIDERS = {"ollama", "openai", "mock"}
SUPPORTED_EMBEDDING_PROVIDERS = {"ollama", "openai", "hashing"}
PROVIDER_ALIASES = {
    "openai_compatible": "openai",
    "openai-compatible": "openai",
    "local": "ollama",
}


@dataclass(frozen=True)
class ChunkingSettings:
    target_chars: int = 1400
    overlap_chars: int = 180
    min_chars: int = 80
    index_full_text: bool = True


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:7b-instruct"
    api_key_env: str = "OLLAMA_API_KEY"
    temperature: float = 0.1
    max_output_tokens: int = 3000
    timeout_seconds: float = 180.0
    max_retries: int = 2
    json_retries: int = 1
    max_input_chars: int = 30000
    on_error: str = "fallback"

    @property
    def calls_network(self) -> bool:
        return self.provider != "mock"

    @property
    def calls_llm(self) -> bool:
        return self.provider != "mock"


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    model: str = "nomic-embed-text"
    api_key_env: str = "OLLAMA_API_KEY"
    batch_size: int = 32
    timeout_seconds: float = 120.0
    max_retries: int = 2
    dimension: int = 768

    @property
    def uses_network(self) -> bool:
        return self.provider in {"ollama", "openai"}


@dataclass(frozen=True)
class PrivacySettings:
    allow_remote_llm: bool = False
    allow_remote_embedding: bool = False
    trusted_hosts: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalSettings:
    use_faiss: bool = True
    keyword_limit: int = 50
    semantic_limit: int = 50
    result_limit: int = 10
    rrf_k: int = 60
    keyword_weight: float = 1.0
    semantic_weight: float = 1.0


@dataclass(frozen=True)
class Settings:
    config_path: Path
    config_source: Path | None
    data_dir: Path
    language: str
    taxonomy_file: Path
    chunking: ChunkingSettings
    llm: LLMSettings
    embedding: EmbeddingSettings
    privacy: PrivacySettings
    retrieval: RetrievalSettings

    @property
    def config_dir(self) -> Path:
        return self.config_path.parent

    @property
    def database_path(self) -> Path:
        return self.data_dir / "library.sqlite3"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def summary_dir(self) -> Path:
        return self.data_dir / "summaries"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def export_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def uses_defaults(self) -> bool:
        return self.config_source is None

    @property
    def output_language_name(self) -> str:
        return "简体中文" if self.language == "zh" else "English"

    @property
    def llm_endpoint(self) -> EndpointInfo:
        if not self.llm.calls_network:
            return EndpointInfo("", "", classify_endpoint("").scope)
        return classify_endpoint(self.llm.base_url, self.privacy.trusted_hosts)

    @property
    def embedding_endpoint(self) -> EndpointInfo:
        if not self.embedding.uses_network:
            return EndpointInfo("", "", classify_endpoint("").scope)
        return classify_endpoint(self.embedding.base_url, self.privacy.trusted_hosts)

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.pdf_dir,
            self.summary_dir,
            self.index_dir,
            self.export_dir,
            self.inbox_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def api_key(self, env_name: str) -> str:
        if not env_name:
            return ""
        return os.environ.get(env_name, "").strip()

    def endpoint_warnings(self) -> list[str]:
        warnings: list[str] = []
        if self.llm.calls_network and self.llm_endpoint.scope.value == "remote" and not self.privacy.allow_remote_llm:
            warnings.append("LLM 地址不是本机地址，且 allow_remote_llm=false；调用会被隐私策略拦截。")
        if (
            self.embedding.uses_network
            and self.embedding_endpoint.scope.value == "remote"
            and not self.privacy.allow_remote_embedding
        ):
            warnings.append(
                "Embedding 地址不是本机地址，且 allow_remote_embedding=false；向量检索会被隐私策略拦截。"
            )
        if not self.taxonomy_file.exists():
            warnings.append(f"分类体系文件不存在：{self.taxonomy_file}。可以从模板复制。")
        return warnings


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"配置段 [{name}] 格式不正确。")
    return value


def _path(base: Path, value: str | os.PathLike[str]) -> Path:
    raw = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(raw)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} 必须是整数。") from exc
    if result < minimum:
        raise ConfigError(f"{name} 必须 >= {minimum}。")
    return result


def _non_negative_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} 必须是数字。") from exc
    if result < 0:
        raise ConfigError(f"{name} 不能为负数。")
    return result


def _normalize_provider(value: Any, valid: set[str], name: str) -> str:
    provider = str(value or "").strip().lower()
    provider = PROVIDER_ALIASES.get(provider, provider)
    if provider not in valid:
        raise ConfigError(f"{name} 不支持 provider={provider!r}，可选：{', '.join(sorted(valid))}。")
    return provider


def _validate_url(url: str, name: str) -> str:
    if not url:
        raise ConfigError(f"{name} 不能为空。")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigError(f"{name} 必须是完整的 http(s) 地址，当前为 {url!r}。")
    return url.rstrip("/")


def _default_base_url(provider: str) -> str:
    if provider == "ollama":
        return "http://localhost:11434/v1"
    if provider == "openai":
        return "https://api.openai.com/v1"
    return ""


def _parse_settings(data: dict[str, Any], config_path: Path, config_source: Path | None) -> Settings:
    base_dir = config_path.parent
    app = _section(data, "app")
    chunking_data = _section(data, "chunking")
    llm_data = _section(data, "llm")
    emb_data = _section(data, "embedding")
    privacy_data = _section(data, "privacy")
    retrieval_data = _section(data, "retrieval")

    language = str(app.get("language", "zh")).strip().lower()
    language = "zh" if language.startswith("zh") else "en" if language.startswith("en") else None
    if language is None:
        raise ConfigError("app.language 只支持 zh 或 en。")

    llm_provider = _normalize_provider(llm_data.get("provider", "ollama"), SUPPORTED_LLM_PROVIDERS, "llm")
    emb_provider = _normalize_provider(
        emb_data.get("provider", "ollama"), SUPPORTED_EMBEDDING_PROVIDERS, "embedding"
    )

    llm_base_url = str(llm_data.get("base_url") or _default_base_url(llm_provider)).strip()
    if llm_provider != "mock":
        llm_base_url = _validate_url(llm_base_url, "llm.base_url")
    else:
        llm_base_url = ""

    emb_base_url = str(emb_data.get("base_url") or _default_base_url(emb_provider)).strip()
    if emb_provider in {"ollama", "openai"}:
        emb_base_url = _validate_url(emb_base_url, "embedding.base_url")
    else:
        emb_base_url = ""

    target_chars = _positive_int(chunking_data.get("target_chars", 1400), "chunking.target_chars", minimum=200)
    overlap_chars = _positive_int(chunking_data.get("overlap_chars", 180), "chunking.overlap_chars", minimum=0)
    if overlap_chars >= target_chars:
        raise ConfigError("chunking.overlap_chars 必须小于 chunking.target_chars。")

    on_error = str(llm_data.get("on_error", "fallback")).strip().lower()
    if on_error not in {"fallback", "fail"}:
        raise ConfigError("llm.on_error 只支持 fallback 或 fail。")

    trusted_hosts = privacy_data.get("trusted_hosts", [])
    if not isinstance(trusted_hosts, list):
        raise ConfigError("privacy.trusted_hosts 必须是字符串列表。")
    trusted_hosts_tuple = tuple(str(item).strip().lower() for item in trusted_hosts if str(item).strip())

    return Settings(
        config_path=config_path,
        config_source=config_source,
        data_dir=_path(base_dir, app.get("data_dir", "data")),
        language=language,
        taxonomy_file=_path(base_dir, app.get("taxonomy_file", "taxonomy.toml")),
        llm=LLMSettings(
            provider=llm_provider,
            base_url=llm_base_url,
            model=str(llm_data.get("model", "")).strip() or "qwen2.5:7b-instruct",
            api_key_env=str(llm_data.get("api_key_env", "OLLAMA_API_KEY")).strip(),
            temperature=_non_negative_float(llm_data.get("temperature", 0.1), "llm.temperature"),
            max_output_tokens=_positive_int(
                llm_data.get("max_output_tokens", 3000), "llm.max_output_tokens", minimum=256
            ),
            timeout_seconds=_non_negative_float(llm_data.get("timeout_seconds", 180), "llm.timeout_seconds"),
            max_retries=_positive_int(llm_data.get("max_retries", 2), "llm.max_retries", minimum=0),
            json_retries=_positive_int(llm_data.get("json_retries", 1), "llm.json_retries", minimum=0),
            max_input_chars=_positive_int(
                llm_data.get("max_input_chars", 30000), "llm.max_input_chars", minimum=4000
            ),
            on_error=on_error,
        ),
        embedding=EmbeddingSettings(
            provider=emb_provider,
            base_url=emb_base_url,
            model=str(emb_data.get("model", "nomic-embed-text")).strip() or "nomic-embed-text",
            api_key_env=str(emb_data.get("api_key_env", "OLLAMA_API_KEY")).strip(),
            batch_size=_positive_int(emb_data.get("batch_size", 32), "embedding.batch_size", minimum=1),
            timeout_seconds=_non_negative_float(
                emb_data.get("timeout_seconds", 120), "embedding.timeout_seconds"
            ),
            max_retries=_positive_int(emb_data.get("max_retries", 2), "embedding.max_retries", minimum=0),
            dimension=_positive_int(emb_data.get("dimension", 768), "embedding.dimension", minimum=16),
        ),
        privacy=PrivacySettings(
            allow_remote_llm=bool(privacy_data.get("allow_remote_llm", False)),
            allow_remote_embedding=bool(privacy_data.get("allow_remote_embedding", False)),
            trusted_hosts=trusted_hosts_tuple,
        ),
        retrieval=RetrievalSettings(
            use_faiss=bool(retrieval_data.get("use_faiss", True)),
            keyword_limit=_positive_int(retrieval_data.get("keyword_limit", 50), "retrieval.keyword_limit"),
            semantic_limit=_positive_int(retrieval_data.get("semantic_limit", 50), "retrieval.semantic_limit"),
            result_limit=_positive_int(retrieval_data.get("result_limit", 10), "retrieval.result_limit"),
            rrf_k=_positive_int(retrieval_data.get("rrf_k", 60), "retrieval.rrf_k"),
            keyword_weight=_non_negative_float(
                retrieval_data.get("keyword_weight", 1.0), "retrieval.keyword_weight"
            ),
            semantic_weight=_non_negative_float(
                retrieval_data.get("semantic_weight", 1.0), "retrieval.semantic_weight"
            ),
        ),
        chunking=ChunkingSettings(
            target_chars=target_chars,
            overlap_chars=overlap_chars,
            min_chars=_positive_int(chunking_data.get("min_chars", 80), "chunking.min_chars", minimum=1),
            index_full_text=bool(chunking_data.get("index_full_text", True)),
        ),
    )


def _find_config(explicit: str | os.PathLike[str] | None, cwd: Path) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = cwd / path
        if not path.exists():
            raise ConfigError(f"找不到配置文件：{path}")
        return path.resolve()

    env_value = os.environ.get("KH_CONFIG", "").strip()
    if env_value:
        path = Path(env_value).expanduser()
        if not path.is_absolute():
            path = cwd / path
        if not path.exists():
            raise ConfigError(f"环境变量 KH_CONFIG 指向的配置文件不存在：{path}")
        return path.resolve()

    for candidate in (cwd / "config.toml", cwd / "config.example.toml"):
        if candidate.exists():
            return candidate.resolve()
    return None


def load_settings(
    config_path: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> Settings:
    """Load config.toml, or fall back to the packaged defaults."""

    cwd_path = Path(cwd).resolve() if cwd else Path.cwd().resolve()
    source = _find_config(config_path, cwd_path)
    if source is not None:
        try:
            with source.open("rb") as handle:
                data = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"配置文件解析失败：{source}\n{exc}") from exc
        effective = source
        return _parse_settings(data, effective, source)

    try:
        with DEFAULT_CONFIG.open("rb") as handle:
            data = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"无法读取内置配置模板：{DEFAULT_CONFIG}") from exc
    # Paths stay relative to the current project directory even though the
    # defaults come from the package.
    effective = cwd_path / "config.toml"
    return _parse_settings(data, effective, None)


def load_taxonomy(settings: Settings) -> list[str]:
    """Read the domain labels, falling back to the packaged template."""

    source = settings.taxonomy_file if settings.taxonomy_file.exists() else DEFAULT_TAXONOMY
    try:
        with source.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"分类体系文件读取失败：{source}\n{exc}") from exc

    labels_raw = data.get("labels", [])
    if not isinstance(labels_raw, list):
        raise ConfigError("taxonomy.toml 的 labels 必须是字符串列表。")
    labels: list[str] = []
    for label in labels_raw:
        text = str(label).strip()
        if text and text not in labels:
            labels.append(text)
    if not labels:
        raise ConfigError("taxonomy.toml 至少要有一个领域标签。")
    if "其他" not in labels:
        labels.append("其他")
    return labels


def create_default_files(
    target_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> dict[Path, str]:
    """Create config.toml and taxonomy.toml in *target_dir* without silent overwrites."""

    target = Path(target_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    results: dict[Path, str] = {}
    for template, name in ((DEFAULT_CONFIG, "config.toml"), (DEFAULT_TAXONOMY, "taxonomy.toml")):
        destination = target / name
        if destination.exists() and not overwrite:
            results[destination] = "exists"
            continue
        shutil.copyfile(template, destination)
        results[destination] = "created"
    return results


def config_summary(settings: Settings) -> dict[str, Any]:
    """A JSON-serializable summary for diagnostics and the UI sidebar."""

    return {
        "config_path": str(settings.config_path),
        "config_source": str(settings.config_source) if settings.config_source else None,
        "data_dir": str(settings.data_dir),
        "database_path": str(settings.database_path),
        "language": settings.language,
        "taxonomy_file": str(settings.taxonomy_file),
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
        "uses_faiss": settings.retrieval.use_faiss,
    }
