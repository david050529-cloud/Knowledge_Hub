"""Endpoint classification and the local-first privacy gate."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlparse

from .errors import PrivacyError


class EndpointScope(str, Enum):
    OFFLINE = "offline"
    LOCAL = "local"
    TRUSTED = "trusted"
    REMOTE = "remote"


@dataclass(frozen=True)
class EndpointInfo:
    url: str
    host: str
    scope: EndpointScope

    @property
    def label(self) -> str:
        if self.scope is EndpointScope.OFFLINE:
            return "离线"
        if self.scope is EndpointScope.LOCAL:
            return "本机"
        if self.scope is EndpointScope.TRUSTED:
            return "受信主机"
        return "公网"


def classify_endpoint(url: str, trusted_hosts: tuple[str, ...] = ()) -> EndpointInfo:
    """Classify an endpoint without performing DNS resolution.

    Only a loopback hostname/IP is considered local.  Arbitrary hostnames that
    happen to resolve to 127.0.0.1 are deliberately *not* trusted implicitly.
    """

    if not url:
        return EndpointInfo(url="", host="", scope=EndpointScope.OFFLINE)

    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return EndpointInfo(url=url, host="", scope=EndpointScope.LOCAL)

    trusted = {item.strip().lower() for item in trusted_hosts if item and item.strip()}
    if host in trusted or parsed.netloc.lower() in trusted:
        return EndpointInfo(url=url, host=host, scope=EndpointScope.TRUSTED)

    try:
        if ipaddress.ip_address(host).is_loopback:
            return EndpointInfo(url=url, host=host, scope=EndpointScope.LOCAL)
    except ValueError:
        pass

    if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
        return EndpointInfo(url=url, host=host, scope=EndpointScope.LOCAL)

    return EndpointInfo(url=url, host=host, scope=EndpointScope.REMOTE)


def assert_endpoint_allowed(
    info: EndpointInfo,
    *,
    allow_remote: bool,
    purpose: str,
    allow_flag: str,
) -> None:
    """Raise when a privacy policy forbids sending text to this endpoint."""

    if info.scope in {EndpointScope.LOCAL, EndpointScope.TRUSTED, EndpointScope.OFFLINE}:
        return
    if allow_remote:
        return
    raise PrivacyError(
        f"{purpose} 地址 {info.url!r} 不是本机地址，当前隐私策略禁止发送数据。"
        " 如确认允许把文献内容发送到该服务，请在 config.toml 的 [privacy] 中把 "
        f"{allow_flag} 设为 true；自建局域网服务也可以把主机名加入 trusted_hosts。"
    )
