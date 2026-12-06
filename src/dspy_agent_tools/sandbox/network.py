"""Resolve the wrapper's ``network`` option into microsandbox settings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

_PROFILE_NAMES = ("public", "private", "host")
_NONE_NAMES = frozenset({"none", "off", "blocked", "disabled"})
_ALL_NAMES = frozenset({"all", "any", "unrestricted", "allow_all"})
_TUPLE_KEYS = ("deny_domains", "deny_domain_suffixes", "nat64_prefixes")


def _profile(value: Any, NetworkProfile: Any) -> Any:
    if isinstance(value, NetworkProfile):
        return value
    if isinstance(value, str):
        name = value.strip().lower()
        if name in _PROFILE_NAMES:
            return NetworkProfile(name)
    raise ValueError(
        f"Sandbox network profile must be public, private, or host; got {value!r}"
    )


def _profiles(value: Any, NetworkProfile: Any) -> tuple[Any, ...]:
    if isinstance(value, (str, NetworkProfile)):
        return (_profile(value, NetworkProfile),)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return tuple(_profile(item, NetworkProfile) for item in value)
    raise TypeError(
        "Sandbox network profiles must be a profile name or a sequence of "
        f"profile names; got {type(value).__name__}"
    )


def _dns_config(value: Any, DnsConfig: Any) -> Any:
    if DnsConfig is None:
        raise RuntimeError("network={'dns': ...} requires microsandbox.types.DnsConfig")
    if isinstance(value, DnsConfig):
        return value
    if isinstance(value, str):
        return DnsConfig(nameservers=(value,))
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return DnsConfig(nameservers=tuple(str(item) for item in value))
    if isinstance(value, Mapping):
        data = dict(value)
        if "nameservers" in data and not isinstance(data["nameservers"], tuple):
            data["nameservers"] = tuple(data["nameservers"])
        allowed = {field.name for field in fields(DnsConfig)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "Unknown Sandbox network dns option(s): " + ", ".join(sorted(unknown))
            )
        return DnsConfig(**data)
    raise TypeError(
        "Sandbox network dns must be a DnsConfig, a nameserver, a sequence of "
        f"nameservers, or a mapping; got {type(value).__name__}"
    )


def _tls_config(value: Any, TlsConfig: Any) -> Any:
    if isinstance(value, TlsConfig):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        for key in (
            "bypass",
            "intercepted_ports",
            "upstream_ca_certs",
            "scoped_upstream_ca_certs",
            "scoped_verify_upstream",
        ):
            if key in data and not isinstance(data[key], tuple):
                data[key] = tuple(data[key])
        allowed = {field.name for field in fields(TlsConfig)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "Unknown Sandbox network tls option(s): " + ", ".join(sorted(unknown))
            )
        return TlsConfig(**data)
    raise TypeError(
        "Sandbox network tls must be a TlsConfig or a mapping; "
        f"got {type(value).__name__}"
    )


def _proxy(
    value: Any,
    OutboundProxy: Any,
    SecretSource: Any,
) -> Any:
    if isinstance(value, OutboundProxy):
        return value
    if isinstance(value, str):
        protocol, separator, address = value.partition("://")
        if not separator:
            raise ValueError(
                "Sandbox network proxy URL must include a scheme, for example "
                "'socks5://127.0.0.1:1080'"
            )
        return _proxy_from_parts(
            protocol.lower(), address, {}, OutboundProxy, SecretSource
        )
    if isinstance(value, Mapping):
        data = dict(value)
        protocol = data.pop("protocol", data.pop("kind", data.pop("scheme", None)))
        address = data.pop("address", None)
        if protocol is None or address is None:
            raise ValueError(
                "Sandbox network proxy mapping needs 'protocol' and 'address'"
            )
        return _proxy_from_parts(
            str(protocol).lower(),
            str(address),
            data,
            OutboundProxy,
            SecretSource,
        )
    raise TypeError(
        "Sandbox network proxy must be an OutboundProxy, a proxy URL, or a "
        f"mapping; got {type(value).__name__}"
    )


def _proxy_from_parts(
    protocol: str,
    address: str,
    extra: dict[str, Any],
    OutboundProxy: Any,
    SecretSource: Any,
) -> Any:
    if "@" in address:
        raise ValueError(
            "Sandbox network proxy credentials belong in 'username' and "
            "'password_env', not in the address"
        )
    if protocol in {"http", "https", "http-connect", "http_connect"}:
        proxy = OutboundProxy.http_connect(address)
    elif protocol == "socks4":
        proxy = OutboundProxy.socks4(address, user_id=extra.pop("user_id", None))
    elif protocol == "socks5":
        proxy = OutboundProxy.socks5(address)
    else:
        raise ValueError(
            "Sandbox network proxy protocol must be http, socks4, or socks5; "
            f"got {protocol!r}"
        )
    username = extra.pop("username", None)
    password_env = extra.pop("password_env", extra.pop("password", None))
    if extra:
        raise ValueError(
            "Unknown Sandbox network proxy option(s): " + ", ".join(sorted(extra))
        )
    if username is not None or password_env is not None:
        if not username or not password_env:
            raise ValueError(
                "Sandbox network proxy credentials need both 'username' and "
                "'password_env'"
            )
        proxy = proxy.credentials(username, SecretSource.env(password_env))
    return proxy


def _network_policy(value: Any, NetworkPolicy: Any, NetworkProfile: Any) -> Any:
    if isinstance(value, NetworkPolicy):
        return value
    if isinstance(value, (str, NetworkProfile)) or (
        isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray))
    ):
        profiles = _profiles(value, NetworkProfile)
        if not profiles:
            return NetworkPolicy.none()
        return NetworkPolicy.from_profiles(profiles)
    raise TypeError(
        "Sandbox network policy must be a NetworkPolicy, a profile name, or a "
        f"sequence of profiles; got {type(value).__name__}"
    )


def _mapping_option(
    value: Mapping[str, Any], Network: Any, NetworkProfile: Any
) -> tuple[Any, dict[str, Any]]:
    from microsandbox import (
        NetworkPolicy,
        OutboundProxy,
        SecretSource,
        TlsConfig,
    )

    try:
        from microsandbox.types import DnsConfig
    except ImportError:  # pragma: no cover - depends on the installed SDK
        DnsConfig = None

    data = dict(value)
    options: dict[str, Any] = {}
    if "proxy" in data:
        options["proxy"] = _proxy(data.pop("proxy"), OutboundProxy, SecretSource)
    if "intercept_tls" in data:
        options["intercept_tls"] = bool(data.pop("intercept_tls"))

    profile = data.pop("profile", None)
    profiles = data.pop("profiles", None)
    if profile is not None and profiles is not None:
        raise ValueError(
            "Use either 'profile' or 'profiles' in Sandbox network, not both"
        )
    if profiles is None:
        profiles = profile
    policy = data.pop("policy", None)
    if profiles is not None and policy is not None:
        raise ValueError(
            "Use either 'profile'/'profiles' or 'policy' in Sandbox network, not both"
        )
    if "dns" in data:
        data["dns"] = _dns_config(data["dns"], DnsConfig)
    if "tls" in data:
        data["tls"] = _tls_config(data["tls"], TlsConfig)
    if policy is not None:
        data["policy"] = _network_policy(policy, NetworkPolicy, NetworkProfile)
    for key in _TUPLE_KEYS:
        if key in data and not isinstance(data[key], tuple):
            data[key] = tuple(data[key])

    allowed = {field.name for field in fields(Network)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            "Unknown Sandbox network option(s): " + ", ".join(sorted(unknown))
        )

    if profiles is None:
        return Network(**data), options
    profile_list = _profiles(profiles, NetworkProfile)
    base = Network.none() if not profile_list else Network.from_profiles(*profile_list)
    merged = {field.name: getattr(base, field.name) for field in fields(base)}
    merged.update(data)
    return Network(**merged), options


def _network_option(
    value: Any, Network: Any, NetworkProfile: Any
) -> tuple[Any | None, dict[str, Any]]:
    """Resolve ``network`` into a VM policy and extra ``Sandbox.create`` keys.

    ``False`` and ``None`` return ``(None, {})``: the wrapper creates the VM
    with the platform default so provisioning can install dependencies, then
    :class:`Sandbox` decides whether to isolate the worker. Every other value
    becomes a native policy on the VM. Mappings accept the fields of
    ``microsandbox.Network`` plus ``proxy`` and ``intercept_tls``.
    """
    if value is None or value is False:
        return None, {}
    if value is True:
        return Network.from_profiles(NetworkProfile.PUBLIC), {}
    if isinstance(value, Network):
        return value, {}
    if isinstance(value, str):
        name = value.strip().lower()
        if name in _NONE_NAMES:
            return Network.none(), {}
        if name in _ALL_NAMES:
            return Network.allow_all(), {}
        return Network.from_profiles(_profile(value, NetworkProfile)), {}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        profiles = _profiles(value, NetworkProfile)
        return (
            Network.none() if not profiles else Network.from_profiles(*profiles)
        ), {}
    if isinstance(value, Mapping):
        return _mapping_option(value, Network, NetworkProfile)
    raise TypeError(
        "Sandbox network must be a bool, a microsandbox Network, a mapping, a "
        "NetworkProfile, a profile name, or a sequence of profiles; "
        f"got {type(value).__name__}"
    )


__all__ = ["_network_option"]
