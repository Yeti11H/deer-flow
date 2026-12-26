"""Every authorization seam refuses a verdict whose ``allow`` is not a real bool.

``AuthzDecision`` is a plain dataclass, so its ``allow: bool`` annotation is
not enforced at runtime. A provider can return ``AuthzDecision(allow="false")``
or ``AuthzDecision(allow=1)``; a non-empty string and the integer 1 are both
truthy, so reading the field as a truth value turns a verdict that expressed
no decision into an allow.

The guardrail middleware and the authorization adapter already refuse such a
verdict (DF-N1). This module covers the remaining seams, so a malformed
verdict fails the same way everywhere: as a provider failure, which each seam
resolves through its own fail-closed / fail-open policy.

A malformed verdict can only come from a custom or remote provider. The
built-in RBAC provider always builds a real bool.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from deerflow.authz.provider import AuthzDecision, AuthzRequest, Principal
from deerflow.authz.verdict import MalformedVerdictError

MALFORMED_ALLOWS = ["false", "deny", 1, 0.0, None]


class _MalformedProvider:
    """A provider that returns a verdict whose ``allow`` is not a bool."""

    name = "malformed"

    def __init__(self, allow: Any) -> None:
        self.allow = allow

    def authorize(self, request: AuthzRequest) -> AuthzDecision:
        return AuthzDecision(allow=self.allow)

    async def aauthorize(self, request: AuthzRequest) -> AuthzDecision:
        return self.authorize(request)

    def filter_resources(self, principal: Principal, resource_type: str, candidates: list[str]) -> list[str]:
        return list(candidates)


class _BoolProvider:
    """A provider that returns a real bool, so the check does not reject it."""

    name = "bool-provider"

    def __init__(self, allow: bool) -> None:
        self.allow = allow

    def authorize(self, request: AuthzRequest) -> AuthzDecision:
        return AuthzDecision(allow=self.allow)

    async def aauthorize(self, request: AuthzRequest) -> AuthzDecision:
        return self.authorize(request)

    def filter_resources(self, principal: Principal, resource_type: str, candidates: list[str]) -> list[str]:
        return list(candidates)


def _principal() -> Principal:
    return Principal(user_id="user-1", role="user")


class _AppConfigStub:
    """The two attributes ``authorize_selected_model`` reads off the config."""

    def __init__(self, authorization: Any) -> None:
        self.authorization = authorization

    def get_model_config(self, model_name: str) -> Any:
        return object()


def _async_return(value: Any):
    """A replacement for an async function that returns ``value``."""

    async def _coro():
        return value

    return _coro


def _gateway_user():
    """The minimal authenticated user the Gateway route check reads."""

    class _User:
        id = 1
        system_role = None
        oauth_provider = None
        oauth_id = None

    return _User()


class _Model:
    """The minimal model entry the lead agent reads."""

    def __init__(self, name: str) -> None:
        self.name = name


# --- Skill activation ---


class TestSkillFilter:
    """``skill:activate`` must not read a malformed allow as an allow."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_is_refused_when_fail_closed(self, allow):
        from deerflow.authz.skill_filter import ResolvedSkillAuthorization, skill_activation_allowed

        authorization = ResolvedSkillAuthorization(
            provider=_MalformedProvider(allow),
            principal=_principal(),
            fail_closed=True,
        )
        assert skill_activation_allowed(authorization, "demo") is False

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_follows_the_fail_open_policy(self, allow):
        from deerflow.authz.skill_filter import ResolvedSkillAuthorization, skill_activation_allowed

        authorization = ResolvedSkillAuthorization(
            provider=_MalformedProvider(allow),
            principal=_principal(),
            fail_closed=False,
        )
        assert skill_activation_allowed(authorization, "demo") is True

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_the_async_path_refuses_a_malformed_allow_when_fail_closed(self, allow):
        from deerflow.authz.skill_filter import ResolvedSkillAuthorization, skill_activation_allowed_async

        authorization = ResolvedSkillAuthorization(
            provider=_MalformedProvider(allow),
            principal=_principal(),
            fail_closed=True,
        )
        assert asyncio.run(skill_activation_allowed_async(authorization, "demo")) is False

    @pytest.mark.parametrize("allow", [True, False], ids=["allow", "deny"])
    def test_a_real_bool_still_decides(self, allow):
        from deerflow.authz.skill_filter import ResolvedSkillAuthorization, skill_activation_allowed

        authorization = ResolvedSkillAuthorization(
            provider=_BoolProvider(allow),
            principal=_principal(),
            fail_closed=True,
        )
        assert skill_activation_allowed(authorization, "demo") is allow


# --- Model selection ---


class TestModelSelection:
    """``model:use`` on the selection path must not read a malformed allow as an allow."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_is_refused_when_fail_closed(self, allow, monkeypatch):
        from deerflow.config.app_config import AuthorizationConfig
        from deerflow.models import selection

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(
            "deerflow.authz.runtime.resolve_authorization_provider",
            lambda authz: _MalformedProvider(allow),
        )

        with pytest.raises(ValueError):
            selection.authorize_selected_model(
                "demo-model",
                context={},
                app_config=_AppConfigStub(config),
            )

    @pytest.mark.parametrize("allow", [True, False], ids=["allow", "deny"])
    def test_a_real_bool_still_decides(self, allow, monkeypatch):
        from deerflow.config.app_config import AuthorizationConfig
        from deerflow.models import selection

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(
            "deerflow.authz.runtime.resolve_authorization_provider",
            lambda authz: _BoolProvider(allow),
        )

        if allow:
            selection.authorize_selected_model(
                "demo-model",
                context={},
                app_config=_AppConfigStub(config),
            )
        else:
            with pytest.raises(ValueError):
                selection.authorize_selected_model(
                    "demo-model",
                    context={},
                    app_config=_AppConfigStub(config),
                )


# --- Sandbox execution ---


class TestSandboxAuthz:
    """``sandbox:execute`` must not read a malformed allow as an allow."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_is_refused_when_fail_closed(self, allow, monkeypatch):
        from deerflow.authz import sandbox_authz
        from deerflow.config.app_config import AuthorizationConfig
        from deerflow.sandbox.exceptions import SandboxAuthorizationError

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(
            sandbox_authz,
            "_resolve_authorization_inputs",
            lambda context, app_config: (_MalformedProvider(allow), config, _principal()),
        )

        with pytest.raises(SandboxAuthorizationError):
            sandbox_authz.authorize_sandbox_execution(
                context={},
                app_config=_AppConfigStub(config),
            )

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_follows_the_fail_open_policy(self, allow, monkeypatch):
        from deerflow.authz import sandbox_authz
        from deerflow.config.app_config import AuthorizationConfig

        config = AuthorizationConfig(enabled=True, fail_closed=False)
        monkeypatch.setattr(
            sandbox_authz,
            "_resolve_authorization_inputs",
            lambda context, app_config: (_MalformedProvider(allow), config, _principal()),
        )

        # fail-open: the provider failure is tolerated, so the sandbox is allowed.
        sandbox_authz.authorize_sandbox_execution(
            context={},
            app_config=_AppConfigStub(config),
        )


# --- Model fallbacks ---


class TestModelFallbacks:
    """A fallback model must not survive a malformed allow."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_drops_the_fallback(self, allow):
        from deerflow.config.app_config import AuthorizationConfig
        from deerflow.models.fallbacks import _authorized_fallback_names

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        allowed = _authorized_fallback_names(
            ["model-a", "model-b"],
            app_config=_AppConfigStub(config),
            context={},
            authorization_provider=_MalformedProvider(allow),
        )
        assert allowed == []

    @pytest.mark.parametrize("allow", [True, False], ids=["allow", "deny"])
    def test_a_real_bool_still_decides(self, allow):
        from deerflow.config.app_config import AuthorizationConfig
        from deerflow.models.fallbacks import _authorized_fallback_names

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        allowed = _authorized_fallback_names(
            ["model-a"],
            app_config=_AppConfigStub(config),
            context={},
            authorization_provider=_BoolProvider(allow),
        )
        assert allowed == (["model-a"] if allow else [])


# --- Gateway route permissions ---


class TestGatewayRoutePermissions:
    """The Gateway route permission check must not read a malformed allow as an allow."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_grants_no_permission_when_fail_closed(self, allow, monkeypatch):
        from app.gateway import authz as gateway_authz
        from deerflow.config.authorization_config import AuthorizationConfig

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(gateway_authz, "_route_authorization_config_async", _async_return(config))
        monkeypatch.setattr(gateway_authz, "_get_cached_route_provider", lambda cfg: _MalformedProvider(allow))

        granted = asyncio.run(gateway_authz.resolve_route_permissions(_gateway_user(), is_internal=False))
        assert granted == []

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_follows_the_fail_open_policy(self, allow, monkeypatch):
        from app.gateway import authz as gateway_authz
        from deerflow.config.authorization_config import AuthorizationConfig

        config = AuthorizationConfig(enabled=True, fail_closed=False)
        monkeypatch.setattr(gateway_authz, "_route_authorization_config_async", _async_return(config))
        monkeypatch.setattr(gateway_authz, "_get_cached_route_provider", lambda cfg: _MalformedProvider(allow))

        granted = asyncio.run(gateway_authz.resolve_route_permissions(_gateway_user(), is_internal=False))
        assert granted == list(gateway_authz._ALL_PERMISSIONS)

    @pytest.mark.parametrize("allow", [True, False], ids=["allow", "deny"])
    def test_a_real_bool_still_decides(self, allow, monkeypatch):
        from app.gateway import authz as gateway_authz
        from deerflow.config.authorization_config import AuthorizationConfig

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(gateway_authz, "_route_authorization_config_async", _async_return(config))
        monkeypatch.setattr(gateway_authz, "_get_cached_route_provider", lambda cfg: _BoolProvider(allow))

        granted = asyncio.run(gateway_authz.resolve_route_permissions(_gateway_user(), is_internal=False))
        if allow:
            assert granted == list(gateway_authz._ALL_PERMISSIONS)
        else:
            assert granted == []


# --- Lead agent model resolution ---


class TestLeadAgentModelAuthorization:
    """The lead agent must not keep a model that a malformed allow allowed."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_does_not_keep_the_model(self, allow, monkeypatch):
        from deerflow.agents.lead_agent import agent as lead_agent
        from deerflow.config.app_config import AuthorizationConfig

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(
            lead_agent,
            "resolve_authorization_provider",
            lambda authz: _MalformedProvider(allow),
        )

        app_config = _AppConfigStub(config)
        app_config.models = [_Model("demo-model")]
        with pytest.raises(ValueError):
            lead_agent._authorize_model_name("demo-model", context={}, app_config=app_config)

    @pytest.mark.parametrize("allow", [True, False], ids=["allow", "deny"])
    def test_a_real_bool_still_decides(self, allow, monkeypatch):
        from deerflow.agents.lead_agent import agent as lead_agent
        from deerflow.config.app_config import AuthorizationConfig

        config = AuthorizationConfig(enabled=True, fail_closed=True)
        monkeypatch.setattr(
            lead_agent,
            "resolve_authorization_provider",
            lambda authz: _BoolProvider(allow),
        )

        app_config = _AppConfigStub(config)
        app_config.models = [_Model("demo-model")]
        if allow:
            assert lead_agent._authorize_model_name("demo-model", context={}, app_config=app_config) == "demo-model"
        else:
            with pytest.raises(ValueError):
                lead_agent._authorize_model_name("demo-model", context={}, app_config=app_config)


# --- The shared helper ---


class TestVerdictHelper:
    """The helper itself: exact type, and the message never carries the value."""

    @pytest.mark.parametrize("allow", MALFORMED_ALLOWS, ids=lambda a: repr(a))
    def test_a_malformed_allow_is_refused(self, allow):
        from deerflow.authz.verdict import require_bool_allow

        with pytest.raises(MalformedVerdictError, match="bool allow"):
            require_bool_allow(AuthzDecision(allow=allow), provider="AuthorizationProvider", method_name="authorize")

    @pytest.mark.parametrize("allow", [True, False], ids=["allow", "deny"])
    def test_a_real_bool_is_returned(self, allow):
        from deerflow.authz.verdict import require_bool_allow

        assert require_bool_allow(AuthzDecision(allow=allow), provider="AuthorizationProvider", method_name="authorize") is allow

    def test_the_message_names_the_type_and_not_the_value(self):
        from deerflow.authz.verdict import require_bool_allow

        secret = "x" * 5000
        with pytest.raises(MalformedVerdictError) as caught:
            require_bool_allow(AuthzDecision(allow=secret), provider="AuthorizationProvider", method_name="authorize")
        assert secret not in str(caught.value)
        assert "str" in str(caught.value)

    def test_a_verdict_without_an_allow_attribute_is_refused(self):
        from deerflow.authz.verdict import require_bool_allow

        class _NoAllow:
            pass

        with pytest.raises(MalformedVerdictError, match="no 'allow' attribute"):
            require_bool_allow(_NoAllow(), provider="AuthorizationProvider", method_name="authorize")
