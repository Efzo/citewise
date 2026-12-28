"""Sign in to the docs library (/admin) with GitHub, limited to named accounts.

The flow is GitHub's standard OAuth web flow:

1. ``GET /admin/login`` makes a random ``state``, keeps it in a short-lived cookie
   and sends the browser to GitHub.
2. GitHub sends the browser back to ``GET /admin/callback`` with a ``code`` and the
   same ``state``. A state that doesn't match the cookie is refused, which stops
   another site from signing someone in with its own GitHub code.
3. The code is exchanged for a token, the token is used once to read who signed
   in, and then it is thrown away (and revoked at GitHub). Citewise never stores it
   and asks for no scopes, so it can't read anything private.
4. If that GitHub login is in ``ADMIN_GITHUB_LOGINS``, the browser gets a session
   cookie: the login and an expiry, signed with ``ADMIN_SESSION_SECRET`` (HMAC
   SHA-256). It is HttpOnly (scripts can't read it), Secure (HTTPS only) and
   SameSite=Lax (other sites' forms don't carry it).

Admin API calls accept that cookie or, for scripts and the CLI, the
``REVIEW_API_TOKEN`` bearer token. A request carrying only the cookie must come
from this site's own pages: one with another site's Origin is refused.
"""

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import urlencode, urlsplit

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from citewise.config import Settings, get_settings

log = logging.getLogger(__name__)

SESSION_COOKIE = "citewise_admin"
STATE_COOKIE = "citewise_oauth_state"
# Which admin page to come back to after GitHub; only these names are accepted.
NEXT_COOKIE = "citewise_oauth_next"
ADMIN_PAGES = {"library": "/admin", "usage": "/admin/usage"}
STATE_MAX_AGE = 600  # seconds a sign-in may take at GitHub
GITHUB_AUTHORIZE = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN = "https://github.com/login/oauth/access_token"
GITHUB_API = "https://api.github.com"

SettingsDep = Annotated[Settings, Depends(get_settings)]
router = APIRouter()


class SignInError(Exception):
    pass


# Sessions ---------------------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def make_session(login: str, secret: str, max_age: int, now: float | None = None) -> str:
    issued = int(now if now is not None else time.time())
    payload = _b64(json.dumps({"login": login, "iat": issued, "exp": issued + max_age}).encode())
    return f"{payload}.{_sign(payload, secret)}"


def read_session(value: str | None, secret: str, now: float | None = None) -> str | None:
    """The GitHub login in a valid, unexpired session cookie, else None."""
    if not value or "." not in value:
        return None
    payload, _, signature = value.partition(".")
    if not hmac.compare_digest(signature, _sign(payload, secret)):
        return None
    try:
        data = json.loads(_unb64(payload))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("login"), str):
        return None
    if int(data.get("exp", 0)) < (now if now is not None else time.time()):
        return None
    return data["login"]


def allowed_logins(settings: Settings) -> set[str]:
    return {
        login.strip().lower() for login in settings.admin_github_logins.split(",") if login.strip()
    }


def github_sign_in_enabled(settings: Settings) -> bool:
    return bool(
        settings.github_oauth_client_id
        and settings.github_oauth_client_secret
        and settings.admin_session_secret
        and allowed_logins(settings)
    )


def session_login(request: Request, settings: Settings) -> str | None:
    """Who the session cookie belongs to, if it's valid and that login is still allowed."""
    if not github_sign_in_enabled(settings):
        return None
    login = read_session(
        request.cookies.get(SESSION_COOKIE),
        settings.admin_session_secret.get_secret_value(),  # type: ignore[union-attr]
    )
    if login and login.lower() in allowed_logins(settings):
        return login
    return None


@dataclass
class AdminIdentity:
    method: str  # "github", "token" or "open" (nothing configured: local development)
    login: str | None = None


def _same_origin(request: Request, settings: Settings) -> bool:
    """Browsers send Origin on every POST; it must be this site's own."""
    origin = request.headers.get("origin")
    if origin is None:
        return True  # not a browser, or a same-origin request that didn't send one
    expected = urlsplit(public_base_url(request, settings))
    actual = urlsplit(origin)
    return (actual.scheme, actual.netloc) == (expected.scheme, expected.netloc)


def require_admin(
    request: Request,
    settings: SettingsDep,
    authorization: Annotated[str | None, Header()] = None,
) -> AdminIdentity:
    """Admin API access: the GitHub session cookie, or the REVIEW_API_TOKEN bearer token.

    With neither configured the admin API is open, which suits local development only.
    """
    token = settings.review_api_token
    scheme, _, given = (authorization or "").partition(" ")
    bearer = scheme.lower() == "bearer" and bool(given)
    if (
        token is not None
        and bearer
        and secrets.compare_digest(given.encode(), token.get_secret_value().encode())
    ):
        return AdminIdentity("token")
    login = session_login(request, settings)
    cross_site = request.method not in ("GET", "HEAD") and not _same_origin(request, settings)
    if login and cross_site:
        raise HTTPException(status_code=403, detail="request from another site refused")
    if login:
        return AdminIdentity("github", login)
    if token is None and not github_sign_in_enabled(settings):
        return AdminIdentity("open")
    raise HTTPException(
        status_code=401,
        detail="sign in with GitHub, or send the admin token",
        headers={"WWW-Authenticate": "Bearer"},
    )


AdminDep = Depends(require_admin)


# GitHub OAuth ------------------------------------------------------------------------


def public_base_url(request: Request, settings: Settings) -> str:
    """This site's address as the browser sees it (behind Vercel's proxy too)."""
    if settings.public_base_url:
        return settings.public_base_url.rstrip("/")
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    return f"{proto}://{host.split(',')[0].strip()}"


def _secure(request: Request, settings: Settings) -> bool:
    host = urlsplit(public_base_url(request, settings)).hostname or ""
    return host not in ("localhost", "127.0.0.1", "testserver")


def github_login_for_code(code: str, redirect_uri: str, settings: Settings) -> str:
    """Exchange an OAuth code for a token, read the login it belongs to, revoke it."""
    client_id = settings.github_oauth_client_id or ""
    client_secret = settings.github_oauth_client_secret.get_secret_value()  # type: ignore[union-attr]
    with httpx.Client(timeout=15, headers={"Accept": "application/json"}) as client:
        response = client.post(
            GITHUB_TOKEN,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
            },
        )
        token = response.json().get("access_token") if response.status_code == 200 else None
        if not token:
            raise SignInError("GitHub didn't accept the sign-in code")
        user = client.get(
            f"{GITHUB_API}/user",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        login = user.json().get("login") if user.status_code == 200 else None
        try:  # The token was only needed for this one read.
            client.request(
                "DELETE",
                f"{GITHUB_API}/applications/{client_id}/token",
                auth=(client_id, client_secret),
                json={"access_token": token},
            )
        except httpx.HTTPError:
            log.info("couldn't revoke the GitHub sign-in token; it expires unused")
    if not login:
        raise SignInError("GitHub didn't say who signed in")
    return str(login)


def _back_to_admin(error: str | None = None, page: str | None = None) -> RedirectResponse:
    path = ADMIN_PAGES.get(page or "library", "/admin")
    return RedirectResponse(path + (f"?error={error}" if error else ""), status_code=303)


@router.get("/admin/login", include_in_schema=False)
def admin_login(
    request: Request, settings: SettingsDep, next: str | None = None
) -> RedirectResponse:
    page = next if next in ADMIN_PAGES else "library"
    if not github_sign_in_enabled(settings):
        return _back_to_admin("not_configured", page)
    state = secrets.token_urlsafe(32)
    query = urlencode(
        {
            "client_id": settings.github_oauth_client_id,
            "redirect_uri": f"{public_base_url(request, settings)}/admin/callback",
            "state": state,
            "allow_signup": "false",
        }
    )
    response = RedirectResponse(f"{GITHUB_AUTHORIZE}?{query}", status_code=302)
    response.set_cookie(
        STATE_COOKIE,
        state,
        max_age=STATE_MAX_AGE,
        path="/admin",
        httponly=True,
        secure=_secure(request, settings),
        samesite="lax",
    )
    response.set_cookie(
        NEXT_COOKIE,
        page,
        max_age=STATE_MAX_AGE,
        path="/admin",
        httponly=True,
        secure=_secure(request, settings),
        samesite="lax",
    )
    return response


@router.get("/admin/callback", include_in_schema=False)
def admin_callback(
    request: Request,
    settings: SettingsDep,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    expected = request.cookies.get(STATE_COOKIE)
    page = request.cookies.get(NEXT_COOKIE)
    if error:  # the person pressed Cancel at GitHub
        response = _back_to_admin("cancelled", page)
    elif not github_sign_in_enabled(settings):
        response = _back_to_admin("not_configured", page)
    elif not (code and state and expected and secrets.compare_digest(state, expected)):
        response = _back_to_admin("expired", page)
    else:
        redirect_uri = f"{public_base_url(request, settings)}/admin/callback"
        try:
            login = github_login_for_code(code, redirect_uri, settings)
        except (SignInError, httpx.HTTPError, ValueError) as failure:
            log.warning("GitHub sign-in failed: %s", failure)
            response = _back_to_admin("github", page)
        else:
            if login.lower() not in allowed_logins(settings):
                log.warning("GitHub sign-in refused for %s", login)
                response = _back_to_admin("not_allowed", page)
            else:
                response = _back_to_admin(page=page)
                response.set_cookie(
                    SESSION_COOKIE,
                    make_session(
                        login,
                        settings.admin_session_secret.get_secret_value(),  # type: ignore[union-attr]
                        settings.admin_session_days * 86400,
                    ),
                    max_age=settings.admin_session_days * 86400,
                    path="/",
                    httponly=True,
                    secure=_secure(request, settings),
                    samesite="lax",
                )
    response.delete_cookie(STATE_COOKIE, path="/admin")
    response.delete_cookie(NEXT_COOKIE, path="/admin")
    return response


class SessionInfo(BaseModel):
    signed_in: bool
    login: str | None
    github_sign_in: bool


@router.get("/v1/admin/session", response_model=SessionInfo, tags=["admin"])
def admin_session(request: Request, settings: SettingsDep) -> SessionInfo:
    """Whether this browser is signed in, and whether GitHub sign-in is set up."""
    login = session_login(request, settings)
    return SessionInfo(
        signed_in=login is not None,
        login=login,
        github_sign_in=github_sign_in_enabled(settings),
    )


@router.post("/admin/logout", include_in_schema=False, status_code=204)
def admin_logout(request: Request, settings: SettingsDep) -> Response:
    if not _same_origin(request, settings):
        raise HTTPException(status_code=403, detail="request from another site refused")
    response = Response(status_code=204)
    response.delete_cookie(
        SESSION_COOKIE, path="/", secure=_secure(request, settings), httponly=True, samesite="lax"
    )
    return response
