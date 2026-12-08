"""Who may use the viewer's admin endpoints: Settings writes, Provision / MCP server controls, renewing the
local platform JWT and the LLM calls page (everything main.py guards with _require_local).

SECURITY REVIEW REQUIRED before turning on anything but the default "local" mode on a shared host. Write
access to these endpoints is as good as read access to every secret in the checkout's .env files (whoever
can point OPENAI_BASE_URL or TALKDESK_TOKEN_URL at a host of their own collects the keys sent there).

VIEWER_ADMIN_AUTH is a comma-separated list of methods; a request passes if any of them accepts it:

  local  (default) made on the viewer's own host to the viewer itself: loopback peer, a loopback Host
         header, no forwarding headers, and no Origin of another site. An SSH tunnel to the viewer's port
         counts; anything coming through a reverse proxy or tunnel does not.
  proxy  an authenticating reverse proxy in front of the viewer (oauth2-proxy, nginx auth_request, ...)
         signed the user in and passes their e-mail in VIEWER_AUTH_USER_HEADER (default X-Forwarded-Email).
         The header is believed only on connections from VIEWER_TRUSTED_PROXIES (CIDRs, default loopback),
         so run uvicorn with --no-proxy-headers (otherwise uvicorn replaces the peer address with the
         X-Forwarded-For client and every request fails closed) and never expose the viewer's port itself.
  alb    an AWS Application Load Balancer with an `authenticate-oidc` (or Cognito) rule: the viewer checks
         the ES256 signature of the x-amzn-oidc-data JWT the ALB adds, with the ALB's public key for its
         kid (fetched from public-keys.auth.elb.<region>.amazonaws.com and cached), that the token was
         signed by VIEWER_ALB_ARN, and that it has not expired. Needs PyJWT (`uv sync --extra aws`).

For proxy and alb the signed-in user must also be listed in VIEWER_ADMIN_USERS: comma-separated e-mail
addresses, or "@example.com" for a whole domain (an empty list lets nobody in). A state-changing request
(POST/PUT/PATCH/DELETE) through them must not come from another site: its Origin, when there is one, must
match the Host it was sent to, and a browser's Sec-Fetch-Site must not say cross-site.
"""
from __future__ import annotations

import ipaddress
import re
import threading
import urllib.request
from typing import Mapping
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}
METHODS = ("local", "proxy", "alb")
_UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}
_FORWARD_HEADERS = ("x-forwarded-for", "x-forwarded-host", "forwarded", "x-real-ip")
_KID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_ALB_ARN_RE = re.compile(r"^arn:aws[\w-]*:elasticloadbalancing:([a-z0-9-]+):\d{12}:loadbalancer/app/")

LOCAL_ONLY_NOTE = "Settings and provisioning can only be changed on the Mac that runs the viewer (open it at localhost)."


def _split(value: str | None) -> list[str]:
    return [p.strip() for p in (value or "").split(",") if p.strip()]


class AdminAuth:
    def __init__(self, env: Mapping[str, str]):
        self.methods = [m.lower() for m in _split(env.get("VIEWER_ADMIN_AUTH"))] or ["local"]
        unknown = [m for m in self.methods if m not in METHODS]
        if unknown:
            raise RuntimeError(f"VIEWER_ADMIN_AUTH: unknown method(s) {unknown}; use {', '.join(METHODS)}")
        self.users = {u.lower() for u in _split(env.get("VIEWER_ADMIN_USERS"))}
        self.user_header = (env.get("VIEWER_AUTH_USER_HEADER") or "X-Forwarded-Email").strip().lower()
        self.trusted = [ipaddress.ip_network(c, strict=False)
                        for c in _split(env.get("VIEWER_TRUSTED_PROXIES") or "127.0.0.1/32,::1/128")]
        self.alb_arn = (env.get("VIEWER_ALB_ARN") or "").strip()
        self.alb_email_claim = (env.get("VIEWER_ALB_EMAIL_CLAIM") or "email").strip()
        self.alb_region = ""
        if "alb" in self.methods:
            m = _ALB_ARN_RE.match(self.alb_arn)
            if not m:
                raise RuntimeError("VIEWER_ADMIN_AUTH=alb needs VIEWER_ALB_ARN, the load balancer's ARN")
            self.alb_region = m.group(1)
        self._alb_keys: dict[str, str] = {}
        self._alb_lock = threading.Lock()

    # ---- what the pages say ----

    @property
    def local_only(self) -> bool:
        return self.methods == ["local"]

    def note(self) -> str:
        """Why a page is read-only for this request."""
        if self.local_only:
            return LOCAL_ONLY_NOTE
        return ("Settings and provisioning can only be changed by viewer admins (signed in and listed in "
                "VIEWER_ADMIN_USERS), or at localhost on the viewer's host.") if "local" in self.methods else (
                "Settings and provisioning can only be changed by viewer admins (signed in and listed in VIEWER_ADMIN_USERS).")

    # ---- checks ----

    def allowed(self, request: Request) -> bool:
        return self.user(request) is not None

    def require(self, request: Request) -> None:
        if not self.allowed(request):
            raise HTTPException(status_code=403, detail=self.note())

    def user(self, request: Request) -> str | None:
        """Who passed the check ("local" for a local request), or None."""
        if "local" in self.methods and is_local_request(request):
            return "local"
        for method in self.methods:
            if method == "local":
                continue
            who = self._proxy_user(request) if method == "proxy" else self._alb_user(request)
            if who and self._listed(who) and self._same_site(request):
                return who
        return None

    def _listed(self, email: str) -> bool:
        email = email.strip().lower()
        if "@" not in email:
            return False
        return email in self.users or "@" + email.rsplit("@", 1)[1] in self.users

    def _peer_trusted(self, request: Request) -> bool:
        try:
            peer = ipaddress.ip_address(request.client.host if request.client else "")
        except ValueError:
            return False
        return any(peer in net for net in self.trusted)

    def _proxy_user(self, request: Request) -> str | None:
        if not self._peer_trusted(request):
            return None
        return request.headers.get(self.user_header) or None

    def _alb_key(self, kid: str) -> str:
        with self._alb_lock:
            key = self._alb_keys.get(kid)
        if key is None:
            url = f"https://public-keys.auth.elb.{self.alb_region}.amazonaws.com/{kid}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                key = resp.read(16384).decode()
            with self._alb_lock:
                self._alb_keys[kid] = key
        return key

    def _alb_user(self, request: Request) -> str | None:
        token = request.headers.get("x-amzn-oidc-data")
        if not token:
            return None
        try:
            import jwt  # PyJWT, optional: `uv sync --extra aws`
        except ImportError:
            return None  # fail closed
        try:
            header = jwt.get_unverified_header(token)
            kid = str(header.get("kid") or "")
            # check the signer before fetching any key, as AWS recommends
            if header.get("signer") != self.alb_arn or not _KID_RE.match(kid) or header.get("alg") != "ES256":
                return None
            claims = jwt.decode(token, self._alb_key(kid), algorithms=["ES256"],
                                options={"require": ["exp"]}, leeway=60)
        except Exception:  # noqa: BLE001 — any decoding/verification/key-fetch failure: not signed in
            return None
        email = claims.get(self.alb_email_claim)
        return email if isinstance(email, str) else None

    @staticmethod
    def _same_site(request: Request) -> bool:
        """No cross-site state change: the session cookie of a proxy or ALB rides along on any request."""
        if request.method.upper() not in _UNSAFE:
            return True
        if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
            return False
        origin = request.headers.get("origin")
        if not origin:
            return True
        host = request.headers.get("host", "")
        o = urlsplit(origin)
        return bool(o.netloc) and o.netloc.lower() == host.lower()


def is_local_request(request: Request) -> bool:
    """Made on this host to the viewer itself: not forwarded by a tunnel or proxy (which adds
    X-Forwarded-For and keeps the public Host) and not posted here by a page of another site."""
    if (request.client.host if request.client else "") not in LOCAL_NAMES:
        return False
    if any(h in request.headers for h in _FORWARD_HEADERS):
        return False
    if (urlsplit("//" + request.headers.get("host", "")).hostname or "") not in LOCAL_NAMES:
        return False
    origin = request.headers.get("origin")
    return not origin or (urlsplit(origin).hostname or "") in LOCAL_NAMES
