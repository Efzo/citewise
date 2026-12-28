"""Connect to the database over IPv4 where IPv6 can't be reached.

Vercel's functions have no outbound IPv6 route. When the database's host name
also has IPv6 addresses (Neon's do), psycopg tries every address it resolves and
reports only the last failure, so the logs show "Cannot assign requested address"
for an IPv6 address and hide why the IPv4 attempt failed. Pinning the attempts to
the host's IPv4 addresses avoids the dead tries and puts the real error first.

TLS still uses the host name (libpq sends ``host`` for SNI and certificate checks;
``hostaddr`` only says where to open the socket), so Neon's endpoint routing and
``sslmode=verify-full`` keep working.
"""

import logging
import os
import socket

from psycopg.conninfo import conninfo_to_dict, make_conninfo

logger = logging.getLogger(__name__)

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def ipv4_only() -> bool:
    """Whether to connect over IPv4 only.

    DATABASE_IPV4_ONLY decides when set; otherwise it is on when running on Vercel
    (which sets VERCEL=1 in every deployment) and off everywhere else.
    """
    value = os.environ.get("DATABASE_IPV4_ONLY", "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return bool(os.environ.get("VERCEL"))


def _is_ip_address(host: str) -> bool:
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.inet_pton(family, host)
        except OSError:
            continue
        return True
    return False


def with_ipv4_addresses(conninfo: str) -> str:
    """Return ``conninfo`` with ``hostaddr`` set to the host's IPv4 addresses.

    Leaves the string unchanged when there is nothing to pin: no host or a socket
    path, several hosts, an IP address already, ``hostaddr`` given, or no IPv4
    address found (then psycopg resolves the name itself, as before).
    """
    params = conninfo_to_dict(conninfo)
    host = str(params.get("host") or "")
    if (
        not host
        or params.get("hostaddr")
        or "," in host
        or host.startswith(("/", "@"))
        or _is_ip_address(host)
    ):
        return conninfo
    port = str(params.get("port") or "5432")
    try:
        found = socket.getaddrinfo(
            host, port, family=socket.AF_INET, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
        )
    except OSError as error:
        logger.warning("could not find an IPv4 address for %s: %s", host, error)
        return conninfo
    addresses = list(dict.fromkeys(str(entry[4][0]) for entry in found))
    if not addresses:
        logger.warning("%s has no IPv4 address", host)
        return conninfo
    params["host"] = ",".join([host] * len(addresses))
    params["hostaddr"] = ",".join(addresses)
    return make_conninfo("", **params)


def prepare_conninfo(conninfo: str) -> str:
    """The connection string to use in this environment."""
    return with_ipv4_addresses(conninfo) if ipv4_only() else conninfo
