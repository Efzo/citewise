"""Pinning the database host to its IPv4 addresses (no database needed)."""

import socket

import pytest
from psycopg.conninfo import conninfo_to_dict

from citewise.db import addresses
from citewise.db.addresses import ipv4_only, prepare_conninfo, with_ipv4_addresses

URL = "postgresql://owner:secret@ep-example-pooler.us-east-1.aws.neon.tech/neondb?sslmode=require"


@pytest.fixture
def lookups(monkeypatch):
    calls = []

    def fake_getaddrinfo(host, port, family=0, type=0, proto=0):
        calls.append((host, port, family))
        assert family == socket.AF_INET
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("3.1.1.1", int(port))),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("3.2.2.2", int(port))),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("3.1.1.1", int(port))),
        ]

    monkeypatch.setattr(addresses.socket, "getaddrinfo", fake_getaddrinfo)
    return calls


def test_pins_host_to_its_ipv4_addresses(lookups):
    params = conninfo_to_dict(with_ipv4_addresses(URL))
    host = "ep-example-pooler.us-east-1.aws.neon.tech"
    assert params["host"] == f"{host},{host}"
    assert params["hostaddr"] == "3.1.1.1,3.2.2.2"
    assert params["password"] == "secret"
    assert params["user"] == "owner"
    assert params["dbname"] == "neondb"
    assert params["sslmode"] == "require"
    assert lookups == [(host, "5432", socket.AF_INET)]


@pytest.mark.parametrize(
    "conninfo",
    [
        "postgresql://u:p@10.0.0.5:5432/db",
        "postgresql://u:p@[2600:1f18::1]:5432/db",
        "host=/var/run/postgresql dbname=db",
        "host=db.example.com hostaddr=3.3.3.3 dbname=db",
        "host=a.example.com,b.example.com dbname=db",
        "dbname=db",
    ],
)
def test_leaves_nothing_to_pin_unchanged(lookups, conninfo):
    assert with_ipv4_addresses(conninfo) == conninfo
    assert lookups == []


def test_falls_back_when_the_lookup_fails(monkeypatch):
    def failing(*args, **kwargs):
        raise socket.gaierror("no address")

    monkeypatch.setattr(addresses.socket, "getaddrinfo", failing)
    assert with_ipv4_addresses(URL) == URL


@pytest.mark.parametrize(
    ("ipv4_setting", "vercel", "expected"),
    [
        ("", "", False),
        ("", "1", True),
        ("0", "1", False),
        ("1", "", True),
        ("true", "", True),
    ],
)
def test_ipv4_only_is_on_for_vercel_unless_set(monkeypatch, ipv4_setting, vercel, expected):
    monkeypatch.setenv("DATABASE_IPV4_ONLY", ipv4_setting)
    if vercel:
        monkeypatch.setenv("VERCEL", vercel)
    else:
        monkeypatch.delenv("VERCEL", raising=False)
    assert ipv4_only() is expected


def test_prepare_conninfo_only_pins_when_on(monkeypatch, lookups):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("DATABASE_IPV4_ONLY", "")
    assert prepare_conninfo(URL) == URL
    monkeypatch.setenv("DATABASE_IPV4_ONLY", "1")
    assert "hostaddr" in conninfo_to_dict(prepare_conninfo(URL))
