"""Unit tests: IP resolution, IP lookup chain, cleaning, rate limiting, moderation, scheduler."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from chatbot.api.scheduler import next_run
from chatbot.config import Settings
from chatbot.screening.clean import clean_text
from chatbot.screening.moderation import (
    ModerationResult,
    SafeModerator,
    get_moderator,
    parse_llama_guard,
)
from chatbot.screening.ratelimit import RateLimiter
from chatbot.visitor.ip import client_ip
from chatbot.visitor.lookup import IpLookup

# ----------------------------------------------------------------------------- IP


@pytest.mark.parametrize(
    ("mode", "hops", "headers", "peer", "expected"),
    [
        ("none", 1, {"X-Forwarded-For": "1.1.1.1"}, "10.0.0.5", "10.0.0.5"),  # header ignored
        ("gcp", 2, {"X-Forwarded-For": "6.6.6.6, 8.8.4.4, 130.211.0.1"}, "169.254.1.1", "8.8.4.4"),
        ("gcp", 1, {"X-Forwarded-For": "6.6.6.6, 8.8.4.4"}, "169.254.1.1", "8.8.4.4"),
        ("gcp", 2, {"X-Forwarded-For": "8.8.4.4"}, "169.254.1.1", "8.8.4.4"),  # short chain
        ("gcp", 2, {}, "169.254.1.1", "169.254.1.1"),
        ("cloudflare", 1, {"CF-Connecting-IP": "8.8.4.4"}, "172.70.1.1", "8.8.4.4"),
        (
            "cloudflare",
            1,
            {"CF-Connecting-IP": "8.8.4.4"},
            "5.5.5.5",
            "5.5.5.5",
        ),  # not from CF: spoof
        ("gcp", 1, {"X-Forwarded-For": "not-an-ip"}, "169.254.1.1", "169.254.1.1"),
    ],
)
def test_client_ip(mode, hops, headers, peer, expected):
    assert client_ip(headers, peer, mode, hops) == expected


# ----------------------------------------------------------------------------- lookup chain


class FakeReader:
    def __init__(self, data):
        self.data = data

    def get(self, ip):
        return self.data


class FakeGeo:
    def __init__(self, asn=None, city=None):
        self.readers = {
            "asn": FakeReader(asn) if asn else None,
            "city": FakeReader(city) if city else None,
        }

    def reader(self, kind):
        return self.readers[kind]


class FakeHttp:
    def __init__(self, payload=None, fail=False):
        self.payload, self.fail, self.calls = payload, fail, []

    def get(self, url, headers=None):
        self.calls.append((url, headers))
        if self.fail:
            raise TimeoutError("slow")

        class R:
            def raise_for_status(_):
                pass

            def json(_):
                return self.payload

        return R()


ASN = {"autonomous_system_number": 812, "autonomous_system_organization": "Rogers Communications"}
CITY = {
    "city": {"names": {"en": "Vancouver"}},
    "country": {"names": {"en": "Canada"}},
    "subdivisions": [{"names": {"en": "British Columbia"}}],
}


def test_lookup_without_token_gives_isp_and_location_but_no_company():
    http = FakeHttp()
    s = Settings(_env_file=None, ipinfo_token=None)
    info = IpLookup(s, geo=FakeGeo(ASN, CITY), http=http).lookup("8.8.4.4")
    assert (info.isp, info.asn, info.city, info.region, info.country) == (
        "Rogers Communications", 812, "Vancouver", "British Columbia", "Canada",
    )  # fmt: skip
    assert info.company is None and http.calls == []  # ipinfo never called without a token


def test_lookup_with_token_adds_company():
    http = FakeHttp({"company": {"name": "Acme Corp", "domain": "acme.com"}, "org": "AS812 Rogers"})
    s = Settings(_env_file=None, ipinfo_token="tok")
    info = IpLookup(s, geo=FakeGeo(ASN, CITY), http=http).lookup("8.8.4.4")
    assert (info.company, info.company_domain) == ("Acme Corp", "acme.com")
    assert http.calls[0][1] == {"Authorization": "Bearer tok"}


def test_lookup_survives_ipinfo_failure_and_skips_private_ips():
    s = Settings(_env_file=None, ipinfo_token="tok")
    lk = IpLookup(s, geo=FakeGeo(ASN, CITY), http=FakeHttp(fail=True))
    info = lk.lookup("8.8.4.4")
    assert info.isp == "Rogers Communications" and info.company is None and info.status == "ok"
    assert lk.lookup("192.168.1.10").status == "private"
    assert lk.lookup(None).status == "private"


def test_lb_geo_headers_override_database():
    s = Settings(_env_file=None)
    info = IpLookup(s, geo=FakeGeo(ASN, CITY), http=FakeHttp()).lookup(
        "8.8.4.4", {"X-Client-City": "Burnaby"}
    )
    assert info.city == "Burnaby"


# ----------------------------------------------------------------------------- cleaning / rate limit


def test_clean_text():
    raw = "  <b>Hi</b>\u200b there\x00!\r\n\r\n\r\n\r\nWhat&amp;s   up?  "
    assert clean_text(raw) == "Hi there!\n\nWhat&s up?"
    assert clean_text("<script></script>   ") == ""


def test_rate_limiter_sliding_window():
    rl = RateLimiter(per_session=2, per_ip=3, window_s=60)
    assert rl.allow("s1", "ip", now=0) and rl.allow("s1", "ip", now=1)
    assert not rl.allow("s1", "ip", now=2)  # session limit
    assert rl.allow("s2", "ip", now=3)
    assert not rl.allow("s3", "ip", now=4)  # ip limit (3 accepted)
    assert rl.allow("s1", "ip", now=61)  # window moved on


# ----------------------------------------------------------------------------- moderation


def test_parse_llama_guard():
    assert parse_llama_guard("safe") == (False, [])
    assert parse_llama_guard("unsafe\nS12,S10") == (True, ["sexual_content", "hate"])
    with pytest.raises(ValueError):
        parse_llama_guard("maybe?")


def test_safe_moderator_turns_failures_into_flagged_error():
    class Broken:
        def check(self, text):
            raise ConnectionError("down")

    r = SafeModerator(Broken(), "x").check("hello")
    assert r.status == "error" and r.flagged
    assert not ModerationResult(status="skipped").flagged


def test_auto_moderation_without_key_is_skipped():
    m = get_moderator(Settings(_env_file=None, openai_api_key=None, moderation_provider="auto"))
    assert m.check("anything").status == "skipped"


# ----------------------------------------------------------------------------- scheduler


def test_next_run_today_or_tomorrow_in_timezone():
    tz = "America/Vancouver"
    before = datetime(2026, 12, 7, 8, 0, tzinfo=ZoneInfo(tz))
    after = datetime(2026, 12, 7, 10, 0, tzinfo=ZoneInfo(tz))
    assert next_run(before, "09:00", tz) == datetime(2026, 12, 7, 9, 0, tzinfo=ZoneInfo(tz))
    assert next_run(after, "09:00", tz) == datetime(2026, 12, 8, 9, 0, tzinfo=ZoneInfo(tz))


def test_openai_moderator_score_threshold_is_stricter_than_api_flag():
    from types import SimpleNamespace

    from chatbot.screening.moderation import OpenAIModerator

    class Dumpable(dict):
        def model_dump(self, by_alias=True):
            return dict(self)

    def fake_client(flagged, sexual):
        result = SimpleNamespace(
            flagged=flagged,
            categories=Dumpable(sexual=flagged, violence=False),
            category_scores=Dumpable(sexual=sexual, violence=0.001),
        )
        create = lambda **_: SimpleNamespace(results=[result])
        return SimpleNamespace(moderations=SimpleNamespace(create=create))

    m = OpenAIModerator.__new__(OpenAIModerator)
    m.model, m.score_threshold = "omni", 0.5
    m.client = fake_client(flagged=False, sexual=0.56)
    r = m.check("x")
    assert r.status == "flagged" and r.categories == ["sexual"]
    m.client = fake_client(flagged=False, sexual=0.17)
    assert m.check("x").status == "ok"
    m.score_threshold = None
    m.client = fake_client(flagged=False, sexual=0.56)
    assert m.check("x").status == "ok"  # API flag only
