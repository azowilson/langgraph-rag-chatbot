from chatbot.contact.notify import SessionReport, Visitor, render_lead_email
from chatbot.contact.validate import ContactInfo, is_complete, merge_contact, missing_fields


def test_merge_accepts_valid_values_present_in_message():
    msg = "I'm Jane Doe, email Jane@Example.com, phone (415) 555-2671"
    info = ContactInfo(name="Jane Doe", email="Jane@Example.com", phone="(415) 555-2671")
    c, errors, accepted = merge_contact({}, info, msg, "US")
    assert accepted and not errors
    assert c == {"name": "Jane Doe", "email": "Jane@example.com", "phone": "+14155552671"}
    assert is_complete(c)


def test_merge_rejects_hallucinated_values():
    info = ContactInfo(name="John", email="john@example.com")
    c, _errors, accepted = merge_contact({}, info, "sure, why not", "US")
    assert not accepted and c == {}


def test_merge_reports_invalid_email():
    info = ContactInfo(email="jane@@bad")
    c, errors, accepted = merge_contact({"name": "Jane"}, info, "jane@@bad", "US")
    assert not accepted and errors and "email" not in c


def test_missing_fields():
    assert missing_fields({}) == ["your name", "an email address or phone number"]
    assert missing_fields({"name": "A"}) == ["an email address or phone number"]
    assert missing_fields({"phone": "+1"}) == ["your name"]
    assert is_complete({"name": "A", "phone": "+14155552671"})


def test_render_lead_email_with_visitor_and_withheld_note():
    report = SessionReport(
        session_id="t1",
        visitor=Visitor(isp="Rogers", asn=812, city="Vancouver", country="Canada", duration_s=125),
        contact={"name": "Jane", "email": "jane@example.com"},
        questions=["Do you ship to Mars?"],
        transcript=[("user", "Do you ship to Mars?")],
        withheld=2,
    )
    msg = render_lead_email(report, "support@example.com")
    body = msg.get_content()
    assert msg["To"] == "support@example.com"
    assert msg["Reply-To"] == "jane@example.com"
    assert "Do you ship to Mars?" in body
    assert "Rogers (AS812)" in body and "Vancouver, Canada" in body and "2m 5s" in body
    assert "not identified (company lookup is off)" in body
    assert "[2 message(s) withheld" in body
