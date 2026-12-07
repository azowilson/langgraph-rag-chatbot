"""Validate and merge contact details extracted from user messages."""

import re

import phonenumbers
from email_validator import EmailNotValidError, validate_email
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict


class Contact(TypedDict, total=False):
    name: str
    email: str
    phone: str


class ContactInfo(BaseModel):
    """Contact details explicitly stated in a message (LLM structured output)."""

    # Every key is required (null allowed) in the JSON schema. Otherwise constrained decoding
    # (Ollama, OpenAI strict mode) lets the model emit `{}` and the extraction silently fails.
    model_config = ConfigDict(json_schema_extra={"required": ["name", "email", "phone"]})

    name: str | None = Field(None, description="The person's own name, only if explicitly given")
    email: str | None = Field(None, description="Email address, only if explicitly given")
    phone: str | None = Field(None, description="Phone number, only if explicitly given")


def is_complete(c: Contact) -> bool:
    """Staff need a name plus at least one way to reach the user."""
    return bool(c.get("name") and (c.get("email") or c.get("phone")))


def missing_fields(c: Contact) -> list[str]:
    missing = []
    if not c.get("name"):
        missing.append("your name")
    if not (c.get("email") or c.get("phone")):
        missing.append("an email address or phone number")
    return missing


def normalize_email(raw: str) -> str | None:
    try:
        return validate_email(raw.strip(), check_deliverability=False).normalized
    except EmailNotValidError:
        return None


def normalize_phone(raw: str, region: str) -> str | None:
    try:
        num = phonenumbers.parse(raw.strip(), region)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_possible_number(num):
        return None
    return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def merge_contact(
    current: Contact, info: ContactInfo, message: str, phone_region: str
) -> tuple[Contact, list[str], bool]:
    """Merge newly extracted fields into `current`.

    Guards against LLM hallucination by requiring each value to actually appear in the
    user's message. Returns (merged contact, validation errors, whether anything new was accepted).
    """
    merged: Contact = dict(current)  # type: ignore[assignment]
    errors: list[str] = []
    accepted = False
    lowered = message.lower()

    if info.name and info.name.strip() and info.name.strip().lower() in lowered:
        merged["name"] = info.name.strip()
        accepted = True

    if info.email and info.email.strip().lower() in lowered:
        email = normalize_email(info.email)
        if email:
            merged["email"] = email
            accepted = True
        else:
            errors.append(f"'{info.email}' doesn't look like a valid email address")

    if info.phone and _digits(info.phone) and _digits(info.phone) in _digits(message):
        phone = normalize_phone(info.phone, phone_region)
        if phone:
            merged["phone"] = phone
            accepted = True
        else:
            errors.append(f"'{info.phone}' doesn't look like a valid phone number")

    return merged, errors, accepted
