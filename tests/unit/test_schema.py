"""Unit tests for TransactionRecord Pydantic v2 schema validation."""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraud_detection.src.data.schema import TransactionRecord


def sha256(v: str) -> str:
    return hashlib.sha256(v.encode()).hexdigest()


CUSTOMER_HASH = sha256("cust_001")
TS_UTC = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)


def _base(rail: str = "upi", **overrides) -> dict:
    """Minimal valid UPI record; override fields as needed."""
    base = {
        "transaction_id": "txn_001",
        "timestamp_utc": TS_UTC,
        "rail": rail,
        "channel": "upi_push",
        "amount_inr": Decimal("1000.00"),
        "customer_id_hash": CUSTOMER_HASH,
        "data_source": "synthetic",
        "vpa_sender_hash": sha256("sender@upi"),
    }
    base.update(overrides)
    return base


class TestValidUpiTransaction:
    def test_valid_upi_passes(self):
        """Valid UPI record with required fields passes without error."""
        rec = TransactionRecord(**_base())
        assert rec.rail == "upi"
        assert rec.vpa_sender_hash == sha256("sender@upi")

    def test_valid_aeps_passes(self):
        """Valid AEPS record with agent_id passes."""
        rec = TransactionRecord(**_base(
            rail="aeps", channel="aeps_withdrawal",
            agent_id="agent_mh_001",
            vpa_sender_hash=None,
        ))
        assert rec.rail == "aeps"

    def test_valid_dmt_passes(self):
        """Valid DMT record with beneficiary_account_hash passes."""
        rec = TransactionRecord(**_base(
            rail="dmt", channel="dmt_transfer",
            beneficiary_account_hash=sha256("bene_001"),
            vpa_sender_hash=None,
        ))
        assert rec.rail == "dmt"

    def test_valid_cards_passes(self):
        """Valid Cards record with card_token passes."""
        rec = TransactionRecord(**_base(
            rail="cards", channel="ecommerce",
            card_token="tok_abc123",
            vpa_sender_hash=None,
        ))
        assert rec.rail == "cards"


class TestRailFieldValidation:
    def test_upi_missing_vpa_sender_raises(self):
        """UPI transaction without vpa_sender_hash raises ValidationError."""
        with pytest.raises(ValidationError, match="vpa_sender_hash"):
            TransactionRecord(**_base(vpa_sender_hash=None))

    def test_aeps_missing_agent_id_raises(self):
        """AEPS transaction without agent_id raises ValidationError."""
        with pytest.raises(ValidationError, match="agent_id"):
            TransactionRecord(**_base(rail="aeps", channel="aeps_withdrawal", vpa_sender_hash=None))

    def test_dmt_missing_beneficiary_raises(self):
        """DMT transaction without beneficiary_account_hash raises ValidationError."""
        with pytest.raises(ValidationError, match="beneficiary_account_hash"):
            TransactionRecord(**_base(rail="dmt", channel="dmt_transfer", vpa_sender_hash=None))

    def test_cards_missing_card_token_raises(self):
        """Cards transaction without card_token raises ValidationError."""
        with pytest.raises(ValidationError, match="card_token"):
            TransactionRecord(**_base(rail="cards", channel="ecommerce", vpa_sender_hash=None))


class TestAadhaarValidation:
    def test_aadhaar_last4_valid(self):
        """4-digit aadhaar_last4 accepted."""
        rec = TransactionRecord(**_base(aadhaar_last4="1234"))
        assert rec.aadhaar_last4 == "1234"

    def test_full_aadhaar_raises(self):
        """12-digit Aadhaar in aadhaar_last4 raises ValidationError (Aadhaar Act §29)."""
        with pytest.raises(ValidationError, match="Full Aadhaar prohibited"):
            TransactionRecord(**_base(aadhaar_last4="123456789012"))

    def test_5_digit_aadhaar_raises(self):
        """5+ digit value in aadhaar_last4 raises ValidationError."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(aadhaar_last4="12345"))

    def test_none_aadhaar_accepted(self):
        """None aadhaar_last4 is fine (optional field)."""
        rec = TransactionRecord(**_base(aadhaar_last4=None))
        assert rec.aadhaar_last4 is None


class TestHashFormatValidation:
    def test_valid_64_char_hash(self):
        """64-char hex customer_id_hash passes."""
        rec = TransactionRecord(**_base(customer_id_hash=sha256("x")))
        assert len(rec.customer_id_hash) == 64

    def test_short_hash_raises(self):
        """Hash shorter than 64 chars raises ValidationError."""
        with pytest.raises(ValidationError, match="Hash must be"):
            TransactionRecord(**_base(customer_id_hash="abc123"))

    def test_33_char_hash_raises(self):
        """33-char hash (not 64 or 128) raises ValidationError."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(customer_id_hash="a" * 33))

    def test_128_char_hash_valid(self):
        """128-char SHA-512 hash passes."""
        import hashlib
        h512 = hashlib.sha512(b"x").hexdigest()
        rec = TransactionRecord(**_base(customer_id_hash=h512))
        assert len(rec.customer_id_hash) == 128

    def test_hash_lowercased(self):
        """Hash is normalised to lowercase."""
        rec = TransactionRecord(**_base(customer_id_hash=sha256("x").upper()))
        assert rec.customer_id_hash == sha256("x").lower()


class TestAmountValidation:
    def test_zero_amount_raises(self):
        """amount_inr of 0 raises ValidationError (ge=0.01)."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(amount_inr=Decimal("0")))

    def test_negative_amount_raises(self):
        """Negative amount_inr raises ValidationError."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(amount_inr=Decimal("-100")))

    def test_minimum_positive_amount_valid(self):
        """amount_inr of 0.01 is valid."""
        rec = TransactionRecord(**_base(amount_inr=Decimal("0.01")))
        assert rec.amount_inr == Decimal("0.01")


class TestTimestampValidation:
    def test_naive_datetime_accepted(self):
        """Naive datetime (no timezone) is accepted by Pydantic."""
        naive_ts = datetime(2026, 8, 1, 10, 0, 0)
        rec = TransactionRecord(**_base(timestamp_utc=naive_ts))
        assert rec.timestamp_utc == naive_ts

    def test_utc_datetime_accepted(self):
        """UTC-aware datetime passes."""
        rec = TransactionRecord(**_base(timestamp_utc=TS_UTC))
        assert rec.timestamp_utc == TS_UTC


class TestEnumValidation:
    def test_invalid_rail_raises(self):
        """Unknown rail value raises ValidationError."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(rail="wire_transfer"))

    def test_invalid_cvv_result_raises(self):
        """cvv_result must be match/no_match/not_provided."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(cvv_result="yes"))

    def test_valid_cvv_results(self):
        """All valid cvv_result values accepted."""
        for val in ("match", "no_match", "not_provided"):
            rec = TransactionRecord(**_base(cvv_result=val))
            assert rec.cvv_result == val

    def test_invalid_data_source_raises(self):
        """Unknown data_source raises ValidationError."""
        with pytest.raises(ValidationError):
            TransactionRecord(**_base(data_source="unknown_source"))


class TestHelpers:
    def test_is_training_record_with_label(self):
        """Record with is_fraud set is a training record."""
        rec = TransactionRecord(**_base(is_fraud=1))
        assert rec.is_training_record() is True

    def test_is_training_record_without_label(self):
        """Record without is_fraud is an inference record."""
        rec = TransactionRecord(**_base())
        assert rec.is_training_record() is False

    def test_rail_is_india_specific_upi(self):
        """UPI is India-specific."""
        rec = TransactionRecord(**_base(rail="upi"))
        assert rec.rail_is_india_specific() is True

    def test_rail_is_india_specific_cards(self):
        """Cards is not India-specific."""
        rec = TransactionRecord(**_base(
            rail="cards", channel="ecommerce",
            card_token="tok_x", vpa_sender_hash=None,
        ))
        assert rec.rail_is_india_specific() is False
