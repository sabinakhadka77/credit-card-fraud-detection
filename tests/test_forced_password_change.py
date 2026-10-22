"""
tests/test_forced_password_change.py

Doc item 10: the default admin account must be forced to change its
password on first login rather than merely documenting the default
credential as an academic-prototype disclaimer.
"""

from __future__ import annotations

import pytest
from unittest.mock import patch

from src.database import crud
from src.database.seed import DEFAULT_ADMIN_USERNAME, ensure_default_admin
from src.utils.security import hash_password, verify_password

pytestmark = pytest.mark.database


class TestDefaultAdminForcedChange:
    def test_default_admin_is_created_with_must_change_password(self, temp_db):
        ensure_default_admin(db_path=temp_db)
        admin = crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=temp_db)
        assert admin["must_change_password"] == 1

    def test_ensure_default_admin_is_idempotent(self, temp_db):
        ensure_default_admin(db_path=temp_db)
        ensure_default_admin(db_path=temp_db)
        admin = crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=temp_db)
        assert admin is not None


class TestSetPassword:
    def test_set_password_clears_must_change_flag(self, temp_db):
        crud.create_user(
            "officer1", hash_password("Temp@123"), role="admin",
            must_change_password=True, db_path=temp_db,
        )
        crud.set_password("officer1", hash_password("NewStrongPass1"), db_path=temp_db)
        user = crud.get_user_by_username("officer1", db_path=temp_db)
        assert user["must_change_password"] == 0
        assert verify_password("NewStrongPass1", user["password_hash"])
        assert not verify_password("Temp@123", user["password_hash"])

    def test_set_password_unknown_username_returns_false(self, temp_db):
        assert crud.set_password("ghost", hash_password("x"), db_path=temp_db) is False


class TestForcePasswordChangeDialogLogic:
    def test_rejects_short_password(self, qapp):
        from ui.login_window import _ForcePasswordChangeDialog

        old_hash = hash_password("Admin@123")
        dialog = _ForcePasswordChangeDialog("admin", old_hash)
        dialog.new_password_field.setText("short")
        dialog.confirm_password_field.setText("short")
        dialog._submit()
        assert dialog.new_password_hash is None
        assert "at least" in dialog.error_label.text()

    def test_rejects_mismatched_confirmation(self, qapp):
        from ui.login_window import _ForcePasswordChangeDialog

        old_hash = hash_password("Admin@123")
        dialog = _ForcePasswordChangeDialog("admin", old_hash)
        dialog.new_password_field.setText("BrandNewPass1")
        dialog.confirm_password_field.setText("BrandNewPass2")
        dialog._submit()
        assert dialog.new_password_hash is None
        assert "match" in dialog.error_label.text().lower()

    def test_rejects_same_as_old_password(self, qapp):
        from ui.login_window import _ForcePasswordChangeDialog

        old_hash = hash_password("Admin@123456")
        dialog = _ForcePasswordChangeDialog("admin", old_hash)
        dialog.new_password_field.setText("Admin@123456")
        dialog.confirm_password_field.setText("Admin@123456")
        dialog._submit()
        assert dialog.new_password_hash is None

    def test_accepts_valid_new_password(self, qapp):
        from ui.login_window import _ForcePasswordChangeDialog

        old_hash = hash_password("Admin@123")
        dialog = _ForcePasswordChangeDialog("admin", old_hash)
        dialog.new_password_field.setText("BrandNewStrongPass1")
        dialog.confirm_password_field.setText("BrandNewStrongPass1")
        with patch.object(dialog, "accept") as mock_accept:
            dialog._submit()
            mock_accept.assert_called_once()
        assert dialog.new_password_hash is not None
        assert verify_password("BrandNewStrongPass1", dialog.new_password_hash)
