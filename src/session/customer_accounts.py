"""
src/session/customer_accounts.py

Creating a customer's login from the admin Customers screen. Kept out of the
Qt code so the rules are unit-tested without a GUI.

Rules:
  * the customer must exist and be active;
  * one login per customer (a second would silently split their history);
  * usernames are unique and compared case-insensitively;
  * the password is stored hashed (PBKDF2) and flagged must_change_password, so
    the temporary password the administrator hands over only works once —
    the customer is forced to choose their own at first login;
  * the action is written to the audit log (never the password).
"""

from __future__ import annotations

from src.database import crud
from src.utils.security import hash_password

MIN_PASSWORD_LENGTH = 8   # same minimum the forced-password-change dialog enforces
MIN_USERNAME_LENGTH = 3


class CustomerLoginError(ValueError):
    """The login could not be created; the message is safe to show to the administrator."""


def create_customer_login(
    customer_id: str, username: str, temp_password: str, created_by: str, db_path=None
) -> int:
    username = username.strip()
    customer = crud.get_customer(customer_id, db_path=db_path)
    if customer is None:
        raise CustomerLoginError(f"Customer '{customer_id}' does not exist.")
    if customer["status"] != "active":
        raise CustomerLoginError("This customer is deactivated. Reactivate them before creating a login.")
    existing = crud.get_user_for_customer(customer_id, db_path=db_path)
    if existing:
        raise CustomerLoginError(f"This customer already has a login ('{existing['username']}').")
    if len(username) < MIN_USERNAME_LENGTH or any(c.isspace() for c in username):
        raise CustomerLoginError(f"Username must be at least {MIN_USERNAME_LENGTH} characters with no spaces.")
    if crud.get_user_by_username(username, db_path=db_path) or (
        username.lower() != username and crud.get_user_by_username(username.lower(), db_path=db_path)
    ):
        raise CustomerLoginError(f"The username '{username}' is already taken.")
    if len(temp_password) < MIN_PASSWORD_LENGTH:
        raise CustomerLoginError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")

    user_id = crud.create_user(
        username, hash_password(temp_password), role="customer", customer_id=customer_id,
        must_change_password=True, db_path=db_path,
    )
    crud.add_audit_log(
        created_by, "CREATE_CUSTOMER_LOGIN", "user", username,
        f"Created customer login '{username}' for {customer_id} (temporary password, change forced at first login)",
        db_path=db_path,
    )
    return user_id
