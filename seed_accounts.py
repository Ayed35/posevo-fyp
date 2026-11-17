"""Creates the two test accounts on this device (one admin, one user) with ONE-TIME passwords.
Both must change the password at the first sign-in, so the printed passwords stop working after that.
Run once:  python seed_accounts.py   (skips accounts that already exist)"""
from db import Store, temporary_password

ACCOUNTS = [("admin", "Trainer", "admin"), ("testuser", "Test User", "user")]


def main():
    s = Store()
    admin = None
    for username, name, role in ACCOUNTS:
        existing = s.find_user(username)
        if existing:
            print(f"{username}: already exists, unchanged")
            admin = admin or (existing if existing.role == "admin" else None)
            continue
        temp = temporary_password()
        u = s.create_user(username, name, temp, role=role, actor=None if role == "admin" else admin,
                          must_change=True)
        admin = admin or (u if role == "admin" else None)
        print(f"{username} ({role}): one-time password {temp}")


if __name__ == "__main__":
    main()
