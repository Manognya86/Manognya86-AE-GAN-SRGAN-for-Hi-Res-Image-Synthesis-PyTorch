"""Settings and secret keys of this computer.

The keys sign the logins, so nobody else may know them. They are made on the first start and kept in the
file .env, which is not part of the repository. Settings such as DATABASE_URL can be written there too.
"""
import os
import secrets
from pathlib import Path

FILE = Path(__file__).resolve().parent / ".env"
KEYS = ("SECRET_KEY", "JWT_SECRET_KEY")


def load(file: Path = FILE) -> None:
    """Put the settings into the environment. What is set there already is not changed."""
    if file.exists():
        for line in file.read_text(encoding="utf8").splitlines():
            name, sep, value = line.partition("=")
            if sep and not line.lstrip().startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))
    new = {name: secrets.token_hex(32) for name in KEYS if not os.environ.get(name)}
    if new:
        with open(file, "a", encoding="utf8") as f:
            f.write("".join(f"{name}={value}\n" for name, value in new.items()))
        os.environ.update(new)


load()
