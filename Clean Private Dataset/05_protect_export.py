"""Encrypt and decrypt local Strava files with a Fernet key."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from cryptography.fernet import Fernet, InvalidToken


def write_new_file(destination: Path, contents: bytes) -> None:
    """Write a private file and publish it only if the destination is free."""
    output = NamedTemporaryFile(dir=destination.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            output.write(contents)
        os.link(temporary_path, destination)
    finally:
        temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    keygen = commands.add_parser("keygen", help="create a new secret key")
    keygen.add_argument("key", type=Path)

    for command in ("encrypt", "decrypt"):
        operation = commands.add_parser(command)
        operation.add_argument("--key", type=Path, required=True)
        operation.add_argument("source", type=Path)
        operation.add_argument("destination", type=Path)

    args = parser.parse_args()

    try:
        if args.command == "keygen":
            write_new_file(args.key, Fernet.generate_key())
            return

        cipher = Fernet(args.key.read_bytes().strip())
        contents = args.source.read_bytes()
        if args.command == "encrypt":
            result = cipher.encrypt(contents)
        else:
            result = cipher.decrypt(contents)
        write_new_file(args.destination, result)
    except InvalidToken:
        parser.exit(1, "Decryption failed. Check the key and encrypted file.\n")
    except ValueError:
        parser.exit(1, "Invalid Fernet key. Use a key created with keygen.\n")
    except FileExistsError as error:
        parser.exit(1, f"Destination already exists: {error.filename2}\n")
    except OSError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
