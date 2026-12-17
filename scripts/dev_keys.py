"""Creates the development signing keypair: private key for HIS, public key for the AI server.

Production keys are generated on the HIS machine; only the public file is copied to the AI server.
"""

from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

PRIVATE = Path.home() / ".his-ai" / "delegation_private.pem"
PUBLIC = Path(__file__).resolve().parents[1] / ".secrets" / "delegation_public.pem"


def main() -> None:
    if PRIVATE.exists():  # HIS signs with it: another copy of this folder only needs the public half
        key = serialization.load_pem_private_key(PRIVATE.read_bytes(), password=None)
    else:
        key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        PRIVATE.parent.mkdir(parents=True, exist_ok=True)
        PRIVATE.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    print(f"private: {PRIVATE}\npublic: {PUBLIC}")


if __name__ == "__main__":
    main()
