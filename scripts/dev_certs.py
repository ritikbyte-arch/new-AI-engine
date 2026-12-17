"""Creates a small certificate authority and one certificate each for HIS and the AI server (mTLS).

For test and pilot networks. A hospital with its own certificate authority should issue these from it.
Run: uv run python scripts/dev_certs.py <folder> [AI server name or IP] [HIS name or IP]
"""

import datetime as dt
import ipaddress
import secrets
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import pkcs12
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

CA_DAYS, LEAF_DAYS = 1825, 397


def _key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=3072)


def _name(text: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])


def _san(host: str) -> x509.GeneralName:
    try:
        return x509.IPAddress(ipaddress.ip_address(host))
    except ValueError:
        return x509.DNSName(host)


def _builder(subject: str, issuer: x509.Name, key: rsa.RSAPrivateKey, days: int) -> x509.CertificateBuilder:
    now = dt.datetime.now(dt.UTC)
    return (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=days))
    )


def _write_key(path: Path, key: rsa.RSAPrivateKey) -> None:
    path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )


def make(folder: Path, ai_host: str = "127.0.0.1", his_host: str = "127.0.0.1") -> str:
    """Writes the files and returns HIS's certificate thumbprint (for ConnectorClientThumbprint)."""
    folder.mkdir(parents=True, exist_ok=True)
    ca_key = _key()
    ca_name = _name("HIS AI local CA")
    ca = (
        _builder("HIS AI local CA", ca_name, ca_key, CA_DAYS)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    (folder / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    # the CA key is not kept: no further certificate can be issued from this authority

    thumbprint = ""
    for who, host in (("ai", ai_host), ("his", his_host)):
        key = _key()
        cert = (
            _builder(f"his-ai {who}", ca_name, key, LEAF_DAYS)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([_san(host)]), critical=False)
            # each side is a server for one direction and a client for the other
            .add_extension(
                x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]),
                critical=False,
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False
            )
            .sign(ca_key, hashes.SHA256())
        )
        (folder / f"{who}.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        _write_key(folder / f"{who}.key", key)
        if who == "his":
            thumbprint = cert.fingerprint(hashes.SHA1()).hex().upper()  # the form .NET reports
            password = secrets.token_urlsafe(24)
            (folder / "his.pfx").write_bytes(
                pkcs12.serialize_key_and_certificates(
                    b"his", key, cert, [ca], serialization.BestAvailableEncryption(password.encode())
                )
            )
            (folder / "his.pfx.password").write_text(password, encoding="utf-8")
    return thumbprint


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    target = Path(sys.argv[1])
    if (target / "ca.pem").exists():
        raise SystemExit(f"{target} already has certificates; choose an empty folder.")
    print("HIS certificate thumbprint:", make(target, *sys.argv[2:4]))
