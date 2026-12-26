"""AES-256-GCM Encrypted Local Secret Vault & Ingest Secret-Redaction Gate.

Implements Section 1 of docs/VAULT_PRIORITIES_AND_LED_STATES.md:
- Hardware-accelerated OpenSSL libcrypto EVP_aes_256_gcm authenticated encryption
  via stdlib ctypes (zero external pip dependencies; works across Python 3.8–3.13).
- 256-bit machine key stored at 0400; encrypted vault file stored at 0600 on SSD.
- Secrets NEVER enter memory_nodes text, AttentionFrames, argv, or MCP responses;
  SalienceMemoryGraph receives only a CRITICAL_LOCKED VAULT_REF:<key> pointer.
"""

import base64
import ctypes
import ctypes.util
import json
import os
import re
import stat
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import GemmaOSConfig
from .gates import StorageBoundaryGate

_EVP_CTRL_GCM_SET_IVLEN = 0x09
_EVP_CTRL_GCM_GET_TAG = 0x10
_EVP_CTRL_GCM_SET_TAG = 0x11
_AES_256_KEY_BYTES = 32
_GCM_IV_BYTES = 12
_GCM_TAG_BYTES = 16

_SECRET_PATTERNS = (
    re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{25,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"(?i)\b(password|passwd|pwd|api_key|apikey|secret_key)\s*[:=]\s*['\"]?[^\s'\"]{4,}['\"]?"),
)


def scrub_potential_secrets(text: str) -> str:
    """Redacts inline credentials or tokens before text enters SQLite memory_nodes."""
    scrubbed = text
    for pat in _SECRET_PATTERNS:
        scrubbed = pat.sub("[REDACTED_BY_VAULT_GATE]", scrubbed)
    return scrubbed


class VaultIntegrityError(RuntimeError):
    """Raised when AES-256-GCM authentication tag verification fails."""


def _load_libcrypto() -> ctypes.CDLL:
    lib_name = ctypes.util.find_library("crypto") or "libcrypto.so.1.1"
    lib = ctypes.CDLL(lib_name)

    lib.EVP_CIPHER_CTX_new.argtypes = []
    lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p

    lib.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
    lib.EVP_CIPHER_CTX_free.restype = None

    lib.EVP_aes_256_gcm.argtypes = []
    lib.EVP_aes_256_gcm.restype = ctypes.c_void_p

    lib.EVP_EncryptInit_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.EVP_EncryptInit_ex.restype = ctypes.c_int

    lib.EVP_EncryptUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.EVP_EncryptUpdate.restype = ctypes.c_int

    lib.EVP_EncryptFinal_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.EVP_EncryptFinal_ex.restype = ctypes.c_int

    lib.EVP_DecryptInit_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.EVP_DecryptInit_ex.restype = ctypes.c_int

    lib.EVP_DecryptUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.EVP_DecryptUpdate.restype = ctypes.c_int

    lib.EVP_DecryptFinal_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.EVP_DecryptFinal_ex.restype = ctypes.c_int

    lib.EVP_CIPHER_CTX_ctrl.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.EVP_CIPHER_CTX_ctrl.restype = ctypes.c_int
    return lib


_LIBCRYPTO = _load_libcrypto()


def aes_256_gcm_encrypt(key: bytes, plaintext: bytes, aad: bytes = b"gemma-os-vault-v1") -> Dict[str, str]:
    if len(key) != _AES_256_KEY_BYTES:
        raise ValueError("AES-256-GCM requires a 32-byte key")
    iv = os.urandom(_GCM_IV_BYTES)
    ctx = _LIBCRYPTO.EVP_CIPHER_CTX_new()
    if not ctx:
        raise RuntimeError("EVP_CIPHER_CTX_new failed")
    try:
        cipher = _LIBCRYPTO.EVP_aes_256_gcm()
        if _LIBCRYPTO.EVP_EncryptInit_ex(ctx, cipher, None, None, None) != 1:
            raise RuntimeError("EVP_EncryptInit_ex cipher failed")
        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_IVLEN, _GCM_IV_BYTES, None) != 1:
            raise RuntimeError("EVP_CTRL_GCM_SET_IVLEN failed")
        if _LIBCRYPTO.EVP_EncryptInit_ex(ctx, None, None, key, iv) != 1:
            raise RuntimeError("EVP_EncryptInit_ex key/iv failed")

        outlen = ctypes.c_int(0)
        if aad:
            if _LIBCRYPTO.EVP_EncryptUpdate(ctx, None, ctypes.byref(outlen), aad, len(aad)) != 1:
                raise RuntimeError("EVP_EncryptUpdate AAD failed")

        outbuf = ctypes.create_string_buffer(len(plaintext) + 16)
        if _LIBCRYPTO.EVP_EncryptUpdate(ctx, outbuf, ctypes.byref(outlen), plaintext, len(plaintext)) != 1:
            raise RuntimeError("EVP_EncryptUpdate body failed")
        ct_len = outlen.value

        finbuf = ctypes.create_string_buffer(16)
        finlen = ctypes.c_int(0)
        if _LIBCRYPTO.EVP_EncryptFinal_ex(ctx, finbuf, ctypes.byref(finlen)) != 1:
            raise RuntimeError("EVP_EncryptFinal_ex failed")
        ciphertext = outbuf.raw[:ct_len] + finbuf.raw[: finlen.value]

        tagbuf = ctypes.create_string_buffer(_GCM_TAG_BYTES)
        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_GET_TAG, _GCM_TAG_BYTES, tagbuf) != 1:
            raise RuntimeError("EVP_CTRL_GCM_GET_TAG failed")

        return {
            "v": "1",
            "alg": "AES-256-GCM",
            "iv": base64.b64encode(iv).decode("ascii"),
            "ct": base64.b64encode(ciphertext).decode("ascii"),
            "tag": base64.b64encode(tagbuf.raw).decode("ascii"),
        }
    finally:
        _LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)


def aes_256_gcm_decrypt(key: bytes, envelope: Dict[str, str], aad: bytes = b"gemma-os-vault-v1") -> bytes:
    if len(key) != _AES_256_KEY_BYTES:
        raise ValueError("AES-256-GCM requires a 32-byte key")
    iv = base64.b64decode(envelope["iv"])
    ct = base64.b64decode(envelope["ct"])
    tag = base64.b64decode(envelope["tag"])
    if len(iv) != _GCM_IV_BYTES or len(tag) != _GCM_TAG_BYTES:
        raise VaultIntegrityError("Malformed GCM IV or tag length")

    ctx = _LIBCRYPTO.EVP_CIPHER_CTX_new()
    if not ctx:
        raise RuntimeError("EVP_CIPHER_CTX_new failed")
    try:
        cipher = _LIBCRYPTO.EVP_aes_256_gcm()
        if _LIBCRYPTO.EVP_DecryptInit_ex(ctx, cipher, None, None, None) != 1:
            raise RuntimeError("EVP_DecryptInit_ex cipher failed")
        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_IVLEN, _GCM_IV_BYTES, None) != 1:
            raise RuntimeError("EVP_CTRL_GCM_SET_IVLEN failed")
        if _LIBCRYPTO.EVP_DecryptInit_ex(ctx, None, None, key, iv) != 1:
            raise RuntimeError("EVP_DecryptInit_ex key/iv failed")

        outlen = ctypes.c_int(0)
        if aad:
            if _LIBCRYPTO.EVP_DecryptUpdate(ctx, None, ctypes.byref(outlen), aad, len(aad)) != 1:
                raise VaultIntegrityError("AAD authentication setup failed")

        outbuf = ctypes.create_string_buffer(len(ct) + 16)
        if _LIBCRYPTO.EVP_DecryptUpdate(ctx, outbuf, ctypes.byref(outlen), ct, len(ct)) != 1:
            raise VaultIntegrityError("Ciphertext decryption failed")
        pt_len = outlen.value

        tag_mut = ctypes.create_string_buffer(tag, _GCM_TAG_BYTES)
        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_TAG, _GCM_TAG_BYTES, tag_mut) != 1:
            raise VaultIntegrityError("Setting GCM tag failed")

        finbuf = ctypes.create_string_buffer(16)
        finlen = ctypes.c_int(0)
        if _LIBCRYPTO.EVP_DecryptFinal_ex(ctx, finbuf, ctypes.byref(finlen)) != 1:
            raise VaultIntegrityError("AES-256-GCM authentication tag mismatch (tampered or wrong key)")

        return outbuf.raw[:pt_len] + finbuf.raw[: finlen.value]
    finally:
        _LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)


class EncryptedVault:
    """SSD-backed AES-256-GCM credential vault with zero-leak sudo execution."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        vault_path: Optional[str] = None,
        key_path: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.storage_gate = StorageBoundaryGate(cfg)
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.vault_path = os.path.abspath(vault_path or os.path.join(cfg.data_dir, "vault.aes256gcm"))
        self.key_path = os.path.abspath(key_path or os.path.join(cfg.data_dir, ".vault.key"))
        self.storage_gate.assert_allowed_storage_path(self.vault_path, purpose="open encrypted vault")
        self.storage_gate.assert_allowed_storage_path(self.key_path, purpose="open vault master key")
        self._lock = threading.RLock()
        self._master_key = self._load_or_create_master_key()

    def _load_or_create_master_key(self) -> bytes:
        if os.path.isfile(self.key_path):
            with open(self.key_path, "rb") as fh:
                key = fh.read()
            if len(key) != _AES_256_KEY_BYTES:
                raise VaultIntegrityError(f"Invalid master key length in {self.key_path}")
            return key

        key = os.urandom(_AES_256_KEY_BYTES)
        fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        try:
            os.write(fd, key)
        finally:
            os.close(fd)
        os.chmod(self.key_path, 0o400)
        return key

    def _read_store(self) -> Dict[str, Dict[str, Any]]:
        if not os.path.isfile(self.vault_path):
            return {}
        with open(self.vault_path, "r", encoding="utf-8") as fh:
            envelope = json.load(fh)
        plaintext = aes_256_gcm_decrypt(self._master_key, envelope)
        return json.loads(plaintext.decode("utf-8"))

    def _write_store(self, store: Dict[str, Dict[str, Any]]) -> None:
        raw_bytes = json.dumps(store, sort_keys=True).encode("utf-8")
        envelope = aes_256_gcm_encrypt(self._master_key, raw_bytes)
        tmp_path = self.vault_path + ".tmp"
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (json.dumps(envelope, sort_keys=True) + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.vault_path)
        os.chmod(self.vault_path, 0o600)

    def set_secret(self, key_name: str, secret_value: str, description: str = "") -> Dict[str, Any]:
        clean_key = key_name.strip()
        if not clean_key:
            raise ValueError("Vault key_name cannot be empty")
        with self._lock:
            store = self._read_store()
            now_ts = time.time()
            store[clean_key] = {
                "secret": secret_value,
                "description": description.strip(),
                "updated_at_epoch": now_ts,
            }
            self._write_store(store)
            mode_oct = oct(stat.S_IMODE(os.stat(self.vault_path).st_mode))
        return {
            "key_name": clean_key,
            "vault_ref": f"VAULT_REF:{clean_key}",
            "description": description.strip(),
            "updated_at_epoch": now_ts,
            "vault_mode_octal": mode_oct,
        }

    def get_secret(self, key_name: str) -> str:
        """Internal privileged accessor—never exposed directly over MCP stdout."""
        with self._lock:
            store = self._read_store()
        entry = store.get(key_name.strip())
        if entry is None:
            raise KeyError(f"Secret '{key_name}' not found in EncryptedVault")
        return str(entry["secret"])

    def has_secret(self, key_name: str) -> bool:
        with self._lock:
            return key_name.strip() in self._read_store()

    def delete_secret(self, key_name: str) -> bool:
        with self._lock:
            store = self._read_store()
            if key_name.strip() not in store:
                return False
            store.pop(key_name.strip(), None)
            self._write_store(store)
            return True

    def list_metadata(self) -> List[Dict[str, Any]]:
        """Returns safe metadata pointers only—zero secret values."""
        with self._lock:
            store = self._read_store()
        return [
            {
                "key_name": k,
                "vault_ref": f"VAULT_REF:{k}",
                "description": v.get("description", ""),
                "updated_at_epoch": v.get("updated_at_epoch", 0.0),
            }
            for k, v in sorted(store.items())
        ]

    def exec_sudo(
        self,
        argv: Sequence[str],
        *,
        key_name: str = "host_sudo_password",
        timeout_sec: Optional[float] = None,
    ) -> Tuple[int, str, str]:
        """Executes a root command piping the vaulted password over stdin (never in argv)."""
        if not argv:
            raise ValueError("exec_sudo requires non-empty command argv")
        secret = self.get_secret(key_name)
        eff_timeout = timeout_sec if timeout_sec is not None else self.cfg.http_request_timeout_seconds
        env = dict(os.environ)
        env["TMPDIR"] = self.cfg.tmp_dir

        proc = subprocess.run(
            ["sudo", "-S", "-k", "-p", ""] + list(argv),
            input=(secret + "\n").encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=eff_timeout,
            check=False,
        )
        out = proc.stdout.decode("utf-8", errors="replace").replace(secret, "[REDACTED]")
        err = proc.stderr.decode("utf-8", errors="replace").replace(secret, "[REDACTED]")
        return int(proc.returncode), out, err
