import numpy as np
from numba import njit

RCON = np.array([0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36], dtype=np.uint8)

@njit
def _gf_mul(a, b):
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p

@njit
def expand_key(key_bytes, sbox):
    w = np.zeros((44, 4), dtype=np.uint8)
    for i in range(4):
        w[i] = key_bytes[4*i : 4*i+4]
    for i in range(4, 44):
        temp = w[i - 1].copy()
        if i % 4 == 0:
            # RotWord + SubWord + Rcon
            t0 = sbox[temp[1]] ^ RCON[i // 4]
            t1 = sbox[temp[2]]
            t2 = sbox[temp[3]]
            t3 = sbox[temp[0]]
            temp[0], temp[1], temp[2], temp[3] = t0, t1, t2, t3
        for j in range(4):
            w[i, j] = w[i - 4, j] ^ temp[j]
    return w

@njit
def _add_round_key(state, round_key):
    for c in range(4):
        for r in range(4):
            state[r, c] ^= round_key[c, r]

@njit
def _sub_bytes(state, sbox):
    for r in range(4):
        for c in range(4):
            state[r, c] = sbox[state[r, c]]

@njit
def _shift_rows(state):
    # Row 1 shift left 1
    t = state[1, 0]
    state[1, 0], state[1, 1], state[1, 2], state[1, 3] = state[1, 1], state[1, 2], state[1, 3], t
    # Row 2 shift left 2
    t0, t1 = state[2, 0], state[2, 1]
    state[2, 0], state[2, 1], state[2, 2], state[2, 3] = state[2, 2], state[2, 3], t0, t1
    # Row 3 shift left 3
    t = state[3, 3]
    state[3, 3], state[3, 2], state[3, 1], state[3, 0] = state[3, 2], state[3, 1], state[3, 0], t

@njit
def _inv_shift_rows(state):
    # Row 1 shift right 1
    t = state[1, 3]
    state[1, 3], state[1, 2], state[1, 1], state[1, 0] = state[1, 2], state[1, 1], state[1, 0], t
    # Row 2 shift right 2
    t0, t1 = state[2, 2], state[2, 3]
    state[2, 2], state[2, 3], state[2, 0], state[2, 1] = state[2, 0], state[2, 1], t0, t1
    # Row 3 shift right 3
    t = state[3, 0]
    state[3, 0], state[3, 1], state[3, 2], state[3, 3] = state[3, 1], state[3, 2], state[3, 3], t

@njit
def _mix_columns(state):
    for c in range(4):
        s0, s1, s2, s3 = state[0, c], state[1, c], state[2, c], state[3, c]
        state[0, c] = _gf_mul(0x02, s0) ^ _gf_mul(0x03, s1) ^ s2 ^ s3
        state[1, c] = s0 ^ _gf_mul(0x02, s1) ^ _gf_mul(0x03, s2) ^ s3
        state[2, c] = s0 ^ s1 ^ _gf_mul(0x02, s2) ^ _gf_mul(0x03, s3)
        state[3, c] = _gf_mul(0x03, s0) ^ s1 ^ s2 ^ _gf_mul(0x02, s3)

@njit
def _inv_mix_columns(state):
    for c in range(4):
        s0, s1, s2, s3 = state[0, c], state[1, c], state[2, c], state[3, c]
        state[0, c] = _gf_mul(0x0E, s0) ^ _gf_mul(0x0B, s1) ^ _gf_mul(0x0D, s2) ^ _gf_mul(0x09, s3)
        state[1, c] = _gf_mul(0x09, s0) ^ _gf_mul(0x0E, s1) ^ _gf_mul(0x0B, s2) ^ _gf_mul(0x0D, s3)
        state[2, c] = _gf_mul(0x0D, s0) ^ _gf_mul(0x09, s1) ^ _gf_mul(0x0E, s2) ^ _gf_mul(0x0B, s3)
        state[3, c] = _gf_mul(0x0B, s0) ^ _gf_mul(0x0D, s1) ^ _gf_mul(0x09, s2) ^ _gf_mul(0x0E, s3)

@njit
def encrypt_block(block, w, sbox):
    state = np.empty((4, 4), dtype=np.uint8)
    for c in range(4):
        for r in range(4):
            state[r, c] = block[4*c + r]
    _add_round_key(state, w[0:4])
    for rnd in range(1, 10):
        _sub_bytes(state, sbox)
        _shift_rows(state)
        _mix_columns(state)
        _add_round_key(state, w[4*rnd : 4*(rnd+1)])
    _sub_bytes(state, sbox)
    _shift_rows(state)
    _add_round_key(state, w[40:44])
    out = np.empty(16, dtype=np.uint8)
    for c in range(4):
        for r in range(4):
            out[4*c + r] = state[r, c]
    return out

@njit
def decrypt_block(block, w, inv_sbox):
    state = np.empty((4, 4), dtype=np.uint8)
    for c in range(4):
        for r in range(4):
            state[r, c] = block[4*c + r]
    _add_round_key(state, w[40:44])
    for rnd in range(9, 0, -1):
        _inv_shift_rows(state)
        _sub_bytes(state, inv_sbox)
        _add_round_key(state, w[4*rnd : 4*(rnd+1)])
        _inv_mix_columns(state)
    _inv_shift_rows(state)
    _sub_bytes(state, inv_sbox)
    _add_round_key(state, w[0:4])
    out = np.empty(16, dtype=np.uint8)
    for c in range(4):
        for r in range(4):
            out[4*c + r] = state[r, c]
    return out

@njit
def cbc_encrypt_raw(padded_data, w, iv, sbox):
    n_blocks = len(padded_data) // 16
    cipher = np.empty_like(padded_data)
    prev = iv.copy()
    for b in range(n_blocks):
        blk = padded_data[b*16 : (b+1)*16] ^ prev
        enc = encrypt_block(blk, w, sbox)
        cipher[b*16 : (b+1)*16] = enc
        prev = enc
    return cipher

@njit
def cbc_decrypt_raw(cipher_data, w, iv, inv_sbox):
    n_blocks = len(cipher_data) // 16
    plain = np.empty_like(cipher_data)
    prev = iv.copy()
    for b in range(n_blocks):
        c_blk = cipher_data[b*16 : (b+1)*16]
        dec = decrypt_block(c_blk, w, inv_sbox) ^ prev
        plain[b*16 : (b+1)*16] = dec
        prev = c_blk
    return plain

def aes_cbc_encrypt(data_bytes, key_bytes, iv_bytes, sbox):
    if len(key_bytes) != 16:
        raise ValueError('Kunci harus tepat 16 byte untuk AES-128.')
    if len(iv_bytes) != 16:
        raise ValueError('IV harus tepat 16 byte.')
    if len(sbox) != 256 or len(np.unique(sbox)) != 256:
        raise ValueError('S-box harus berupa permutasi 0..255.')
    sbox_u8 = np.asarray(sbox, dtype=np.uint8)
    key_u8 = np.frombuffer(key_bytes, dtype=np.uint8)
    iv_u8 = np.frombuffer(iv_bytes, dtype=np.uint8)
    pad_len = 16 - (len(data_bytes) % 16)
    padded = np.frombuffer(data_bytes + bytes([pad_len]) * pad_len, dtype=np.uint8)
    w = expand_key(key_u8, sbox_u8)
    return cbc_encrypt_raw(padded, w, iv_u8, sbox_u8).tobytes()

def aes_cbc_decrypt(cipher_bytes, key_bytes, iv_bytes, sbox, inv_sbox):
    if len(key_bytes) != 16:
        raise ValueError('Kunci harus tepat 16 byte untuk AES-128.')
    if len(iv_bytes) != 16:
        raise ValueError('IV harus tepat 16 byte.')
    if len(cipher_bytes) == 0 or len(cipher_bytes) % 16 != 0:
        raise ValueError('Ciphertext harus tidak kosong dan panjangnya kelipatan 16 byte.')
    sbox_u8 = np.asarray(sbox, dtype=np.uint8)
    inv_u8 = np.asarray(inv_sbox, dtype=np.uint8)
    key_u8 = np.frombuffer(key_bytes, dtype=np.uint8)
    iv_u8 = np.frombuffer(iv_bytes, dtype=np.uint8)
    c_u8 = np.frombuffer(cipher_bytes, dtype=np.uint8)
    w = expand_key(key_u8, sbox_u8)
    dec = cbc_decrypt_raw(c_u8, w, iv_u8, inv_u8).tobytes()
    pad_len = int(dec[-1])
    if pad_len < 1 or pad_len > 16 or dec[-pad_len:] != bytes([pad_len]) * pad_len:
        raise ValueError('Padding tidak valid: kunci, IV, atau ciphertext mungkin salah.')
    return dec[:-pad_len]