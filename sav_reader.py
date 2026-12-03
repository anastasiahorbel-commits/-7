"""
Мінімальний читач SPSS .sav (чистий Python + numpy).

Навіщо: якщо в середовищі немає `pyreadstat`, цей модуль дозволяє прочитати
лише потрібні змінні з великих файлів (EVS/WVS ~ 200-500 МБ) без завантаження
усього файлу в пам'ять.

Підтримується: байт-стиснені .sav (compression=1) та нестиснені (0),
числові змінні та короткі рядкові (<= 8 символів), мітки змінних і значень,
довгі імена змінних. zlib-стиснений .zsav НЕ підтримується.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

SYSMIS = -1.7976931348623157e308  # значення "system-missing" у .sav


@dataclass
class SavMeta:
    n_cases: int
    n_slots: int
    names: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)          # name -> variable label
    value_labels: dict = field(default_factory=dict)    # name -> {value: label}
    widths: dict = field(default_factory=dict)          # name -> 0 (numeric) | width
    slot_of: dict = field(default_factory=dict)         # name -> slot index
    compression: int = 0
    bias: float = 100.0
    data_start: int = 0
    encoding: str = "utf-8"


def _dec(b: bytes, enc: str) -> str:
    try:
        return b.decode(enc).rstrip()
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace").rstrip()


def read_sav_meta(path: str) -> SavMeta:
    """Читає словник (метадані) .sav без читання даних."""
    with open(path, "rb") as f:
        head = f.read(176)
        if head[:4] not in (b"$FL2", b"$FL3"):
            raise ValueError("Це не .sav файл (очікувався заголовок $FL2/$FL3).")
        # визначаємо порядок байтів за layout_code (має бути 2 або 3)
        endian = "<" if struct.unpack("<i", head[64:68])[0] in (2, 3) else ">"
        if endian == ">":
            raise NotImplementedError("Big-endian .sav не підтримується.")
        _, nominal, compression, _w, ncases = struct.unpack("<5i", head[64:84])
        bias = struct.unpack("<d", head[84:92])[0]
        if compression == 2:
            raise NotImplementedError("zlib-стиснений .zsav не підтримується.")

        meta = SavMeta(n_cases=ncases, n_slots=nominal, compression=compression, bias=bias)
        records = []          # (short_name, width, label) для кожного type-2 запису (слота)
        long_names = {}
        pending_vl = []       # [(labels_dict)] до наступного record 4
        enc = "utf-8"

        while True:
            rt = struct.unpack("<i", f.read(4))[0]
            if rt == 2:
                typ, has_label, n_miss, _pf, _wf = struct.unpack("<5i", f.read(20))
                name = f.read(8)
                label = ""
                if has_label:
                    ln = struct.unpack("<i", f.read(4))[0]
                    raw = f.read(ln)
                    f.read((-ln) % 4)
                    label = raw
                if n_miss:
                    f.read(abs(n_miss) * 8)
                records.append((name, typ, label))
            elif rt == 3:
                n = struct.unpack("<i", f.read(4))[0]
                d = {}
                for _ in range(n):
                    val = f.read(8)
                    ln = f.read(1)[0]
                    lab = f.read(ln)
                    f.read((-(1 + ln)) % 8)
                    d[val] = lab
                pending_vl.append(d)
            elif rt == 4:
                n = struct.unpack("<i", f.read(4))[0]
                idx = struct.unpack(f"<{n}i", f.read(4 * n))
                d = pending_vl.pop(0) if pending_vl else {}
                for i in idx:
                    meta.value_labels.setdefault(i - 1, {}).update(d)
            elif rt == 6:
                n = struct.unpack("<i", f.read(4))[0]
                f.read(80 * n)
            elif rt == 7:
                sub, size, count = struct.unpack("<3i", f.read(12))
                payload = f.read(size * count)
                if sub == 3:
                    code = struct.unpack("<8i", payload[:32])[7]
                    if code == 65001:
                        enc = "utf-8"
                    elif code in (1252, 1250, 28591):
                        enc = "cp1252"
                elif sub == 13:
                    for item in payload.split(b"\t"):
                        if b"=" in item:
                            s, l = item.split(b"=", 1)
                            long_names[s.strip().decode("ascii", "replace")] = l.decode("ascii", "replace").strip()
                elif sub == 20:
                    e = payload.decode("ascii", "ignore").strip().lower()
                    if e in ("utf-8", "utf8"):
                        enc = "utf-8"
            elif rt == 999:
                f.read(4)
                break
            else:
                raise ValueError(f"Невідомий тип запису {rt} у словнику .sav")
        meta.data_start = f.tell()

    meta.encoding = enc
    # збираємо змінні (слот = індекс type-2 запису, включно з продовженнями)
    slot_vars = {}
    for slot, (raw_name, typ, label) in enumerate(records):
        if typ == -1:
            continue
        short = raw_name.decode("ascii", "replace").strip()
        name = long_names.get(short, short)
        meta.names.append(name)
        meta.widths[name] = typ
        meta.slot_of[name] = slot
        meta.labels[name] = _dec(label, enc) if label else ""
        slot_vars[slot] = (name, typ)

    # перетворюємо мітки значень: ключі слотів -> імена, ключі значень -> числа
    vl = {}
    for slot, d in meta.value_labels.items():
        if slot not in slot_vars:
            continue
        name, typ = slot_vars[slot]
        out = {}
        for k, v in d.items():
            key = struct.unpack("<d", k)[0] if typ == 0 else _dec(k, enc)
            out[key] = _dec(v, enc)
        vl[name] = out
    meta.value_labels = vl
    return meta


def _iter_raw_chunks(path: str, meta: SavMeta, chunk_blocks: int = 300_000):
    """Генератор плоских потоків 8-байтових значень (uint64) у порядку слотів."""
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=meta.data_start)
    nwords = len(mm) // 8
    words = mm[: nwords * 8].reshape(nwords, 8)

    if meta.compression == 0:
        step = 1_000_000
        for a in range(0, nwords, step):
            yield np.ascontiguousarray(words[a:a + step]).view("<u8").ravel()
        return

    # 1) для кожного 8-байтового слова: скільки в ньому кодів 253 (літерал далі)
    n253 = np.empty(nwords, dtype=np.uint8)
    step = 4_000_000
    for a in range(0, nwords, step):
        n253[a:a + step] = (words[a:a + step] == 253).sum(axis=1)
    c = n253.tobytes()
    del n253

    # 2) знаходимо початки командних блоків (послідовне "перестрибування")
    starts = []
    j = 0
    app = starts.append
    while j < nwords:
        app(j)
        j += 1 + c[j]
    del c
    starts = np.asarray(starts, dtype=np.int64)

    # 3) декодуємо блоки партіями
    sysmis_bits = np.array([SYSMIS], dtype="<f8").view("<u8")[0]
    spaces_bits = np.frombuffer(b"        ", dtype="<u8")[0]
    for a in range(0, len(starts), chunk_blocks):
        st = starts[a:a + chunk_blocks]
        cmd = np.asarray(words[st])                      # (nb, 8) uint8
        raw = np.zeros(cmd.shape, dtype="<u8")
        small = (cmd >= 1) & (cmd <= 251)
        raw[small] = (cmd[small].astype("<f8") - meta.bias).view("<u8")
        raw[cmd == 255] = sysmis_bits
        raw[cmd == 254] = spaces_bits
        lit = cmd == 253
        if lit.any():
            rank = np.cumsum(lit, axis=1) - lit
            idx = (st[:, None] + 1 + rank)[lit]
            raw[lit] = np.ascontiguousarray(words[idx]).view("<u8").ravel()
        keep = cmd != 0
        end = cmd == 252
        flat_keep = keep.ravel()
        if end.any():
            first_end = int(np.argmax(end.ravel()))
            flat = raw.ravel()[:first_end]
            flat = flat[flat_keep[:first_end]]
            yield flat
            return
        yield raw.ravel()[flat_keep]


def read_sav_columns(path: str, columns: list[str], row_filter=None,
                     filter_columns: list[str] | None = None,
                     meta: SavMeta | None = None):
    """
    Читає лише вказані змінні. Повертає (dict name->ndarray, meta).

    row_filter(dict_of_arrays) -> bool-маска: дозволяє відкидати рядки ще під час
    читання (наприклад, залишити лише Німеччину), щоб не тримати в пам'яті все.
    filter_columns: змінні, потрібні для row_filter (читаються, але не повертаються).
    """
    meta = meta or read_sav_meta(path)
    need = list(dict.fromkeys(list(filter_columns or []) + list(columns)))
    missing = [c for c in need if c not in meta.slot_of]
    if missing:
        raise KeyError(f"Немає змінних у файлі: {missing}")
    slots = np.array([meta.slot_of[c] for c in need])
    out_chunks = []
    carry = np.empty(0, dtype="<u8")
    ns = meta.n_slots
    for flat in _iter_raw_chunks(path, meta):
        buf = np.concatenate([carry, flat]) if len(carry) else flat
        rows = len(buf) // ns
        if rows == 0:
            carry = buf
            continue
        mat = buf[: rows * ns].reshape(rows, ns)
        carry = buf[rows * ns:]
        sel = mat[:, slots]
        if row_filter is not None:
            part = {c: _decode_col(sel[:, i], meta.widths[c]) for i, c in enumerate(need)}
            m = row_filter(part)
            sel = sel[m]
        out_chunks.append(np.array(sel))
    allsel = np.concatenate(out_chunks) if out_chunks else np.empty((0, len(need)), "<u8")
    data = {c: _decode_col(allsel[:, i], meta.widths[c]) for i, c in enumerate(need)}
    data = {c: data[c] for c in columns}
    return data, meta


def _decode_col(col: np.ndarray, width: int) -> np.ndarray:
    col = np.ascontiguousarray(col)
    if width == 0:
        v = col.view("<f8").copy()
        v[v == SYSMIS] = np.nan
        return v
    # рядкова змінна: беремо перші 8 байтів
    return np.char.strip(col.view("S8").astype(str))
