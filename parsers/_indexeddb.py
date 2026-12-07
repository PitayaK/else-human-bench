"""Read committed Chromium IndexedDB records directly; never open the live database with LevelDB.

Physical inputs: CURRENT manifest, live tables, current/recovery journals, referenced blobs.
Layouts: Chromium content/browser/indexed_db/docs/leveldb_coding_scheme.md and
LevelDB doc/{log_format,table_format}. Only the plain V8 data types used by chat
events are decoded. Unsupported objects are counted, never executed or guessed.
"""
import struct
from collections import Counter
from pathlib import Path


class Unsupported(ValueError):
    pass


def _crc_entry(i):
    for _ in range(8):
        i = (i >> 1) ^ (0x82f63b78 if i & 1 else 0)
    return i


_CRC = tuple(_crc_entry(i) for i in range(256))


def checksum(data):
    crc = 0xffffffff
    for byte in data:
        crc = _CRC[(crc ^ byte) & 255] ^ (crc >> 8)
    crc ^= 0xffffffff
    return (((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff


def varint(data, pos=0):
    number = 0
    for shift in range(0, 70, 7):
        byte = data[pos]
        pos += 1
        number |= (byte & 127) << shift
        if not byte & 128:
            return number, pos
    raise ValueError("invalid varint")


def string(data, pos):
    size, pos = varint(data, pos)
    if size > len(data) - pos:
        raise ValueError("truncated string")
    return data[pos:pos+size], pos + size


def unsnappy(data):
    length, pos = varint(data)
    if length > 128 * 1024 * 1024:
        raise Unsupported("oversized value")
    out = bytearray()
    while pos < len(data):
        code = data[pos]
        pos += 1
        kind = code & 3
        if kind == 0:
            size = code >> 2
            if size >= 60:
                width = size - 59
                size = int.from_bytes(data[pos:pos+width], "little")
                pos += width
            size += 1
            if size > length-len(out) or size > len(data)-pos:
                raise ValueError("invalid literal")
            out += data[pos:pos+size]
            pos += size
        else:
            if kind == 1:
                size = 4 + ((code >> 2) & 7)
                offset = ((code & 224) << 3) | data[pos]
                pos += 1
            else:
                width = 2 if kind == 2 else 4
                size = (code >> 2) + 1
                offset = int.from_bytes(data[pos:pos+width], "little")
                pos += width
            if offset == 0 or offset > len(out) or size > length-len(out):
                raise ValueError("invalid copy")
            # Copy patterns may overlap. Materialize at most the bytes we need.
            unit = out[len(out)-offset:len(out)-offset+min(size,offset)]
            out += (unit*((size+offset-1)//offset))[:size]
    if len(out) != length:
        raise ValueError("invalid decoded size")
    return bytes(out)


def _records(path):
    # Bound reads to bytes present at open time. Ignore incomplete trailing appends.
    with path.open("rb") as f:
        f.seek(0, 2)
        end = f.tell()
        f.seek(0)
        pending = None
        while f.tell() < end:
            block = f.read(min(32768, end-f.tell()))
            if not block:
                break
            pos = 0
            while pos+7 <= len(block):
                check, size, kind = struct.unpack_from("<IHB", block, pos)
                pos += 7
                if kind == 0 or pos+size > len(block):
                    break
                piece = block[pos:pos+size]
                pos += size
                if checksum(bytes([kind])+piece) != check:
                    raise ValueError("journal checksum mismatch")
                if kind == 1:
                    pending = None
                    yield piece
                elif kind == 2:
                    pending = bytearray(piece)
                elif kind in (3,4) and pending is not None:
                    pending.extend(piece)
                    if kind == 4:
                        yield bytes(pending)
                        pending = None


def _live_files(folder):
    name = (folder/"CURRENT").read_text().strip()
    if not name.startswith("MANIFEST-") or not name[9:].isdecimal():
        raise ValueError("invalid manifest pointer")
    tables = set()
    log, previous = 0, 0
    for data in _records(folder/name):
        pos = 0
        while pos < len(data):
            tag, pos = varint(data,pos)
            if tag == 1:
                _, pos = string(data,pos)
            elif tag in (2,3,4,9):
                value, pos = varint(data,pos)
                if tag == 2:
                    log = value
                elif tag == 9:
                    previous = value
            elif tag == 5:
                _, pos = varint(data,pos)
                _, pos = string(data,pos)
            elif tag in (6,7):
                _, pos = varint(data,pos)
                number, pos = varint(data,pos)
                if tag == 6:
                    tables.discard(number)
                else:
                    _, pos = varint(data,pos)
                    _, pos = string(data,pos)
                    _, pos = string(data,pos)
                    tables.add(number)
            else:
                raise Unsupported("unknown manifest format")
    for number in sorted(tables):
        file = folder/f"{number:06}.ldb"
        yield file if file.is_file() else file.with_suffix(".sst")
    yield from sorted(p for p in folder.glob("*.log") if p.stem.isdecimal()
                      and (int(p.stem) >= log or int(p.stem) == previous))


def _block(raw, start, size):
    if start+size+5 > len(raw):
        raise ValueError("invalid table block")
    data = raw[start:start+size]
    codec = raw[start+size]
    if checksum(raw[start:start+size+1]) != int.from_bytes(raw[start+size+1:start+size+5],"little"):
        raise ValueError("table checksum mismatch")
    if codec == 1:
        data = unsnappy(data)
    elif codec:
        raise Unsupported("unsupported table compression")
    end = len(data)-4*(1+int.from_bytes(data[-4:],"little"))
    if end < 0:
        raise ValueError("invalid restart directory")
    pos, key = 0, b""
    while pos < end:
        shared, pos = varint(data,pos)
        rest, pos = varint(data,pos)
        n, pos = varint(data,pos)
        if shared > len(key) or pos+rest+n > end:
            raise ValueError("invalid table entry")
        key = key[:shared] + data[pos:pos+rest]
        pos += rest
        yield key, data[pos:pos+n]
        pos += n


def _table(path):
    data = path.read_bytes()
    if len(data) < 48 or data[-8:] != bytes.fromhex("57fb808b247547db"):
        raise Unsupported("unknown table format")
    pos = len(data)-48
    for _ in range(2):
        _, pos = varint(data,pos)
    offset, pos = varint(data,pos)
    size, pos = varint(data,pos)
    for _, handle in _block(data,offset,size):
        offset, pos = varint(handle)
        size, pos = varint(handle,pos)
        for key, value in _block(data,offset,size):
            tag = int.from_bytes(key[-8:],"little")
            if len(key)<8 or tag&255 not in (0,1):
                raise ValueError("invalid internal key")
            yield tag >> 8, key[:-8], value if tag&255 else None


def _wal(path):
    for batch in _records(path):
        seq, count = struct.unpack_from("<QI",batch)
        pos = 12
        for i in range(count):
            kind = batch[pos]
            pos += 1
            if kind not in (0,1):
                raise Unsupported("unknown batch record")
            key, pos = string(batch,pos)
            value = None
            if kind:
                value, pos = string(batch,pos)
            yield seq+i, key, value


def _prefix(key):
    code = key[0]
    pos, fields = 1, []
    for size in ((code >> 5)+1, ((code >> 2)&7)+1, (code&3)+1):
        fields.append(int.from_bytes(key[pos:pos+size],"little"))
        pos += size
    return (*fields, key[pos:])


class _V8:
    """Documented primitive tags from v8/src/objects/value-serializer.cc."""
    def __init__(self, data):
        self.data, self.pos, self.objects = data, 0, []

    def number(self):
        n, self.pos = varint(self.data,self.pos)
        return n

    def tag(self):
        while self.data[self.pos] == 0:
            self.pos += 1
        tag = self.data[self.pos]
        self.pos += 1
        return tag

    def read(self, tag=None):
        tag = self.tag() if tag is None else tag
        if tag in b'"cS':
            word, self.pos = string(self.data,self.pos)
            return word.decode({34:"latin1",99:"utf-16-le",83:"utf-8"}[tag])
        if tag in b"UI":
            n = self.number()
            return n if tag == 85 else (n >> 1) ^ -(n & 1)
        if tag == 78:
            n, = struct.unpack_from("<d",self.data,self.pos)
            self.pos += 8
            return n
        if tag in b"_0-FT":
            return {84:True,70:False}.get(tag)
        if tag == ord("^"):
            return self.objects[self.number()]
        if tag not in b"oAa":
            raise Unsupported(f"unknown V8 tag {tag:02x}")
        array = tag != ord("o")
        length = self.number() if array else 0
        if length > len(self.data):
            raise Unsupported("oversized array")
        value = [None]*length if array else {}
        self.objects.append(value)
        if tag == ord("A"):
            for i in range(length):
                value[i] = self.read()
        terminator = {ord("o"):ord("{"),ord("A"):ord("$"),ord("a"):ord("@")}[tag]
        count = 0
        while (next_tag := self.tag()) != terminator:
            key = self.read(next_tag)
            item = self.read()
            if not array:
                value[key] = item
            elif isinstance(key,int) and 0 <= key < length:
                value[key] = item
            count += 1
        if self.number() != count or (array and self.number() != length):
            raise ValueError("invalid structured clone")
        return value


def _unwrap(folder, db, data, external):
    if data.startswith(b"\xff\x11\x01"):
        size, pos = varint(data,3)
        index, pos = varint(data,pos)
        if index != 0 or not external or external[0] != 0:
            raise Unsupported("unsupported external object")
        blob, pos = varint(external,1)
        # Load only Chromium's externalized structured-clone blob, never attachments.
        units, pos = varint(external,pos)
        mime = external[pos:pos+2*units].decode("utf-16-be")
        if mime != "application/vnd.blink-idb-value-wrapper":
            raise Unsupported("non-value blob")
        file = folder.with_suffix(".blob")/f"{db:x}"/f"{(blob>>8)&255:02x}"/f"{blob:x}"
        if size > 128*1024*1024 or file.stat().st_size != size:
            raise ValueError("blob size mismatch")
        data = file.read_bytes()
    if data.startswith(b"\xff\x11\x02"):
        data = unsnappy(data[3:])
    if not data.startswith(b"\xff"):
        raise Unsupported("unknown Blink header")
    version, pos = varint(data,1)
    if version >= 21:
        if data[pos] != 0xfe:
            raise Unsupported("unknown Blink trailer")
        pos += 13
    if data[pos:pos+2] not in (b"\xff\x0f",b"\xff\x10"):
        raise Unsupported("unknown V8 version")
    return _V8(data[pos+2:]).read()


def read_stores(folder, wanted, audit, *, key_filter=None):
    """Resolve newest revisions and deletion tombstones, decode only named stores."""
    latest = {}
    for file in _live_files(folder):
        entries = _wal(file) if file.suffix == ".log" else _table(file)
        for seq, k, v in entries:
            if k not in latest or seq > latest[k][0]:
                latest[k] = seq, v
    cells = {_prefix(k):v for k,(_,v) in latest.items() if v is not None}
    names = {}
    for (db,st,idx,key), v in cells.items():
        if st == 0 and idx == 0 and key.startswith(b"2"):
            n, pos = varint(key,1)
            if key[pos:] == b"\0":
                names[db,n] = v.decode("utf-16-be")
    audit["object_stores"] = len(names)
    audit["records_in_other_object_stores"] = sum(idx == 1 and names.get((db,st)) not in wanted for db,st,idx,_ in cells)
    counts, skipped = Counter(), Counter()
    for (db,st,idx,key), value in sorted(cells.items()):
        name = names.get((db,st))
        if idx != 1 or name not in wanted:
            continue
        counts[name] += 1
        if key_filter is not None:
            if not key.startswith(b"\x01"):
                continue
            units, start = varint(key,1)
            text_key = key[start:start+2*units].decode("utf-16-be")
            if not key_filter(name,text_key):
                continue
        try:
            _, pos = varint(value)
            obj = _unwrap(folder,db,value[pos:],cells.get((db,st,3,key)))
        except (ValueError, IndexError, TypeError, struct.error, RecursionError, OSError) as e:
            skipped[type(e).__name__] += 1
            continue
        yield name, obj
    audit["store_record_counts"] = dict(counts)
    audit["undecodable_records"] = dict(skipped)
