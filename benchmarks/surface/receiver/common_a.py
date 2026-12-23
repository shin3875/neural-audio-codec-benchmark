"""Untimed import for Surface Mono52. No source file is read by a timed receiver."""
import struct
import numpy as np

from report_d import read_rows

from paths import ASSETS as HERE
COMMON = HERE / "common"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_pcm(blob, hz):
    """Read a mono IEEE float32 WAV without quantizing or converting its samples."""
    check(blob[:4] == b"RIFF" and blob[8:12] == b"WAVE", "Expected little-endian WAV")
    pos, chunks = 12, {}
    while pos+8 <= len(blob):
        k,n = struct.unpack_from("<4sI",blob,pos)
        pos += 8
        chunks[k] = blob[pos:pos+n]
        pos += n+(n&1)
    check(struct.unpack_from("<HHIIHH",chunks[b"fmt "])==(3,1,hz,hz*4,4,32),
          f"Expected one mono IEEE-F32 channel at {hz} Hz")
    x=np.frombuffer(chunks[b"data"],dtype="<f4")
    check(len(x)==hz and np.isfinite(x).all(),"Need 1 s of finite PCM")
    return x.copy()


def slots(domain,hz):
    entries = read_rows(COMMON/"manifest.csv")
    rows = [r for r in entries if r["domain"]==domain and int(r["target_hz"])==hz]
    check(len(entries)==96 and [int(r["slot"]) for r in rows]==list(range(32)), f"{domain}/{hz}: source order")
    check(len({r["source_id"] for r in rows})==32, f"{domain}: duplicate source")
    for i,r in enumerate(rows):
        check(r["wav"]==f"{domain}/{hz}/{i:02d}.wav" and float(r["start_s"])==4 and float(r["end_s"])==5
              and int(r['start_frame'])==4*int(r['source_hz']) and int(r['end_frame'])==5*int(r['source_hz']),f"{domain}/{hz}/{i}: slice")
    return rows


def read_wavs(row):
    rate = int(row["sample_rate"])
    values, sources = [], []
    for r in slots(row["domain"],rate):
        values.append(read_pcm((COMMON/r["wav"]).read_bytes(),rate))
        sources.append(dict(clip_id=r["clip_id"],source_id=r["source_id"],slot=int(r["slot"]),
                            path="common/"+r["wav"],start_sec=float(r["start_s"]),duration_sec=1))
    return values,sources


def file_list(row):
    base=HERE/row["domain"]/"records"/row["record_key"]
    return [base/f"{i:02d}.bin" for i in range(32)]


def record_blobs(row):
    return [p.read_bytes() for p in file_list(row)]


def scalar_reference(row):
    """Second untimed unpacker, independent of the NumPy bit split in Wire.unpack."""
    _,sources=read_wavs(row)
    rate=int(row["sample_rate"])
    cb,frames=int(row["codebooks"]),int(row["frames"])
    fmt=row["wire_format"]
    width=12 if fmt=="SN44" else 10
    strides=(8,4,2,1) if fmt=="SN44" else [1]*cb
    codes=np.empty((32,cb,frames),dtype=np.int64)
    scales=np.ones((32,1),dtype=np.float32) if fmt.startswith("EC") else None
    for i,blob in enumerate(record_blobs(row)):
        check(len(blob)==int(row["expected_wire_bytes"]) and struct.unpack_from("<4sI",blob)==(fmt.encode(),rate),
              f"{fmt}/{i}: bad record geometry")
        off=8
        if fmt=="EC48":
            scales[i,0]=struct.unpack_from("<f",blob,off)[0]
            check(np.isfinite(scales[i,0]) and scales[i,0]>0, f"{fmt}/{i}: bad scale")
            off+=4
        payload=int.from_bytes(blob[off:],"big")
        bits=(len(blob)-off)*8
        for book,stride in enumerate(strides):
            for step in range(0,frames,stride):
                bits-=width
                codes[i,book,step:step+stride]=(payload >> bits) & ((1<<width)-1)
        check(bits==0, f"{fmt}/{i}: unexpected padding")
    return sources,codes,scales


def check_sources(rows):
    prior={}
    for domain,hz in {(row["domain"],row["sample_rate"]) for row in rows.values()}:
        for r in slots(domain,hz):
            keys=tuple(r[k] for k in ("clip_id","source_id","source_hz","start_frame","end_frame"))
            check(prior.setdefault((domain,r["slot"]),keys)==keys, "Same slot uses different sources")
