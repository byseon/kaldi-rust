import hashlib, itertools, json, math, os, random, re, shutil, stat, unicodedata, zipfile
from pathlib import Path, PurePosixPath

HANGUL_RE = re.compile(r"[가-힣]+")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _zip_parts(name: str) -> list[str]:
    parts = [p for p in name.replace("\\", "/").split("/") if p]
    return [] if not parts or parts[0] == "__MACOSX" or parts[-1].startswith("._") else parts


def _field(obj: dict, key: str):
    return next(
        (
            s[key]
            for s in (obj, *(v for v in obj.values() if isinstance(v, dict)))
            if s.get(key) not in (None, "")
        ),
        None,
    )


def read_labels(zip_path: str | os.PathLike[str]) -> list[dict]:
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if (
                info.is_dir()
                or not (parts := _zip_parts(info.filename))
                or not parts[-1].lower().endswith(".json")
            ):
                continue
            obj = json.loads(zf.read(info).decode("utf-8-sig"))
            if (
                not isinstance(obj, dict)
                or not isinstance(finfo := obj.get("file_info"), dict)
                or not isinstance(trans := obj.get("transcription"), dict)
            ):
                continue
            name, spk, reading, heard_txt = (
                _field(obj, "fileName"),
                finfo.get("speakerID"),
                trans.get("Reading"),
                trans.get("ReadingLabelText"),
            )
            if spk is None or not all(isinstance(x, str) for x in (name, reading, heard_txt)):
                continue
            utt_id, speaker = (
                _nfc(PurePosixPath(name.strip().replace("\\", "/")).stem),
                str(spk).strip(),
            )
            prompt, heard = (
                tuple(HANGUL_RE.findall(_nfc(reading))),
                tuple(HANGUL_RE.findall(_nfc(heard_txt))),
            )
            if utt_id and speaker and prompt and heard:
                lvl = _field(obj, "SentenceSpeechLV")
                rows.append(
                    {
                        "id": utt_id,
                        "speaker": speaker,
                        "prompt": prompt,
                        "heard": heard,
                        "level": "" if lvl is None else _nfc(str(lvl).strip()),
                    }
                )
    return rows


def read_lex(path: str | os.PathLike[str]) -> dict[str, tuple[str, ...]]:
    lex: dict[str, tuple[str, ...]] = {}
    with open(path, encoding="utf-8-sig") as f:
        for parts in (line.split() for line in f):
            try:
                if len(parts) >= 6 and all(math.isfinite(float(x)) for x in parts[1:5]):
                    lex.setdefault(_nfc(parts[0]), tuple(parts[5:]))
            except ValueError:
                pass
    return lex


def select_pairs(rows, lex: dict[str, tuple[str, ...]], limit: int) -> list[tuple]:
    controls, cases = {}, []
    for row in sorted(rows, key=lambda r: str(r["id"])):
        prompt, heard = tuple(row["prompt"]), tuple(row["heard"])
        if prompt and heard == prompt:
            controls.setdefault(prompt, []).append(row)
        elif (
            prompt
            and len(heard) == len(prompt)
            and len(wdiffs := [i for i, (p, h) in enumerate(zip(prompt, heard)) if p != h]) == 1
        ):
            wi = wdiffs[0]
            tp, hp = (
                lex.get(prompt[wi]) or lex.get(_nfc(prompt[wi])),
                lex.get(heard[wi]) or lex.get(_nfc(heard[wi])),
            )
            if (
                tp
                and hp
                and len(tp) == len(hp)
                and len(pdiffs := [i for i, (a, b) in enumerate(zip(tp, hp)) if a != b]) == 1
            ):
                cases.append((row, prompt, wi, pdiffs[0], tp[pdiffs[0]], hp[pdiffs[0]]))
    pairs, used, cap = [], set(), None if limit is None else max(limit, 0)
    for case, prompt, wi, pi, tphone, rphone in cases:
        if cap is not None and len(pairs) >= cap:
            break
        cid = str(case["id"])
        if (
            cid not in used
            and (
                ctrl := next(
                    (
                        c
                        for c in controls.get(prompt, ())
                        if str(c["id"]) not in used and str(c["speaker"]) != str(case["speaker"])
                    ),
                    None,
                )
            )
            is not None
        ):
            used.update((cid, str(ctrl["id"])))
            pairs.append((case, ctrl, wi, pi, tphone, rphone))
    return pairs


def select_train(rows, excluded_speakers, limit: int, seed: int = 762) -> list[dict]:
    excluded, by_spk = {str(s) for s in (excluded_speakers or ())}, {}
    for row in rows:
        spk, prompt = str(row["speaker"]), tuple(row["prompt"])
        if (
            spk not in excluded
            and prompt
            and tuple(row["heard"]) == prompt
            and _nfc(str(row.get("level", "")).strip()) == "상"
        ):
            by_spk.setdefault(spk, []).append(row)
    rng, speakers = random.Random(seed), sorted(by_spk)
    rng.shuffle(speakers)
    for spk in speakers:
        by_spk[spk].sort(key=lambda r: str(r["id"]))
        rng.shuffle(by_spk[spk])
    return list(
        itertools.islice(
            (
                r
                for g in itertools.zip_longest(*(by_spk[s] for s in speakers))
                for r in g
                if r is not None
            ),
            None if limit is None else max(limit, 0),
        )
    )


class Wavs:
    def __init__(self, zip_path: str | os.PathLike[str], outdir: str | os.PathLike[str]):
        self.zip_path, self.outdir, self._zf, self._members = (
            Path(zip_path),
            Path(outdir).resolve(),
            None,
            {},
        )

    def __enter__(self) -> "Wavs":
        self.outdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._zf, self._members = zipfile.ZipFile(self.zip_path), {}
        try:
            for info in self._zf.infolist():
                if (
                    info.is_dir()
                    or not (parts := _zip_parts(info.filename))
                    or (member := PurePosixPath(_nfc(parts[-1]))).suffix.lower() != ".wav"
                ):
                    continue
                if (
                    member.stem in self._members
                    or "\x00" in info.filename
                    or stat.S_ISLNK(info.external_attr >> 16)
                    or member.stem in {"", ".", ".."}
                ):
                    raise ValueError(f"Invalid or duplicate wav member: {info.filename}")
                self._members[member.stem] = info
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf, self._members = None, {}

    def path(self, id: str) -> Path:
        if self._zf is None:
            raise RuntimeError("Wavs must be used as a context manager")
        key = _nfc(str(id))
        info = self._members[key]
        digest = hashlib.sha256(f"{key}:{info.CRC}:{info.file_size}".encode("utf-8")).hexdigest()
        dst, tmp = self.outdir / f"{digest}.wav", self.outdir / f".{digest}.{os.getpid()}.tmp"
        if not dst.exists():
            try:
                with (
                    self._zf.open(info) as src,
                    os.fdopen(
                        os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb"
                    ) as out,
                ):
                    shutil.copyfileobj(src, out)
                os.replace(tmp, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        return dst
