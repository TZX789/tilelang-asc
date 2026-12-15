"""Filesystem-backed Markdown knowledge cards."""

import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def default_knowledge_dir(repo_root: Path | None = None) -> Path:
    override = os.environ.get("TILELANG_HARNESS_KNOWLEDGE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(repo_root or _REPO_ROOT).resolve() / "knowledge"


def _relative(value):
    if (not isinstance(value, str) or not value or "\\" in value or "\x00" in value
            or Path(value).is_absolute() or PureWindowsPath(value).anchor or ".." in Path(value).parts):
        raise ValueError(f"invalid relative knowledge path: {value!r}")
    return Path(value)


def _unquote(value: str) -> str:
    value = value.strip()
    if value.startswith('"'):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, str):
                return parsed
        except ValueError:
            pass
    if len(value) >= 2 and value.startswith("'") and value.endswith("'"):
        return value[1:-1].replace("''", "'")
    return value


def _parse_list(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except ValueError:
            pass
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_unquote(part) for part in inner.split(",") if _unquote(part)]
    return [_unquote(value)] if _unquote(value) else []


def _parse_frontmatter(body: str) -> dict[str, object]:
    lines = body.splitlines()
    fields: dict[str, object] = {}
    if lines and lines[0] == "---" and "---" in lines[1:]:
        for line in lines[1:lines.index("---", 1)]:
            key, sep, value = line.partition(":")
            if not sep:
                continue
            key = key.strip()
            raw = value.strip()
            if not key or not raw:
                continue
            if key in ("tags", "arch", "target"):
                fields[key] = _parse_list(raw)
            else:
                fields[key] = _unquote(raw)
    return fields


def _title(body, fallback, frontmatter=None):
    fm = _parse_frontmatter(body) if frontmatter is None else frontmatter
    title = fm.get("title")
    if isinstance(title, str) and title:
        return title
    return next((line[2:].strip() for line in body.splitlines() if line.startswith("# ")), fallback)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _token_hits(token: str, text: str) -> bool:
    if token in text:
        return True
    if "-" in token or "_" in token:
        spaced = token.replace("-", " ").replace("_", " ")
        if spaced in text:
            return True
    return False


def _query_tokens(query: str) -> list[str]:
    seen: list[str] = []
    for raw in query.casefold().split():
        cleaned = raw.strip(".,;:!?()[]{}<>\"'`")
        tok = cleaned or raw
        if tok and tok not in seen:
            seen.append(tok)
    return seen


class LocalMarkdownKB:
    name: str = "local"

    def __init__(self, *, target_manifest=None, repo_root: Path | None = None,
                 core_knowledge_dir: Path | None = None, extra_dirs=None, project: str | None = None):
        self._project = project
        self._target = target_manifest.name if target_manifest else "core"
        self._repo_cards = (Path(repo_root or _REPO_ROOT) / "knowledge").resolve()
        self._roots = [("core", Path(core_knowledge_dir or default_knowledge_dir(repo_root)).resolve())]
        if target_manifest and target_manifest.knowledge_dir is not None:
            if target_manifest.root is None:
                raise ValueError("target knowledge_dir requires a manifest root")
            root = target_manifest.root.resolve()
            directory = (root / _relative(target_manifest.knowledge_dir)).resolve()
            if not directory.is_relative_to(root):
                raise ValueError("knowledge_dir escapes the target root")
            self._roots.append((self._target, directory))
        if extra_dirs is None:
            extra_dirs = filter(None, os.environ.get("TILELANG_HARNESS_KB_DIRS", "").split(os.pathsep))
        self._roots.extend((f"extra/{i}", Path(d).expanduser().resolve()) for i, d in enumerate(extra_dirs))
        self._append_project_distilled_roots()

    def _append_project_distilled_roots(self) -> None:
        from tilelang_harness.core.history import RUNTIME_DIR, resolve_project

        try:
            project_slug = resolve_project(self._project)
        except ValueError:
            return
        runtime_root = (Path.cwd().resolve() / RUNTIME_DIR).resolve()
        base = runtime_root / project_slug / "kb-distilled"
        if not base.is_dir():
            return
        existing_dirs = {root.resolve() for _, root in self._roots}
        scopes = ["core"]
        if self._target != "core":
            scopes.append(self._target)
        for scope in scopes:
            candidate = base / scope
            if not candidate.is_dir():
                continue
            resolved = candidate.resolve()
            if not resolved.is_relative_to(runtime_root) or resolved in existing_dirs:
                continue
            self._roots.append((f"distilled/{scope}", resolved))
            existing_dirs.add(resolved)

    def _iter_cards(self):
        for prefix, root in self._roots:
            if not root.is_dir():
                continue
            for card in root.rglob("*.md"):
                if not card.is_file() or not card.resolve().is_relative_to(root):
                    continue
                card_id = f"{prefix}/{card.relative_to(root).as_posix()}"
                if "\\" in card_id:
                    continue
                yield prefix, card_id, card

    def search(self, query="", *, target=None, limit=20):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        tokens = _query_tokens(query)
        records = []
        for prefix, card_id, card in self._iter_cards():
            body = card.read_text(encoding="utf-8")
            fm = _parse_frontmatter(body)
            title = _title(body, card.stem, frontmatter=fm)
            item = {"id": card_id, "source": prefix, "title": title}
            if not tokens:
                records.append((item, None))
                continue
            tags = fm.get("tags") if isinstance(fm.get("tags"), list) else []
            headings = "\n".join(_HEADING_RE.findall(body))
            fields = (
                (4.0, card_id.casefold()),
                (4.0, title.casefold()),
                (3.5, " ".join(tags).casefold()),
                (2.0, headings.casefold()),
                (1.0, body.casefold()),
            )
            searchable = f"{card_id}\n{title}\n{' '.join(tags)}\n{body}".casefold()
            matched = [tok for tok in tokens if _token_hits(tok, searchable)]
            if matched:
                records.append((item, (matched, fields)))

        if not tokens:
            return sorted((item for item, _ in records), key=lambda item: item["id"])[:limit]
        if not records or limit == 0:
            return []

        doc_count = len(records)
        doc_freq = {tok: 0 for tok in tokens}
        for _, info in records:
            for tok in info[0]:
                doc_freq[tok] += 1

        exact_hits = []
        partial_hits = []
        total_tokens = len(tokens)
        for item, (matched, fields) in records:
            score = 0.0
            for tok in matched:
                idf = math.log(1.0 + doc_count / (1.0 + doc_freq[tok]))
                tok_weight = 0.0
                for weight, field_text in fields:
                    if field_text and _token_hits(tok, field_text):
                        tok_weight += weight
                score += idf * tok_weight
            coverage = len(matched) / total_tokens
            entry = (coverage, score, item)
            if len(matched) == total_tokens:
                exact_hits.append(entry)
            else:
                partial_hits.append(entry)

        chosen = exact_hits if exact_hits else partial_hits
        chosen.sort(key=lambda row: (-row[0], -row[1], row[2]["id"]))
        return [row[2] for row in chosen[:limit]]

    def read(self, card_id, *, target=None):
        relative = _relative(card_id)
        if card_id.endswith(".md") and relative.as_posix() == card_id:
            for prefix, root in self._roots:
                if relative.is_relative_to(prefix):
                    card = root / relative.relative_to(prefix)
                    if card.is_file() and card.resolve().is_relative_to(root):
                        return card.read_text(encoding="utf-8")
        raise ValueError(f"knowledge card not found: {card_id!r}")

    def distill(self, entry, *, target=None):
        from tilelang_harness.core.history import RUNTIME_DIR, resolve_project, validate_slug

        if not isinstance(entry, Mapping):
            raise ValueError("distill must be an object")
        title, summary = entry.get("title"), entry.get("summary")
        if not _text(title) or not _text(summary):
            raise ValueError("title and summary must be non-empty strings")
        kind, body, tags = entry.get("kind", "note"), entry.get("body", ""), entry.get("tags", ())
        if kind not in ("pattern", "falsified", "playbook", "note") or not isinstance(body, str):
            raise ValueError("invalid card kind or body")
        if not isinstance(tags, (list, tuple)) or not all(_text(tag) for tag in tags):
            raise ValueError("tags must be a sequence of non-empty strings")
        slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-") or "note"
        rel = _relative(entry.get("id", slug))
        if not rel.name:
            raise ValueError("card id must include a filename")
        card_id = rel.as_posix() if rel.name.endswith(".md") else rel.as_posix() + ".md"

        explicit_output = entry.get("output_dir") is not None
        if explicit_output:
            output_dir = entry["output_dir"]
            if isinstance(output_dir, str) and not output_dir.strip():
                raise ValueError("output_dir must be a non-empty path")
            dest = Path(output_dir).expanduser()
        elif override := os.environ.get("TILELANG_HARNESS_KB_DISTILL_DIR", "").strip():
            dest = Path(override).expanduser()
        else:
            scope = validate_slug(self._target if target is None else target, "target")
            dest = Path.cwd().resolve() / RUNTIME_DIR / resolve_project(self._project) / "kb-distilled" / scope
            if dest.resolve() != dest:
                raise ValueError("default distillation directory must not traverse symlinks")
        dest = dest.resolve()
        path = (dest / card_id).resolve()
        if not path.is_relative_to(dest):
            raise ValueError("card path escapes output directory")
        if path.is_relative_to(self._repo_cards) and not (explicit_output and dest.is_relative_to(self._repo_cards)):
            raise ValueError("writing repository knowledge requires an explicit output_dir")

        fields = {"id": card_id, "title": title.strip(), "kind": kind, "tags": list(tags)}
        header = "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items())
        content = f"---\n{header}\n---\n\n# {title.strip()}\n\n{summary.strip()}\n"
        if body.strip():
            content += f"\n{body.strip()}\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(content)
                stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        return {"written": True, "id": card_id, "path": str(path)}
