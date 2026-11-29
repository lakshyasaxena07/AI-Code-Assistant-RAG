"""Input validation helpers shared by the API and storage layers."""
from __future__ import annotations
import re
from urllib.parse import urlparse

# repo ids are generated as 8 hex chars, but accept any safe slug. The id is
# interpolated into file names (<id>_vectors.pkl, <id>.gpickle), so path
# separators and ".." must never get through.
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_GITHUB_PATH_RE = re.compile(r"^/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?(?:\.git)?/?$")


def is_valid_repo_id(repo_id: object) -> bool:
    return isinstance(repo_id, str) and bool(_REPO_ID_RE.fullmatch(repo_id))


def validate_repo_id(repo_id: str) -> str:
    if not is_valid_repo_id(repo_id):
        raise ValueError("Invalid repo_id")
    return repo_id


def validate_github_url(url: str) -> str:
    """Accept only https://github.com/<owner>/<repo>[.git] URLs.

    Blocks ``ext::``/``file://``/``ssh`` transports and option-looking values
    that git would otherwise interpret.
    """
    url = (url or "").strip()
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ("github.com", "www.github.com")
        or parsed.username
        or parsed.password
        or parsed.port
        or parsed.query
        or parsed.fragment
        or not _GITHUB_PATH_RE.fullmatch(parsed.path)
    ):
        raise ValueError("Only https://github.com/<owner>/<repo> URLs are supported")
    return url
