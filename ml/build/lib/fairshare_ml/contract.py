"""
The backend contract as Pydantic models (the backend uses Pydantic, so these can be imported directly).

    from fairshare_ml.contract import AnalyzeRequest, AnalyzeResponse
    request = AnalyzeRequest.model_validate(payload)                    # checks the input
    result = service.analyze(request.model_dump(exclude_none=True))
    AnalyzeResponse.model_validate(result)                              # checks the output

JSON Schema files for both are in schemas/ (written by  python -m fairshare_ml.contract schemas).
Extra fields in a request (repo_url, head_commit_sha, week_number, extra_parameters, ...) are accepted and ignored.
"""
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FACET_NAMES = ("code", "review", "testing", "docs", "coordination")
FLAGS = ("duplicated_code", "generated_files", "whitespace_only", "split_commits", "rubber_stamp_reviews")
WARNINGS = ("insufficient_data", "unmapped_authors", "model_unavailable")


class Member(BaseModel):
    member_id: str = Field(min_length=1)
    emails: list[str]


class Review(BaseModel):
    pr: int
    reviewer: str
    author: str
    comments: int = Field(ge=0)
    state: str
    submitted_at: str | None = None


class PullRequest(BaseModel):
    number: int
    author: str
    opened_at: str
    merged_at: str | None = None
    state: str | None = None
    additions: int = 0
    deletions: int = 0
    review_rounds: int = 0
    commits: list[str] = []
    closes: list[int] = []


class Issue(BaseModel):
    number: int
    author: str
    opened_at: str
    labels: list[str] = []
    closed_at: str | None = None


class AnalyzeRequest(BaseModel):
    """What the backend sends. reviews, pull_requests and issues are optional (they come from the GitHub API)."""

    model_config = ConfigDict(extra="allow")

    team_id: str = Field(min_length=1)
    repo_path: str = Field(min_length=1)
    members: list[Member] = Field(min_length=1)
    reviews: list[Review] | None = None
    pull_requests: list[PullRequest] | None = None
    issues: list[Issue] | None = None

    @model_validator(mode="after")
    def _unique_people(self):
        ids = [m.member_id for m in self.members]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate member_id")
        emails = [e.strip().lower() for m in self.members for e in m.emails]
        if len(emails) != len(set(emails)):
            raise ValueError("an email is listed for more than one member")
        return self


class Facets(BaseModel):
    code: float = Field(ge=0, le=1)
    review: float = Field(ge=0, le=1)
    testing: float = Field(ge=0, le=1)
    docs: float = Field(ge=0, le=1)
    coordination: float = Field(ge=0, le=1)


class Evidence(BaseModel):
    commit: str
    reason: str


class MemberReport(BaseModel):
    member_id: str
    share: float = Field(ge=0, le=1)
    facets: Facets
    flags: list[str]
    evidence: list[Evidence]

    @field_validator("flags")
    @classmethod
    def _known_flags(cls, flags):
        unknown = [f for f in flags if f not in FLAGS]
        if unknown:
            raise ValueError(f"unknown flag(s): {unknown}")
        return flags


class Imbalance(BaseModel):
    gini: float = Field(ge=0)
    label: Literal["balanced", "watch", "at risk"]


class AnalyzeResponse(BaseModel):
    """What the ML package returns. Shares add up to 1, except with the warning 'insufficient_data' (all 0)."""

    team_id: str
    model_version: str
    as_of: str
    members: list[MemberReport]
    imbalance: Imbalance
    warnings: list[str]

    @model_validator(mode="after")
    def _shares_add_up(self):
        total = sum(m.share for m in self.members)
        if "insufficient_data" in self.warnings:
            if total != 0:
                raise ValueError("insufficient_data results must have all shares 0")
        elif self.members and abs(total - 1.0) > 1e-6:
            raise ValueError(f"shares add up to {total}, not 1")
        return self


def schemas() -> dict:
    """The JSON Schemas of the request and the response."""
    return {"analyze_request": AnalyzeRequest.model_json_schema(), "analyze_response": AnalyzeResponse.model_json_schema()}


def write_schemas(folder) -> list[Path]:
    """Write analyze_request.schema.json and analyze_response.schema.json into folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, schema in schemas().items():
        path = folder / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        out.append(path)
    return out


if __name__ == "__main__":
    for written in write_schemas(sys.argv[1] if len(sys.argv) > 1 else "schemas"):
        print("wrote", written)
