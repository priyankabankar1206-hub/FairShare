"""Dedicated test suite for Task B4 – GitHub Ingestion Improvements (Issues, Reviews, ETags, Resumption)."""

import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import MagicMock, AsyncMock, patch

import httpx
import pytest

from app.schemas.github import (
    IssueRecord,
    ReviewRecord,
    ReviewCommentRecord,
    PullRequestRecord,
    MinedCommit,
    IngestionCheckpoint,
)
from app.services.github.client import (
    GitHubService,
    parse_repo_url,
)
from app.services.github.exceptions import (
    GitHubRateLimitError,
    GitHubRepoNotFoundError,
    GitHubAuthError,
    GitHubError,
)
from app.services.github.ingestion import (
    IngestionOrchestrator,
    get_ingestion_orchestrator,
)
from app.services.job_service import get_job_service


# ==============================================================================
# 1. Issue Ingestion & Pull Request Filtering Tests
# ==============================================================================

@pytest.mark.anyio
async def test_fetch_issues_excludes_pull_requests(monkeypatch):
    """Verify that pull requests returned in /issues endpoint are filtered out."""
    service = GitHubService(token="dummy_token")

    # Sample response from GitHub /issues containing 1 genuine issue and 1 PR
    mock_issues_response = [
        {
            "id": 1001,
            "number": 1,
            "title": "Fix login bug",
            "state": "open",
            "user": {"login": "student1"},
            "labels": [{"name": "bug"}, {"name": "priority-high"}],
            "created_at": "2026-03-01T10:00:00Z",
            "closed_at": None,
            # Genuine issue: NO "pull_request" key
        },
        {
            "id": 1002,
            "number": 2,
            "title": "PR: Refactor auth module",
            "state": "open",
            "user": {"login": "student2"},
            "labels": [{"name": "refactor"}],
            "created_at": "2026-03-02T11:00:00Z",
            "closed_at": None,
            "pull_request": {"url": "https://api.github.com/repos/org/repo/pulls/2"},  # Should be excluded!
        },
    ]

    async def mock_get(client, url, headers=None, params=None):
        req = httpx.Request("GET", url)
        return httpx.Response(
            200,
            json=mock_issues_response,
            headers={"ETag": '"issue_etag_v1"', "Link": '<...>; rel="last"'},
            request=req,
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    records, has_next, new_etag, not_mod = await service.fetch_issues_page(
        "org", "repo", page=1, per_page=30, return_etag_info=True
    )

    # Only the genuine issue should be returned
    assert len(records) == 1
    assert records[0].number == 1
    assert records[0].title == "Fix login bug"
    assert records[0].author_login == "student1"
    assert records[0].labels == ["bug", "priority-high"]
    assert records[0].state == "open"
    assert not_mod is False
    assert new_etag == '"issue_etag_v1"'


@pytest.mark.anyio
async def test_fetch_issues_pagination_and_backwards_compat(monkeypatch):
    """Verify pagination flags and backwards compatible (records, has_next) return shape."""
    service = GitHubService()

    mock_issues = [
        {
            "id": 101,
            "number": 10,
            "title": "Task 1",
            "state": "closed",
            "user": {"login": "alice"},
            "labels": ["enhancement"],
            "created_at": "2026-01-01T00:00:00Z",
            "closed_at": "2026-01-02T00:00:00Z",
        }
    ]

    async def mock_get(client, url, headers=None, params=None):
        req = httpx.Request("GET", url)
        return httpx.Response(
            200,
            json=mock_issues,
            headers={"Link": '<https://api.github.com/repos/o/r/issues?page=2>; rel="next"'},
            request=req,
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    # Call with return_etag_info=False (default backwards compatible shape)
    records, has_next = await service.fetch_issues_page("o", "r", page=1, per_page=1)
    assert len(records) == 1
    assert has_next is True
    assert records[0].closed_at is not None
    assert records[0].labels == ["enhancement"]


# ==============================================================================
# 2. PR Review & Review Comment Ingestion Tests
# ==============================================================================

@pytest.mark.anyio
async def test_fetch_pr_reviews(monkeypatch):
    """Verify fetching and parsing of Pull Request reviews."""
    service = GitHubService(token="secret_token")

    mock_reviews = [
        {
            "id": 5001,
            "user": {"login": "reviewer1"},
            "state": "APPROVED",
            "submitted_at": "2026-02-15T14:30:00Z",
            "body": "LGTM! Excellent implementation.",
        },
        {
            "id": 5002,
            "user": {"login": "reviewer2"},
            "state": "CHANGES_REQUESTED",
            "submitted_at": "2026-02-16T09:15:00Z",
            "body": "Please add unit tests.",
        },
    ]

    async def mock_get(client, url, headers=None, params=None):
        req = httpx.Request("GET", url)
        assert "Authorization" in headers
        assert "pulls/42/reviews" in url
        return httpx.Response(
            200,
            json=mock_reviews,
            headers={"ETag": '"rev_etag_42"'},
            request=req,
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    records, has_next, new_etag, not_mod = await service.fetch_pull_request_reviews_page(
        "owner", "repo", pull_number=42, return_etag_info=True
    )

    assert len(records) == 2
    assert records[0].id == 5001
    assert records[0].pull_request_number == 42
    assert records[0].reviewer_login == "reviewer1"
    assert records[0].state == "APPROVED"
    assert records[0].body == "LGTM! Excellent implementation."

    assert records[1].id == 5002
    assert records[1].state == "CHANGES_REQUESTED"
    assert new_etag == '"rev_etag_42"'
    assert not_mod is False


@pytest.mark.anyio
async def test_fetch_pr_review_comments(monkeypatch):
    """Verify fetching and parsing of Pull Request review comments."""
    service = GitHubService()

    mock_comments = [
        {
            "id": 9001,
            "pull_request_review_id": 5002,
            "user": {"login": "reviewer2"},
            "path": "app/services/auth.py",
            "line": 45,
            "created_at": "2026-02-16T09:20:00Z",
        }
    ]

    async def mock_get(client, url, headers=None, params=None):
        req = httpx.Request("GET", url)
        assert "pulls/42/comments" in url
        return httpx.Response(
            200,
            json=mock_comments,
            headers={"ETag": '"comm_etag_42"'},
            request=req,
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    records, has_next, new_etag, not_mod = await service.fetch_pull_request_review_comments_page(
        "owner", "repo", pull_number=42, return_etag_info=True
    )

    assert len(records) == 1
    assert records[0].id == 9001
    assert records[0].pull_request_number == 42
    assert records[0].review_id == 5002
    assert records[0].author_login == "reviewer2"
    assert records[0].path == "app/services/auth.py"
    assert records[0].line == 45
    assert not_mod is False


# ==============================================================================
# 3. ETag Conditional Requests & HTTP 304 Handling
# ==============================================================================

@pytest.mark.anyio
async def test_etag_conditional_request_304_not_modified(monkeypatch):
    """Verify sending If-None-Match header and handling HTTP 304 without error."""
    service = GitHubService()

    captured_headers = {}

    async def mock_get(client, url, headers=None, params=None):
        captured_headers.update(headers or {})
        req = httpx.Request("GET", url)
        # Simulate GitHub 304 Not Modified when ETag matches
        return httpx.Response(304, request=req)

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    # 1. Test PRs with ETag
    prs, has_next_pr, pr_etag, pr_not_mod = await service.fetch_pull_requests_page(
        "owner", "repo", etag='"cached_pr_etag"', return_etag_info=True
    )
    assert captured_headers.get("If-None-Match") == '"cached_pr_etag"'
    assert prs == []
    assert has_next_pr is False
    assert pr_not_mod is True
    assert pr_etag == '"cached_pr_etag"'

    # 2. Test Issues with ETag
    issues, has_next_iss, iss_etag, iss_not_mod = await service.fetch_issues_page(
        "owner", "repo", etag='"cached_iss_etag"', return_etag_info=True
    )
    assert captured_headers.get("If-None-Match") == '"cached_iss_etag"'
    assert issues == []
    assert iss_not_mod is True

    # 3. Test Reviews with ETag
    revs, has_next_rev, r_etag, rev_not_mod = await service.fetch_pull_request_reviews_page(
        "owner", "repo", pull_number=1, etag='"cached_rev_etag"', return_etag_info=True
    )
    assert revs == []
    assert rev_not_mod is True


# ==============================================================================
# 4. Rate Limiting Tests (Retry-After, Reset Timestamps)
# ==============================================================================

@pytest.mark.anyio
async def test_github_rate_limit_raising_and_headers(monkeypatch):
    """Verify GitHubRateLimitError is raised on 403/429 with Retry-After or X-RateLimit-Reset."""
    service = GitHubService()

    async def mock_rate_limited(client, url, headers=None, params=None):
        req = httpx.Request("GET", url)
        return httpx.Response(
            403,
            json={"message": "API rate limit exceeded"},
            headers={
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(int(time.time()) + 120),
                "Retry-After": "120",
            },
            request=req,
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_rate_limited)

    with pytest.raises(GitHubRateLimitError) as exc_info:
        await service.fetch_issues_page("owner", "repo")

    assert exc_info.value.retry_after_seconds == 120
    assert "rate limit exceeded" in str(exc_info.value).lower()


# ==============================================================================
# 5. Full Orchestration, Deduplication, & Checkpoint Resumption
# ==============================================================================

@pytest.mark.anyio
async def test_orchestrator_full_sync_with_issues_reviews_etags(monkeypatch):
    """Test full execution of IngestionOrchestrator syncing commits, PRs, reviews, and issues."""
    temp_dir = tempfile.mkdtemp(prefix="fairshare_b4_test_")
    try:
        orchestrator = IngestionOrchestrator(base_data_dir=temp_dir)
        team_id = "team-b4-sync-test"

        # Mock cloning and mining
        monkeypatch.setattr(
            orchestrator.github,
            "clone_repository_temporarily",
            lambda url, token: "/tmp/fake_clone",
        )
        monkeypatch.setattr(
            orchestrator.github,
            "cleanup_temporary_clone",
            lambda path: None,
        )
        fake_commit = MinedCommit(
            sha="abcdef1234567890abcdef1234567890abcdef12",
            author={"name": "Dev", "email": "dev@team.com"},
            message="Feature commit",
            additions=10,
            deletions=2,
        )
        monkeypatch.setattr(
            orchestrator.github,
            "mine_repository_commits",
            lambda path, max_commits=None, resume_after_sha=None: [fake_commit],
        )

        # Mock PR page
        fake_pr = PullRequestRecord(
            id=201,
            number=1,
            title="Initial PR",
            author_login="student_a",
            state="closed",
            created_at=datetime.now(timezone.utc),
            merged_at=datetime.now(timezone.utc),
            comments_count=1,
        )
        async def mock_fetch_prs(owner, repo, page=1, per_page=30, state="all", etag=None, return_etag_info=False):
            return ([fake_pr], False, '"pr_etag_v1"', False)

        monkeypatch.setattr(orchestrator.github, "fetch_pull_requests_page", mock_fetch_prs)

        # Mock Reviews
        fake_rev = ReviewRecord(
            id=301,
            pull_request_number=1,
            reviewer_login="reviewer_b",
            state="APPROVED",
            submitted_at=datetime.now(timezone.utc),
            body="Looks great",
        )
        async def mock_fetch_revs(owner, repo, pull_number, page=1, per_page=30, etag=None, return_etag_info=False):
            return ([fake_rev], False, '"rev_etag_v1"', False)

        monkeypatch.setattr(orchestrator.github, "fetch_pull_request_reviews_page", mock_fetch_revs)

        # Mock Comments
        fake_comm = ReviewCommentRecord(
            id=401,
            pull_request_number=1,
            review_id=301,
            author_login="reviewer_b",
            path="main.py",
            line=10,
            created_at=datetime.now(timezone.utc),
        )
        async def mock_fetch_comms(owner, repo, pull_number, page=1, per_page=30, etag=None, return_etag_info=False):
            return ([fake_comm], False, '"comm_etag_v1"', False)

        monkeypatch.setattr(orchestrator.github, "fetch_pull_request_review_comments_page", mock_fetch_comms)

        # Mock Issues
        fake_iss = IssueRecord(
            id=501,
            number=10,
            title="Database index issue",
            author_login="student_c",
            state="open",
            labels=["bug"],
            created_at=datetime.now(timezone.utc),
            closed_at=None,
        )
        async def mock_fetch_issues(owner, repo, page=1, per_page=30, state="all", etag=None, return_etag_info=False):
            return ([fake_iss], False, '"iss_etag_v1"', False)

        monkeypatch.setattr(orchestrator.github, "fetch_issues_page", mock_fetch_issues)

        # Execute sync
        job = orchestrator.jobs.create_job(team_id=team_id, kind="sync")
        job_id = job.id
        await orchestrator.execute_sync(
            job_id=job_id,
            team_id=team_id,
            repo_url="https://github.com/myorg/myrepo",
            resume=False,
        )

        # Verify raw JSON files created
        raw_dir = orchestrator.get_raw_dir(team_id)
        assert (raw_dir / "commits.json").exists()
        assert (raw_dir / "pulls.json").exists()
        assert (raw_dir / "reviews.json").exists()
        assert (raw_dir / "review_comments.json").exists()
        assert (raw_dir / "issues.json").exists()
        assert (raw_dir / "checkpoint.json").exists()

        # Verify checkpoint content
        checkpoint = orchestrator.load_checkpoint(team_id)
        assert checkpoint is not None
        assert checkpoint.is_completed is True
        assert checkpoint.total_commits_synced == 1
        assert checkpoint.last_synced_sha == fake_commit.sha
        assert checkpoint.etags.get("pulls") == '"pr_etag_v1"'
        assert checkpoint.etags.get("issues") == '"iss_etag_v1"'
        assert checkpoint.etags.get("reviews:1") == '"rev_etag_v1"'
        assert checkpoint.etags.get("comments:1") == '"comm_etag_v1"'

        # Verify job details
        updated_job = orchestrator.jobs.get_job(job_id)
        assert updated_job is not None
        assert updated_job.status == "completed"
        assert updated_job.progress == 1.0
        assert updated_job.details["prs_synced"] == 1
        assert updated_job.details["reviews_synced"] == 1
        assert updated_job.details["comments_synced"] == 1
        assert updated_job.details["issues_synced"] == 1

        # Verify deduplication on re-sync: running sync again doesn't double counts
        job2 = orchestrator.jobs.create_job(team_id=team_id, kind="sync")
        await orchestrator.execute_sync(
            job_id=job2.id,
            team_id=team_id,
            repo_url="https://github.com/myorg/myrepo",
            resume=True,
        )
        saved_prs = orchestrator.load_raw_json(team_id, "pulls.json")
        saved_reviews = orchestrator.load_raw_json(team_id, "reviews.json")
        saved_issues = orchestrator.load_raw_json(team_id, "issues.json")
        assert len(saved_prs) == 1
        assert len(saved_reviews) == 1
        assert len(saved_issues) == 1

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.mark.anyio
async def test_orchestrator_handles_rate_limit_and_saves_partial_state(monkeypatch):
    """Verify that if a rate limit occurs midway, partial state and checkpoint are saved."""
    temp_dir = tempfile.mkdtemp(prefix="fairshare_b4_ratelimit_")
    try:
        orchestrator = IngestionOrchestrator(base_data_dir=temp_dir)
        team_id = "team-b4-ratelimit"

        monkeypatch.setattr(
            orchestrator.github,
            "clone_repository_temporarily",
            lambda url, token: "/tmp/fake_clone",
        )
        monkeypatch.setattr(
            orchestrator.github,
            "cleanup_temporary_clone",
            lambda path: None,
        )
        monkeypatch.setattr(
            orchestrator.github,
            "mine_repository_commits",
            lambda path, max_commits=None, resume_after_sha=None: [
                MinedCommit(
                    sha="commit_sha_123",
                    author={"name": "Dev", "email": "dev@test.com"},
                    message="Commit 1",
                )
            ],
        )

        # Mock PR page raising rate limit
        async def mock_rate_limit_prs(*args, **kwargs):
            raise GitHubRateLimitError(
                message="Rate limit exceeded",
                retry_after_seconds=300,
                reset_timestamp=int(time.time()) + 300,
            )

        monkeypatch.setattr(orchestrator.github, "fetch_pull_requests_page", mock_rate_limit_prs)

        job = orchestrator.jobs.create_job(team_id=team_id, kind="sync")
        job_id = job.id
        await orchestrator.execute_sync(
            job_id=job_id,
            team_id=team_id,
            repo_url="https://github.com/org/repo",
            resume=False,
        )

        updated_job = orchestrator.jobs.get_job(job_id)
        assert updated_job is not None
        assert updated_job.status == "failed"
        assert "Rate limit exceeded" in str(updated_job.error)
        assert updated_job.details["retry_after_seconds"] == 300

        # Commits should have been saved before the failure
        commits = orchestrator.load_raw_json(team_id, "commits.json")
        assert len(commits) == 1
        assert commits[0]["sha"] == "commit_sha_123"

        # Checkpoint should exist and record progress
        checkpoint = orchestrator.load_checkpoint(team_id)
        assert checkpoint is not None
        assert checkpoint.is_completed is False
        assert checkpoint.total_commits_synced == 1

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ==============================================================================
# 6. HTTP 304 Re-sync & Database Persistence Tests
# ==============================================================================

@pytest.mark.anyio
async def test_orchestrator_resync_with_http_304_preserves_existing_data(monkeypatch):
    """Verify that when GitHub returns 304 on re-sync, existing cached data is preserved."""
    temp_dir = tempfile.mkdtemp(prefix="fairshare_b4_304_")
    try:
        orchestrator = IngestionOrchestrator(base_data_dir=temp_dir)
        team_id = "team-b4-304"

        # Pre-seed cached data
        seed_pr = PullRequestRecord(
            id=101,
            number=1,
            title="PR 1",
            author_login="dev1",
            state="closed",
            created_at=datetime.now(timezone.utc),
        )
        seed_issue = IssueRecord(
            id=201,
            number=1,
            title="Issue 1",
            author_login="dev1",
            state="open",
            created_at=datetime.now(timezone.utc),
        )
        seed_review = ReviewRecord(
            id=301,
            pull_request_number=1,
            reviewer_login="dev2",
            state="APPROVED",
            submitted_at=datetime.now(timezone.utc),
        )
        orchestrator.save_raw_json(team_id, "pulls.json", [seed_pr])
        orchestrator.save_raw_json(team_id, "issues.json", [seed_issue])
        orchestrator.save_raw_json(team_id, "reviews.json", [seed_review])
        orchestrator.save_checkpoint(
            team_id,
            IngestionCheckpoint(
                team_id=team_id,
                repo_url="https://github.com/org/repo",
                total_commits_synced=0,
                is_completed=False,
                updated_at=datetime.now(timezone.utc),
                etags={"pulls": '"pr_etag"', "issues": '"iss_etag"', "reviews:1": '"rev_etag"'},
            ),
        )

        monkeypatch.setattr(
            orchestrator.github, "clone_repository_temporarily", lambda url, token: "/tmp/fake"
        )
        monkeypatch.setattr(orchestrator.github, "cleanup_temporary_clone", lambda path: None)
        monkeypatch.setattr(orchestrator.github, "mine_repository_commits", lambda *args, **kwargs: [])

        # Return 304 Not Modified for PRs, issues, reviews
        async def mock_304_prs(*args, **kwargs):
            return ([], False, '"pr_etag"', True)

        async def mock_304_issues(*args, **kwargs):
            return ([], False, '"iss_etag"', True)

        async def mock_304_revs(*args, **kwargs):
            return ([], False, '"rev_etag"', True)

        async def mock_304_comms(*args, **kwargs):
            return ([], False, None, True)

        monkeypatch.setattr(orchestrator.github, "fetch_pull_requests_page", mock_304_prs)
        monkeypatch.setattr(orchestrator.github, "fetch_issues_page", mock_304_issues)
        monkeypatch.setattr(orchestrator.github, "fetch_pull_request_reviews_page", mock_304_revs)
        monkeypatch.setattr(orchestrator.github, "fetch_pull_request_review_comments_page", mock_304_comms)

        job = orchestrator.jobs.create_job(team_id=team_id, kind="sync")
        await orchestrator.execute_sync(
            job_id=job.id,
            team_id=team_id,
            repo_url="https://github.com/org/repo",
            resume=True,
        )

        # Existing files must still contain original data
        pulls = orchestrator.load_raw_json(team_id, "pulls.json")
        issues = orchestrator.load_raw_json(team_id, "issues.json")
        reviews = orchestrator.load_raw_json(team_id, "reviews.json")
        assert len(pulls) == 1
        assert len(issues) == 1
        assert len(reviews) == 1
        assert pulls[0]["number"] == 1
        assert issues[0]["number"] == 1

        updated_job = orchestrator.jobs.get_job(job.id)
        assert updated_job.status == "completed"

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_persist_to_database_upserts_records():
    """Verify persist_to_database parses raw JSONs and writes to DB models."""
    temp_dir = tempfile.mkdtemp(prefix="fairshare_b4_db_")
    try:
        orchestrator = IngestionOrchestrator(base_data_dir=temp_dir)
        team_id = "team-persist-db-test"

        # Save dummy JSON files
        orchestrator.save_raw_json(team_id, "pulls.json", [
            {"number": 10, "created_at": "2026-01-01T00:00:00Z", "state": "open"}
        ])
        orchestrator.save_raw_json(team_id, "reviews.json", [
            {"pull_request_number": 10, "state": "APPROVED", "submitted_at": "2026-01-02T00:00:00Z"}
        ])
        orchestrator.save_raw_json(team_id, "issues.json", [
            {"number": 20, "created_at": "2026-01-01T00:00:00Z", "labels": ["bug"]}
        ])

        # Mock DB session
        class MockQuery:
            def filter(self, *args, **kwargs):
                return self
            def first(self):
                return None

        mock_db = MagicMock()
        mock_db.query.return_value = MockQuery()

        counts = orchestrator.persist_to_database(mock_db, team_id)
        assert counts["pull_requests"] == 1
        assert counts["reviews"] == 1
        assert counts["issues"] == 1
        assert mock_db.commit.called

        # When db is None, should return zeroes safely
        zero_counts = orchestrator.persist_to_database(None, team_id)
        assert zero_counts == {"pull_requests": 0, "reviews": 0, "issues": 0}

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.mark.anyio
async def test_fetch_issues_multi_page_pagination(monkeypatch):
    """Verify multi-page pagination across issues."""
    service = GitHubService()

    call_count = 0

    async def mock_get(client, url, headers=None, params=None):
        nonlocal call_count
        call_count += 1
        page = params.get("page", 1)
        req = httpx.Request("GET", url)
        if page == 1:
            return httpx.Response(
                200,
                json=[{"id": 1, "number": 1, "title": "Issue 1", "state": "open", "created_at": "2026-01-01T00:00:00Z"}],
                headers={"Link": '<...page=2>; rel="next"'},
                request=req,
            )
        else:
            return httpx.Response(
                200,
                json=[{"id": 2, "number": 2, "title": "Issue 2", "state": "closed", "created_at": "2026-01-02T00:00:00Z"}],
                headers={"Link": '<https://api.github.com/repos/o/r/issues?page=1>; rel="prev"'},
                request=req,
            )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    p1, next1 = await service.fetch_issues_page("o", "r", page=1, per_page=1)
    assert len(p1) == 1
    assert next1 is True
    assert p1[0].number == 1

    p2, next2 = await service.fetch_issues_page("o", "r", page=2, per_page=1)
    assert len(p2) == 1
    assert next2 is False
    assert p2[0].number == 2
