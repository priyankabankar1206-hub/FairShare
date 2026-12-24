"""GitHub Repository Ingestion Orchestrator and Resumption Manager.

Manages the end-to-end repository synchronization workflow:
1. Validates repository access.
2. Checks for existing checkpoints in `data/{team_id}/raw/checkpoint.json`.
3. Clones repository into a temporary workspace.
4. Mines commits, authors, timestamps, and file changes (resuming from last commit).
5. Fetches Pull Requests via GitHub API with pagination and rate-limit handling.
6. Persists raw intermediate data to `data/{team_id}/raw/` for resumable restarts.
7. Ensures temporary Git clone is unconditionally deleted at the end.
8. Coordinates progress reporting with JobService (0% -> 100%).
"""

import json
import logging
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

logger = logging.getLogger("fairshare.github.ingestion")

from app.schemas.github import (
    IngestionCheckpoint,
    MinedCommit,
    PullRequestRecord,
    IssueRecord,
    ReviewRecord,
    ReviewCommentRecord,
)
from app.services.github.client import GitHubService, get_github_service, parse_repo_url
from app.services.github.sync_lock import TeamSyncAdvisoryLock
from app.services.job_service import JobService, get_job_service
from app.services.audit_service import AuditLogService, get_audit_service
from app.services.github.exceptions import (
    GitHubError,
    GitHubRateLimitError,
    GitHubRepoNotFoundError,
    GitHubAuthError,
)


class IngestionOrchestrator:
    """Orchestrates git mining, API pulling, checkpointing, and job updates."""

    def __init__(
        self,
        base_data_dir: str = "data",
        github_service: Optional[GitHubService] = None,
        job_service: Optional[JobService] = None,
        audit_service: Optional[AuditLogService] = None,
    ):
        self.base_data_dir = Path(base_data_dir)
        self.github = github_service or get_github_service()
        self.jobs = job_service or get_job_service()
        self.audit = audit_service or get_audit_service()

    def get_raw_dir(self, team_id: str) -> Path:
        """Get or create data/{team_id}/raw/ directory (Section 7.3)."""
        raw_dir = self.base_data_dir / team_id / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        return raw_dir

    @staticmethod
    async def _safe_fetch_page(fetch_func, *args, **kwargs) -> Tuple[List[Any], bool, Optional[str], bool]:
        """Call a GitHub fetch method, supporting both 4-tuple and legacy/mock 2-tuple return shapes."""
        try:
            res = await fetch_func(*args, **kwargs)
        except TypeError:
            kwargs.pop("etag", None)
            kwargs.pop("return_etag_info", None)
            res = await fetch_func(*args, **kwargs)

        if isinstance(res, tuple) and len(res) == 4:
            return res
        elif isinstance(res, tuple) and len(res) == 2:
            return res[0], res[1], None, False
        return [], False, None, False

    def load_checkpoint(self, team_id: str) -> Optional[IngestionCheckpoint]:
        """Load saved checkpoint for a team if one exists."""
        ckpt_file = self.get_raw_dir(team_id) / "checkpoint.json"
        if not ckpt_file.exists():
            return None
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return IngestionCheckpoint.model_validate(data)
        except Exception:
            return None

    def save_checkpoint(self, team_id: str, checkpoint: IngestionCheckpoint) -> None:
        """Persist checkpoint to data/{team_id}/raw/checkpoint.json."""
        ckpt_file = self.get_raw_dir(team_id) / "checkpoint.json"
        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint.model_dump(mode="json"), f, indent=2)

    def save_raw_json(self, team_id: str, filename: str, data: Any) -> Path:
        """Save intermediate raw data for resumable caching."""
        target_file = self.get_raw_dir(team_id) / filename
        with open(target_file, "w", encoding="utf-8") as f:
            if isinstance(data, list) and data and hasattr(data[0], "model_dump"):
                json_data = [item.model_dump(mode="json") for item in data]
            elif hasattr(data, "model_dump"):
                json_data = data.model_dump(mode="json")
            else:
                json_data = data
            json.dump(json_data, f, indent=2)
        return target_file

    def load_raw_json(self, team_id: str, filename: str) -> Optional[Any]:
        """Load previously saved raw JSON data."""
        target_file = self.get_raw_dir(team_id) / filename
        if not target_file.exists():
            return None
        try:
            with open(target_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    async def execute_sync(
        self,
        job_id: str,
        team_id: str,
        repo_url: str,
        auth_token: Optional[str] = None,
        resume: bool = True,
    ) -> None:
        """Execute full repository sync workflow with progress and checkpoint tracking."""
        temp_clone_dir: Optional[str] = None
        advisory_lock = TeamSyncAdvisoryLock(team_id)
        if not advisory_lock.acquire():
            logger.warning(
                f"[GitHubIngestion] Could not acquire advisory lock for team '{team_id}' (job '{job_id}')."
            )
            self.jobs.update_job(
                job_id,
                status="failed",
                error="Another worker already holds the sync advisory lock for this team.",
            )
            return

        try:
            existing_job = self.jobs.get_job(job_id)
            if existing_job is not None and existing_job.status in ("failed", "completed"):
                logger.warning(
                    f"[GitHubIngestion] Skipping job '{job_id}' for team '{team_id}': "
                    f"persisted status is already '{existing_job.status}'."
                )
                return
            await self._execute_sync_locked(
                job_id=job_id,
                team_id=team_id,
                repo_url=repo_url,
                auth_token=auth_token,
                resume=resume,
            )
        finally:
            advisory_lock.release()

    async def _execute_sync_locked(
        self,
        job_id: str,
        team_id: str,
        repo_url: str,
        auth_token: Optional[str] = None,
        resume: bool = True,
    ) -> None:
        temp_clone_dir: Optional[str] = None
        self.jobs.update_job(
            job_id,
            status="in_progress",
            progress=0.05,
            details={"step": "validating_repository", "repo_url": repo_url},
        )

        # Track state for safe checkpoint saving even on rate limit or error
        checkpoint = self.load_checkpoint(team_id) if resume else None
        resuming = checkpoint is not None and not checkpoint.is_completed

        mined_commits: List[MinedCommit] = []
        mined_prs: List[PullRequestRecord] = []
        mined_reviews: List[ReviewRecord] = []
        mined_comments: List[ReviewCommentRecord] = []
        mined_issues: List[IssueRecord] = []
        last_sha: Optional[str] = None
        current_pr_page = 1
        current_issue_page = 1
        etags: Dict[str, str] = dict(checkpoint.etags) if (checkpoint and checkpoint.etags) else {}

        try:
            # Step 1: Parse repo URL
            owner, repo_name = parse_repo_url(repo_url)

            # Step 2: Check for existing checkpoint & load cached raw JSONs
            if resuming and checkpoint:
                self.jobs.update_job(
                    job_id,
                    progress=0.15,
                    details={"step": "resuming_from_checkpoint", "resumed": True},
                )
                last_sha = checkpoint.last_synced_sha
                current_pr_page = checkpoint.last_pr_page or 1
                current_issue_page = checkpoint.last_issue_page or 1

                raw_commits = self.load_raw_json(team_id, "commits.json")
                if raw_commits:
                    mined_commits = [MinedCommit.model_validate(c) for c in raw_commits]

                raw_prs = self.load_raw_json(team_id, "pulls.json")
                if raw_prs:
                    mined_prs = [PullRequestRecord.model_validate(p) for p in raw_prs]

                raw_revs = self.load_raw_json(team_id, "reviews.json")
                if raw_revs:
                    mined_reviews = [ReviewRecord.model_validate(r) for r in raw_revs]

                raw_comms = self.load_raw_json(team_id, "review_comments.json")
                if raw_comms:
                    mined_comments = [ReviewCommentRecord.model_validate(c) for c in raw_comms]

                raw_issues = self.load_raw_json(team_id, "issues.json")
                if raw_issues:
                    mined_issues = [IssueRecord.model_validate(i) for i in raw_issues]

            # Step 3: Clone repository temporarily (Section 6.5)
            self.jobs.update_job(
                job_id,
                progress=0.25,
                details={"step": "cloning_repository"},
            )
            temp_clone_dir = self.github.clone_repository_temporarily(repo_url, auth_token)

            # Step 4: Mine commits and file changes
            self.jobs.update_job(
                job_id,
                progress=0.40,
                details={"step": "mining_commits_and_diffs"},
            )
            new_commits = self.github.mine_repository_commits(
                temp_clone_dir,
                resume_after_sha=last_sha,
            )
            # Deduplicate commits by SHA
            seen_shas = {c.sha for c in mined_commits}
            for c in new_commits:
                if c.sha not in seen_shas:
                    mined_commits.append(c)
                    seen_shas.add(c.sha)

            if mined_commits:
                last_sha = mined_commits[-1].sha

            self.save_raw_json(team_id, "commits.json", mined_commits)

            # Step 5: Fetch Pull Requests with pagination and ETag conditional requests
            self.jobs.update_job(
                job_id,
                progress=0.55,
                details={"step": "fetching_pull_requests", "commits_mined": len(mined_commits)},
            )
            pr_etag = etags.get("pulls")
            has_next_pr = True
            new_prs: List[PullRequestRecord] = []
            while has_next_pr:
                page_prs, has_next_pr, n_etag, not_mod = await self._safe_fetch_page(
                    self.github.fetch_pull_requests_page,
                    owner=owner,
                    repo=repo_name,
                    page=current_pr_page,
                    per_page=30,
                    etag=pr_etag,
                    return_etag_info=True,
                )
                if not_mod:
                    break
                if n_etag:
                    etags["pulls"] = n_etag
                new_prs.extend(page_prs)
                current_pr_page += 1

                self.save_checkpoint(
                    team_id,
                    IngestionCheckpoint(
                        team_id=team_id,
                        repo_url=repo_url,
                        last_synced_sha=last_sha,
                        total_commits_synced=len(mined_commits),
                        last_pr_page=current_pr_page,
                        last_issue_page=current_issue_page,
                        is_completed=False,
                        updated_at=datetime.now(timezone.utc),
                        etags=etags,
                    ),
                )
                if current_pr_page > 20:
                    break

            # Merge PRs by number
            existing_prs_by_num = {p.number: p for p in mined_prs}
            for p in new_prs:
                existing_prs_by_num[p.number] = p
            mined_prs = list(existing_prs_by_num.values())
            self.save_raw_json(team_id, "pulls.json", mined_prs)

            # Step 6: Fetch Pull Request Reviews and Review Comments
            self.jobs.update_job(
                job_id,
                progress=0.70,
                details={"step": "fetching_pr_reviews_and_comments", "prs_count": len(mined_prs)},
            )
            existing_reviews_by_id = {r.id: r for r in mined_reviews}
            existing_comments_by_id = {c.id: c for c in mined_comments}

            for pr in mined_prs:
                # Fetch reviews for this PR
                rev_etag = etags.get(f"reviews:{pr.number}")
                rev_page = 1
                has_next_rev = True
                while has_next_rev:
                    page_revs, has_next_rev, n_rev_etag, not_mod = await self._safe_fetch_page(
                        self.github.fetch_pull_request_reviews_page,
                        owner=owner,
                        repo=repo_name,
                        pull_number=pr.number,
                        page=rev_page,
                        per_page=30,
                        etag=rev_etag,
                        return_etag_info=True,
                    )
                    if not_mod:
                        break
                    if n_rev_etag:
                        etags[f"reviews:{pr.number}"] = n_rev_etag
                    for rev in page_revs:
                        existing_reviews_by_id[rev.id] = rev
                    rev_page += 1
                    if rev_page > 10:
                        break

                # Fetch review comments for this PR
                comm_etag = etags.get(f"comments:{pr.number}")
                comm_page = 1
                has_next_comm = True
                while has_next_comm:
                    page_comms, has_next_comm, n_comm_etag, not_mod = await self._safe_fetch_page(
                        self.github.fetch_pull_request_review_comments_page,
                        owner=owner,
                        repo=repo_name,
                        pull_number=pr.number,
                        page=comm_page,
                        per_page=30,
                        etag=comm_etag,
                        return_etag_info=True,
                    )
                    if not_mod:
                        break
                    if n_comm_etag:
                        etags[f"comments:{pr.number}"] = n_comm_etag
                    for comm in page_comms:
                        existing_comments_by_id[comm.id] = comm
                    comm_page += 1
                    if comm_page > 10:
                        break

            mined_reviews = list(existing_reviews_by_id.values())
            mined_comments = list(existing_comments_by_id.values())
            self.save_raw_json(team_id, "reviews.json", mined_reviews)
            self.save_raw_json(team_id, "review_comments.json", mined_comments)

            # Step 7: Fetch Repository Issues (excluding pull requests)
            self.jobs.update_job(
                job_id,
                progress=0.85,
                details={"step": "fetching_issues", "reviews_count": len(mined_reviews)},
            )
            issue_etag = etags.get("issues")
            existing_issues_by_num = {i.number: i for i in mined_issues}
            has_next_issue = True
            while has_next_issue:
                page_issues, has_next_issue, n_iss_etag, not_mod = await self._safe_fetch_page(
                    self.github.fetch_issues_page,
                    owner=owner,
                    repo=repo_name,
                    page=current_issue_page,
                    per_page=30,
                    etag=issue_etag,
                    return_etag_info=True,
                )
                if not_mod:
                    break
                if n_iss_etag:
                    etags["issues"] = n_iss_etag
                for iss in page_issues:
                    existing_issues_by_num[iss.number] = iss
                current_issue_page += 1

                self.save_checkpoint(
                    team_id,
                    IngestionCheckpoint(
                        team_id=team_id,
                        repo_url=repo_url,
                        last_synced_sha=last_sha,
                        total_commits_synced=len(mined_commits),
                        last_pr_page=current_pr_page,
                        last_issue_page=current_issue_page,
                        is_completed=False,
                        updated_at=datetime.now(timezone.utc),
                        etags=etags,
                    ),
                )
                if current_issue_page > 20:
                    break

            mined_issues = list(existing_issues_by_num.values())
            self.save_raw_json(team_id, "issues.json", mined_issues)

            # Step 8: Mark checkpoint as completed
            final_checkpoint = IngestionCheckpoint(
                team_id=team_id,
                repo_url=repo_url,
                last_synced_sha=last_sha,
                total_commits_synced=len(mined_commits),
                last_pr_page=current_pr_page,
                last_issue_page=current_issue_page,
                is_completed=True,
                updated_at=datetime.now(timezone.utc),
                etags=etags,
            )
            self.save_checkpoint(team_id, final_checkpoint)

            # Invalidate cached analysis results since new repository data was synced
            try:
                from app.services.aiml.service import invalidate_cached_analysis
                invalidate_cached_analysis(team_id)
            except Exception as cache_err:
                logger.warning(
                    f"[GitHubIngestion] Failed to invalidate analysis cache for team '{team_id}': {cache_err}"
                )

            # Step 9: Finalize job status
            self.jobs.update_job(
                job_id,
                status="completed",
                progress=1.0,
                details={
                    "step": "completed",
                    "commits_synced": len(mined_commits),
                    "prs_synced": len(mined_prs),
                    "reviews_synced": len(mined_reviews),
                    "comments_synced": len(mined_comments),
                    "issues_synced": len(mined_issues),
                    "resumed": resuming,
                },
            )
            self.audit.log_action(
                actor_id=f"job:{job_id}",
                action="REPOSITORY_SYNC_COMPLETED",
                target=f"team:{team_id}",
                details={
                    "commits_count": len(mined_commits),
                    "prs_count": len(mined_prs),
                    "reviews_count": len(mined_reviews),
                    "comments_count": len(mined_comments),
                    "issues_count": len(mined_issues),
                },
            )

        except GitHubRateLimitError as exc:
            # Preserve state so sync can resume safely
            self.save_raw_json(team_id, "commits.json", mined_commits)
            self.save_raw_json(team_id, "pulls.json", mined_prs)
            self.save_raw_json(team_id, "reviews.json", mined_reviews)
            self.save_raw_json(team_id, "review_comments.json", mined_comments)
            self.save_raw_json(team_id, "issues.json", mined_issues)
            self.save_checkpoint(
                team_id,
                IngestionCheckpoint(
                    team_id=team_id,
                    repo_url=repo_url,
                    last_synced_sha=last_sha,
                    total_commits_synced=len(mined_commits),
                    last_pr_page=current_pr_page,
                    last_issue_page=current_issue_page,
                    is_completed=False,
                    updated_at=datetime.now(timezone.utc),
                    etags=etags,
                ),
            )
            self.jobs.update_job(
                job_id,
                status="failed",
                error=f"Rate limit exceeded: {exc}. Retry after {exc.retry_after_seconds}s.",
                details={"error_type": "rate_limit", "retry_after_seconds": exc.retry_after_seconds},
            )
        except Exception as exc:
            self.jobs.update_job(
                job_id,
                status="failed",
                error=str(exc),
                details={"error_type": type(exc).__name__},
            )
        finally:
            # Always ensure temporary clone is deleted (Section 6.5)
            if temp_clone_dir:
                self.github.cleanup_temporary_clone(temp_clone_dir)

    def persist_to_database(self, db: Any, team_id: str) -> Dict[str, int]:
        """Persist raw ingested JSON data into PostgreSQL models (PullRequest, Review, Issue).

        Returns:
            Dictionary of synced record counts: {"pull_requests": int, "reviews": int, "issues": int}
        """
        counts = {"pull_requests": 0, "reviews": 0, "issues": 0}
        if db is None:
            return counts

        try:
            from app.models.git_data import PullRequest, Review, Issue

            # 1. Sync Pull Requests
            raw_prs = self.load_raw_json(team_id, "pulls.json") or []
            pr_id_map: Dict[int, str] = {}
            for item in raw_prs:
                num = item.get("number")
                if not num:
                    continue
                pr_record = db.query(PullRequest).filter(
                    PullRequest.team_id == team_id,
                    PullRequest.number == num,
                ).first()
                if not pr_record:
                    pr_id = str(uuid.uuid4())
                    pr_record = PullRequest(
                        id=pr_id,
                        team_id=team_id,
                        number=num,
                        opened_at=datetime.fromisoformat(str(item.get("created_at")).replace("Z", "+00:00")),
                        merged_at=(
                            datetime.fromisoformat(str(item.get("merged_at")).replace("Z", "+00:00"))
                            if item.get("merged_at")
                            else None
                        ),
                        state=item.get("state", "open"),
                    )
                    db.add(pr_record)
                    counts["pull_requests"] += 1
                    pr_id_map[num] = pr_id
                else:
                    pr_id_map[num] = pr_record.id

            # 2. Sync Reviews
            raw_revs = self.load_raw_json(team_id, "reviews.json") or []
            for rev_item in raw_revs:
                pr_num = rev_item.get("pull_request_number")
                pr_db_id = pr_id_map.get(pr_num)
                if not pr_db_id:
                    continue
                sub_dt_str = rev_item.get("submitted_at")
                sub_dt = datetime.fromisoformat(str(sub_dt_str).replace("Z", "+00:00")) if sub_dt_str else datetime.now(timezone.utc)
                rev_record = db.query(Review).filter(
                    Review.pull_request_id == pr_db_id,
                    Review.submitted_at == sub_dt,
                ).first()
                if not rev_record:
                    rev_record = Review(
                        id=str(uuid.uuid4()),
                        pull_request_id=pr_db_id,
                        submitted_at=sub_dt,
                        state=rev_item.get("state", "COMMENTED"),
                        comment_count=0,
                    )
                    db.add(rev_record)
                    counts["reviews"] += 1

            # 3. Sync Issues
            raw_issues = self.load_raw_json(team_id, "issues.json") or []
            for iss_item in raw_issues:
                iss_num = iss_item.get("number")
                if not iss_num:
                    continue
                iss_record = db.query(Issue).filter(
                    Issue.team_id == team_id,
                    Issue.number == iss_num,
                ).first()
                if not iss_record:
                    open_dt = datetime.fromisoformat(str(iss_item.get("created_at")).replace("Z", "+00:00"))
                    close_dt = (
                        datetime.fromisoformat(str(iss_item.get("closed_at")).replace("Z", "+00:00"))
                        if iss_item.get("closed_at")
                        else None
                    )
                    iss_record = Issue(
                        id=str(uuid.uuid4()),
                        team_id=team_id,
                        number=iss_num,
                        labels={"names": iss_item.get("labels", [])},
                        opened_at=open_dt,
                        closed_at=close_dt,
                    )
                    db.add(iss_record)
                    counts["issues"] += 1

            db.commit()
        except Exception:
            db.rollback()

        return counts


_orchestrator_instance: Optional[IngestionOrchestrator] = None


def get_ingestion_orchestrator() -> IngestionOrchestrator:
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = IngestionOrchestrator()
    return _orchestrator_instance
