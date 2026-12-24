"""PostgreSQL-backed Score, Evidence, and Alert persistence and retrieval service (Task 4).

Responsibilities:
  1. Persist validated Section 6.4 AIMLAnalysisResponse results into PostgreSQL
     (`scores`, `evidence`, `alerts`) inside a single atomic transaction.
  2. Resolve and validate TeamMember foreign keys before saving scores; raise an
     explicit error if any member cannot be resolved (never silently discard data).
  3. Implement idempotent upserts on `uq_score_member_week_version`, safely
     replacing associated Evidence and Alert rows when an analysis is rerun.
  4. Provide PostgreSQL retrieval for team scores, ranked member evidence, and
     team imbalance alerts.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

logger = logging.getLogger("fairshare.scores")

from app.models.analysis import Alert, Evidence, Score
from app.models.team import Team, TeamMember
from app.schemas.aiml_contract import (
    AIMLAnalysisResponse,
    EvidenceItem,
    FacetScores,
    ImbalanceAssessment,
    MemberScoreReport,
)


class ScoreTeamNotFoundError(Exception):
    """Raised when the requested team does not exist in PostgreSQL."""


class ScoreMemberNotFoundError(Exception):
    """Raised when the requested member does not belong to the team in PostgreSQL."""


class ScoreNotFoundError(Exception):
    """Raised when no persisted scores, evidence, or alerts exist for the target."""


class ScoreMemberResolutionError(Exception):
    """Raised when an AI/ML response member_id cannot be mapped to a TeamMember."""


class ScoreService:
    """Service managing PostgreSQL persistence and retrieval for Scores, Evidence, and Alerts."""

    def team_exists(self, team_id: str, db: Session) -> bool:
        """Return True if the team exists in PostgreSQL."""
        return db.query(Team.id).filter(Team.id == team_id).first() is not None

    def _resolve_member_map(self, team_id: str, db: Session) -> Dict[str, str]:
        """Build lookup map from both TeamMember.id and TeamMember.user_id to TeamMember.id."""
        members = db.query(TeamMember).filter(TeamMember.team_id == team_id).all()
        member_map: Dict[str, str] = {}
        for m in members:
            member_map[m.id] = m.id
            member_map[m.user_id] = m.id
        return member_map

    def save_analysis_results(
        self,
        analysis: AIMLAnalysisResponse,
        db: Session,
        week: Optional[int] = None,
    ) -> None:
        """Persist a validated AIMLAnalysisResponse atomically to Score, Evidence, and Alert."""
        team_id = analysis.team_id
        if not self.team_exists(team_id, db):
            raise ScoreTeamNotFoundError(f"Team '{team_id}' not found.")

        target_week = week if week is not None else 1
        member_map = self._resolve_member_map(team_id, db)

        # Validate all members up front before mutating any rows
        resolved_entries: List[tuple[MemberScoreReport, str]] = []
        for member_report in analysis.members:
            resolved_id = member_map.get(member_report.member_id)
            if resolved_id is None:
                raise ScoreMemberResolutionError(
                    f"Unresolved member_id '{member_report.member_id}' for team '{team_id}'. "
                    "All scored members must exist in team_members."
                )
            resolved_entries.append((member_report, resolved_id))

        try:
            for member_report, resolved_member_id in resolved_entries:
                existing_score = (
                    db.query(Score)
                    .filter(
                        Score.team_id == team_id,
                        Score.member_id == resolved_member_id,
                        Score.week == target_week,
                        Score.model_version == analysis.model_version,
                    )
                    .first()
                )

                facets_payload = member_report.facets.model_dump()
                flags_payload = list(member_report.flags)

                if existing_score is not None:
                    existing_score.share = member_report.share
                    existing_score.facets = facets_payload
                    existing_score.flags = flags_payload
                    score_row = existing_score
                    db.query(Evidence).filter(Evidence.score_id == score_row.id).delete(
                        synchronize_session=False
                    )
                    db.flush()
                else:
                    score_row = Score(
                        id=str(uuid.uuid4()),
                        team_id=team_id,
                        member_id=resolved_member_id,
                        week=target_week,
                        model_version=analysis.model_version,
                        share=member_report.share,
                        facets=facets_payload,
                        flags=flags_payload,
                    )
                    db.add(score_row)
                    db.flush()

                for rank_idx, ev_item in enumerate(member_report.evidence, start=1):
                    db.add(
                        Evidence(
                            id=str(uuid.uuid4()),
                            score_id=score_row.id,
                            commit_sha=(ev_item.commit or "")[:40],
                            reason=ev_item.reason,
                            rank=rank_idx,
                        )
                    )

            alert_details = {
                "model_version": analysis.model_version,
                "as_of": analysis.as_of,
                "warnings": list(analysis.warnings),
            }
            existing_alert = (
                db.query(Alert)
                .filter(Alert.team_id == team_id, Alert.week == target_week)
                .first()
            )
            if existing_alert is not None:
                existing_alert.label = analysis.imbalance.label
                existing_alert.gini = analysis.imbalance.gini
                existing_alert.details = alert_details
            else:
                db.add(
                    Alert(
                        id=str(uuid.uuid4()),
                        team_id=team_id,
                        week=target_week,
                        label=analysis.imbalance.label,
                        gini=analysis.imbalance.gini,
                        details=alert_details,
                    )
                )

            db.commit()
        except Exception:
            db.rollback()
            raise

        # Best-effort invalidation so stale filesystem cache never lingers after DB commit
        try:
            from app.services.aiml.service import invalidate_cached_analysis

            invalidate_cached_analysis(team_id)
        except Exception as cache_err:
            logger.warning(
                f"[ScoreService] Failed to invalidate cached analysis for team '{team_id}': {cache_err}"
            )

    def get_team_scores(
        self,
        team_id: str,
        db: Session,
        week: Optional[int] = None,
    ) -> Optional[AIMLAnalysisResponse]:
        """Retrieve persisted scores, evidence, and alert for a team (optionally by week)."""
        if not self.team_exists(team_id, db):
            raise ScoreTeamNotFoundError(f"Team '{team_id}' not found.")

        query = db.query(Score).filter(Score.team_id == team_id)
        if week is not None:
            query = query.filter(Score.week == week)
        scores = query.order_by(Score.created_at.desc()).all()
        if not scores:
            return None

        target_week = week if week is not None else max(s.week for s in scores)
        week_scores = [s for s in scores if s.week == target_week]
        if not week_scores:
            return None

        # Use the most recently created model_version for this week
        latest_version = week_scores[0].model_version
        version_scores = [s for s in week_scores if s.model_version == latest_version]

        alert = (
            db.query(Alert)
            .filter(Alert.team_id == team_id, Alert.week == target_week)
            .first()
        )
        gini_val = alert.gini if alert is not None else 0.0
        label_val = (
            alert.label
            if alert is not None and alert.label in {"balanced", "watch", "at risk"}
            else "balanced"
        )
        as_of_val = datetime.now(timezone.utc).date().isoformat()
        warnings_val: List[str] = []
        if alert is not None and isinstance(alert.details, dict):
            as_of_val = str(alert.details.get("as_of") or as_of_val)
            raw_warnings = alert.details.get("warnings")
            if isinstance(raw_warnings, list):
                warnings_val = [str(w) for w in raw_warnings]

        members_report: List[MemberScoreReport] = []
        for s in sorted(version_scores, key=lambda row: row.member_id):
            ev_records = (
                db.query(Evidence)
                .filter(Evidence.score_id == s.id)
                .order_by(Evidence.rank.asc())
                .all()
            )
            evidence_items = [
                EvidenceItem(commit=e.commit_sha, reason=e.reason)
                for e in ev_records
            ]
            facets_dict = s.facets or {}
            members_report.append(
                MemberScoreReport(
                    member_id=s.member_id,
                    share=s.share,
                    facets=FacetScores(
                        code=float(facets_dict.get("code", 0.0)),
                        review=float(facets_dict.get("review", 0.0)),
                        testing=float(facets_dict.get("testing", 0.0)),
                        docs=float(facets_dict.get("docs", 0.0)),
                        coordination=float(facets_dict.get("coordination", 0.0)),
                    ),
                    flags=list(s.flags or []),
                    evidence=evidence_items,
                )
            )

        return AIMLAnalysisResponse(
            team_id=team_id,
            model_version=latest_version,
            as_of=as_of_val,
            members=members_report,
            imbalance=ImbalanceAssessment(gini=gini_val, label=label_val),
            warnings=warnings_val,
        )

    def get_member_evidence(
        self,
        team_id: str,
        member_id: str,
        db: Session,
        week: Optional[int] = None,
    ) -> List[EvidenceItem]:
        """Retrieve ranked evidence items for a specific team member from PostgreSQL."""
        if not self.team_exists(team_id, db):
            raise ScoreTeamNotFoundError(f"Team '{team_id}' not found.")

        member = (
            db.query(TeamMember)
            .filter(
                TeamMember.team_id == team_id,
                (TeamMember.id == member_id) | (TeamMember.user_id == member_id),
            )
            .first()
        )
        if member is None:
            raise ScoreMemberNotFoundError(
                f"Member '{member_id}' not found in team '{team_id}'."
            )

        query = db.query(Score).filter(
            Score.team_id == team_id,
            Score.member_id == member.id,
        )
        if week is not None:
            query = query.filter(Score.week == week)
        score = query.order_by(Score.week.desc(), Score.created_at.desc()).first()
        if score is None:
            raise ScoreNotFoundError(
                f"No score evidence found for member '{member_id}' in team '{team_id}'."
            )

        ev_records = (
            db.query(Evidence)
            .filter(Evidence.score_id == score.id)
            .order_by(Evidence.rank.asc())
            .all()
        )
        return [EvidenceItem(commit=e.commit_sha, reason=e.reason) for e in ev_records]

    def get_team_alerts(
        self,
        team_id: str,
        db: Session,
        week: Optional[int] = None,
    ) -> ImbalanceAssessment:
        """Retrieve persisted imbalance alert for a team from PostgreSQL."""
        if not self.team_exists(team_id, db):
            raise ScoreTeamNotFoundError(f"Team '{team_id}' not found.")

        query = db.query(Alert).filter(Alert.team_id == team_id)
        if week is not None:
            query = query.filter(Alert.week == week)
        alert = query.order_by(Alert.week.desc()).first()
        if alert is None:
            raise ScoreNotFoundError(
                f"No imbalance alerts found for team '{team_id}'."
            )

        label_val = (
            alert.label
            if alert.label in {"balanced", "watch", "at risk"}
            else "balanced"
        )
        return ImbalanceAssessment(gini=alert.gini, label=label_val)


_score_service_instance: Optional[ScoreService] = None


def get_score_service() -> ScoreService:
    """Retrieve singleton instance of ScoreService."""
    global _score_service_instance
    if _score_service_instance is None:
        _score_service_instance = ScoreService()
    return _score_service_instance
