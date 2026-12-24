"""Anonymized Research Export service (Task 9)."""

import csv
import hashlib
import hmac
import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.analysis import Alert, ManualWorkLog, Score, Survey
from app.models.team import Team, TeamMember
from app.schemas.auth import CurrentUser
from app.services.audit_service import AuditLogService, get_audit_service
from app.services.consent_service import ConsentService, get_consent_service


class ResearchTeamNotFoundError(Exception):
    """Raised when an explicitly requested team_id does not exist."""


class ResearchUnauthorizedError(Exception):
    """Raised when the instructor does not own or manage the requested team."""


class ResearchConsentError(Exception):
    """Raised when an explicitly requested team lacks full member consent."""


class ResearchExportService:
    """Builds strictly allowlisted, anonymized research datasets from PostgreSQL."""

    def __init__(
        self,
        consent_service: Optional[ConsentService] = None,
        audit_service: Optional[AuditLogService] = None,
    ):
        self.consent = consent_service or get_consent_service()
        self.audit = audit_service or get_audit_service()

    @staticmethod
    def pseudonymize_team_id(team_id: str) -> str:
        """Compute a deterministic HMAC-SHA256 team pseudonym using SECRET_KEY."""
        digest = hmac.new(
            settings.SECRET_KEY.encode("utf-8"),
            f"research_team:{team_id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:12]
        return f"team_{digest}"

    @staticmethod
    def _is_instructor_authorized(team: Team, current_user: CurrentUser) -> bool:
        return (
            team.created_by == current_user.id
            or team.id in current_user.managed_team_ids
            or "*" in current_user.managed_team_ids
        )

    def _get_eligible_teams(
        self,
        *,
        current_user: CurrentUser,
        db: Session,
        team_id: Optional[str] = None,
    ) -> List[Team]:
        if team_id is not None:
            team = db.query(Team).filter(Team.id == team_id).first()
            if team is None:
                raise ResearchTeamNotFoundError(f"Team '{team_id}' not found.")
            if not self._is_instructor_authorized(team, current_user):
                raise ResearchUnauthorizedError(
                    f"You are not authorized to export research data for team '{team_id}'."
                )
            if not self.consent.is_team_consented(team.id, db=db):
                raise ResearchConsentError(
                    f"Team '{team_id}' does not have full member consent for research export."
                )
            return [team]

        all_teams = db.query(Team).order_by(Team.created_at.asc()).all()
        eligible: List[Team] = []
        for team in all_teams:
            if not self._is_instructor_authorized(team, current_user):
                continue
            if not self.consent.is_team_consented(team.id, db=db):
                continue
            eligible.append(team)
        return eligible

    def build_export_payload(
        self,
        *,
        current_user: CurrentUser,
        db: Session,
        team_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build strictly allowlisted anonymized research payload."""
        teams = self._get_eligible_teams(
            current_user=current_user,
            db=db,
            team_id=team_id,
        )

        exported_teams: List[Dict[str, Any]] = []
        for team in teams:
            team_pseudo = self.pseudonymize_team_id(team.id)
            members = (
                db.query(TeamMember)
                .filter(TeamMember.team_id == team.id)
                .all()
            )
            member_anon_map = {m.id: m.anonymised_id for m in members}

            scores = (
                db.query(Score)
                .filter(Score.team_id == team.id)
                .order_by(Score.week.asc(), Score.created_at.asc())
                .all()
            )
            alerts = {
                a.week: a
                for a in db.query(Alert).filter(Alert.team_id == team.id).all()
            }

            score_records: List[Dict[str, Any]] = []
            for s in scores:
                anon_id = member_anon_map.get(s.member_id)
                if not anon_id:
                    continue
                alert = alerts.get(s.week)
                score_records.append(
                    {
                        "member_anonymised_id": anon_id,
                        "week": s.week,
                        "model_version": s.model_version,
                        "share": float(s.share),
                        "facets": dict(s.facets or {}),
                        "flags": list(s.flags or []),
                        "imbalance": (
                            {"gini": float(alert.gini), "label": alert.label}
                            if alert is not None
                            else None
                        ),
                    }
                )

            surveys = (
                db.query(Survey)
                .filter(Survey.team_id == team.id)
                .order_by(Survey.submitted_at.asc())
                .all()
            )
            survey_records: List[Dict[str, Any]] = []
            for sv in surveys:
                rater_anon = member_anon_map.get(sv.rater_member_id)
                ratee_anon = member_anon_map.get(sv.ratee_member_id)
                if not rater_anon or not ratee_anon:
                    continue
                survey_records.append(
                    {
                        "rater_anonymised_id": rater_anon,
                        "ratee_anonymised_id": ratee_anon,
                        "percent": float(sv.percent),
                    }
                )

            work_logs = (
                db.query(ManualWorkLog)
                .filter(ManualWorkLog.team_id == team.id)
                .order_by(ManualWorkLog.work_date.asc(), ManualWorkLog.created_at.asc())
                .all()
            )
            work_log_records: List[Dict[str, Any]] = []
            for wl in work_logs:
                anon_id = member_anon_map.get(wl.member_id)
                if not anon_id:
                    continue
                work_log_records.append(
                    {
                        "member_anonymised_id": anon_id,
                        "category": wl.category,
                        "hours": float(wl.hours),
                        "status": wl.status,
                    }
                )

            exported_teams.append(
                {
                    "team_pseudonym": team_pseudo,
                    "course": team.course,
                    "member_anonymised_ids": sorted(member_anon_map.values()),
                    "scores": score_records,
                    "surveys": survey_records,
                    "work_logs": work_log_records,
                }
            )

        return {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "team_count": len(exported_teams),
            "teams": exported_teams,
        }

    def export_json(
        self,
        *,
        current_user: CurrentUser,
        db: Session,
        team_id: Optional[str] = None,
    ) -> tuple[str, int]:
        payload = self.build_export_payload(
            current_user=current_user,
            db=db,
            team_id=team_id,
        )
        return json.dumps(payload, indent=2), payload["team_count"]

    def export_csv(
        self,
        *,
        current_user: CurrentUser,
        db: Session,
        team_id: Optional[str] = None,
    ) -> tuple[str, int]:
        payload = self.build_export_payload(
            current_user=current_user,
            db=db,
            team_id=team_id,
        )
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "team_pseudonym",
                "course",
                "record_type",
                "member_anonymised_id",
                "ratee_anonymised_id",
                "week",
                "model_version",
                "share",
                "facets",
                "flags",
                "imbalance_gini",
                "imbalance_label",
                "survey_percent",
                "work_log_category",
                "work_log_hours",
                "work_log_status",
            ]
        )

        for t in payload["teams"]:
            tp = t["team_pseudonym"]
            course = t["course"]
            for s in t["scores"]:
                imb = s["imbalance"] or {}
                writer.writerow(
                    [
                        tp,
                        course,
                        "score",
                        s["member_anonymised_id"],
                        "",
                        s["week"],
                        s["model_version"],
                        s["share"],
                        json.dumps(s["facets"], sort_keys=True),
                        "|".join(s["flags"]),
                        imb.get("gini", ""),
                        imb.get("label", ""),
                        "",
                        "",
                        "",
                        "",
                    ]
                )
            for sv in t["surveys"]:
                writer.writerow(
                    [
                        tp,
                        course,
                        "survey",
                        sv["rater_anonymised_id"],
                        sv["ratee_anonymised_id"],
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        sv["percent"],
                        "",
                        "",
                        "",
                    ]
                )
            for wl in t["work_logs"]:
                writer.writerow(
                    [
                        tp,
                        course,
                        "work_log",
                        wl["member_anonymised_id"],
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        wl["category"],
                        wl["hours"],
                        wl["status"],
                    ]
                )

        return output.getvalue(), payload["team_count"]

    def record_export_audit(
        self,
        *,
        actor_id: str,
        export_format: str,
        exported_team_count: int,
    ) -> None:
        self.audit.log_action(
            actor_id=actor_id,
            action="RESEARCH_EXPORT_DOWNLOADED",
            target="research:export",
            details={
                "format": export_format,
                "exported_team_count": exported_team_count,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )


_research_export_service_instance: Optional[ResearchExportService] = None


def get_research_export_service() -> ResearchExportService:
    """Retrieve singleton instance of ResearchExportService."""
    global _research_export_service_instance
    if _research_export_service_instance is None:
        _research_export_service_instance = ResearchExportService()
    return _research_export_service_instance
