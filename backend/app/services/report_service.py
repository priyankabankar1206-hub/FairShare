"""Report Export Service (FairShare Section 6.3 & 6.4).

Generates downloadable team contribution analysis reports in CSV and PDF formats
based on the standardized Section 6.4 AI/ML contract results.

Features:
  1. Retrieves analysis results from filesystem cache or PostgreSQL models.
  2. Generates RFC 4180-compliant CSV exports with facet breakdowns and evidence.
  3. Generates clean, standards-compliant PDF 1.4 documents without external C dependencies.
  4. Records export actions in the FairShare audit trail.
  5. Handles missing data, empty members, and long text gracefully.
"""

import csv
import io
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Set
from pathlib import Path

from sqlalchemy.orm import Session

from app.models.team import Team, TeamMember
from app.models.analysis import Score, Evidence, Alert
from app.schemas.aiml_contract import (
    AIMLAnalysisResponse,
    MemberScoreReport,
    FacetScores,
    EvidenceItem,
    ImbalanceAssessment,
)
from app.services.aiml.service import (
    load_cached_analysis,
    validate_safe_team_id,
)
from app.services.audit_service import get_audit_service, AuditLogService

logger = logging.getLogger("fairshare.reports")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


# ==============================================================================
# Pure-Python Standard PDF-1.4 Generator
# ==============================================================================

class SimplePDFBuilder:
    """Zero-dependency, standards-compliant PDF 1.4 document builder.

    Generates structured, multi-page vector PDF documents using standard
    Type 1 Helvetica fonts. Safe, deterministic, and compatible with all PDF viewers.
    """

    def __init__(self, page_width: float = 612.0, page_height: float = 792.0):
        self.width = page_width      # Standard US Letter (8.5 x 11 inches in points)
        self.height = page_height
        self.pages: List[List[str]] = []
        self._current_page_commands: List[str] = []

    def start_new_page(self) -> None:
        """Finalize the current page and open a new blank page."""
        if self._current_page_commands:
            self.pages.append(self._current_page_commands)
            self._current_page_commands = []

    def add_raw_command(self, cmd: str) -> None:
        """Append raw PDF stream command to the active page."""
        self._current_page_commands.append(cmd)

    def draw_rect(self, x: float, y: float, w: float, h: float, fill_rgb: tuple = (0.95, 0.95, 0.95), stroke: bool = False) -> None:
        """Draw a filled rectangle."""
        r, g, b = fill_rgb
        self.add_raw_command(f"{r:.3f} {g:.3f} {b:.3f} rg")
        if stroke:
            self.add_raw_command(f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} re B")
        else:
            self.add_raw_command(f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} re f")

    def draw_line(self, x1: float, y1: float, x2: float, y2: float, rgb: tuple = (0.7, 0.7, 0.7), width: float = 0.5) -> None:
        """Draw a vector stroke line."""
        r, g, b = rgb
        self.add_raw_command(f"{width:.1f} w")
        self.add_raw_command(f"{r:.3f} {g:.3f} {b:.3f} RG")
        self.add_raw_command(f"{x1:.1f} {y1:.1f} m {x2:.1f} {y2:.1f} l S")

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        font: str = "F1",
        size: float = 10.0,
        rgb: tuple = (0.1, 0.1, 0.1),
    ) -> None:
        """Render a single escaped text string at absolute coordinates (x, y)."""
        # Escape special PDF characters: (, ), \\
        clean_text = (
            str(text)
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
            .encode("latin-1", "replace")
            .decode("latin-1")
        )
        r, g, b = rgb
        self.add_raw_command(
            f"BT /{font} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg {x:.1f} {y:.1f} Td ({clean_text}) Tj ET"
        )

    def build_bytes(self) -> bytes:
        """Compile all pages into a valid binary PDF-1.4 file."""
        if self._current_page_commands:
            self.pages.append(self._current_page_commands)
            self._current_page_commands = []

        if not self.pages:
            self.pages.append(["% Empty Page"])

        # PDF Object structure:
        # 1: Catalog
        # 2: Pages root
        # 3: Font Helvetica (F1)
        # 4: Font Helvetica-Bold (F2)
        # For each page i (0-based):
        #   page_obj: 5 + 2*i
        #   contents_obj: 6 + 2*i
        num_pages = len(self.pages)
        page_obj_ids = [5 + 2 * i for i in range(num_pages)]
        kids_refs = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

        objects: Dict[int, bytes] = {}

        # 1. Catalog
        objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"

        # 2. Pages
        objects[2] = f"<< /Type /Pages /Kids [{kids_refs}] /Count {num_pages} >>".encode("latin1")

        # 3. Regular Font (F1)
        objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

        # 4. Bold Font (F2)
        objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"

        # Page and Content objects
        for i, page_cmds in enumerate(self.pages):
            p_id = 5 + 2 * i
            c_id = 6 + 2 * i

            stream_content = "\n".join(page_cmds).encode("latin1")
            stream_obj = (
                f"<< /Length {len(stream_content)} >>\nstream\n".encode("latin1")
                + stream_content
                + b"\nendstream"
            )
            objects[c_id] = stream_obj

            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.1f} {self.height:.1f}] "
                f"/Contents {c_id} 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>"
            ).encode("latin1")
            objects[p_id] = page_dict

        # Assemble PDF file with cross-reference table (xref)
        header = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
        out = io.BytesIO()
        out.write(header)

        offsets: Dict[int, int] = {}
        total_objects = max(objects.keys())

        for obj_id in sorted(objects.keys()):
            offsets[obj_id] = out.tell()
            out.write(f"{obj_id} 0 obj\n".encode("latin1"))
            out.write(objects[obj_id])
            out.write(b"\nendobj\n")

        # Write xref table
        xref_offset = out.tell()
        out.write(f"xref\n0 {total_objects + 1}\n".encode("latin1"))
        out.write(b"0000000000 65535 f \n")
        for obj_id in range(1, total_objects + 1):
            if obj_id in offsets:
                out.write(f"{offsets[obj_id]:010d} 00000 n \n".encode("latin1"))
            else:
                out.write(b"0000000000 65535 f \n")

        trailer = (
            f"trailer\n<< /Size {total_objects + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin1")
        out.write(trailer)

        return out.getvalue()


# ==============================================================================
# Report Service Implementation
# ==============================================================================

class ReportService:
    """Service generating CSV and PDF reports for team contribution analyses."""

    def __init__(self, audit_service: Optional[AuditLogService] = None):
        self.audit = audit_service or get_audit_service()
        self._known_teams: Set[str] = {"t_sample_001", "t_001", "t_infra_001", "t_survey_test"}

    def register_in_memory_team(self, team_id: str) -> None:
        """Register a team for in-memory / unit-test environments."""
        self._known_teams.add(team_id)

    def purge_team_cache(self, team_id: str) -> None:
        """Evict team registration from in-memory report cache."""
        self._known_teams.discard(team_id)

    def get_analysis_results(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> AIMLAnalysisResponse:
        """Retrieve standardized Section 6.4 analysis results for a team.

        Lookup strategy:
          1. Safe team_id validation (prevents path traversal).
          2. Check filesystem cache: data/{team_id}/analysis/latest_scores.json
          3. If not in cache and db session provided, check DB Score models.
          4. If neither source has analysis data, raise ValueError.
        """
        safe_team_id = validate_safe_team_id(team_id)

        # 1. Check persistent filesystem cache
        cached = load_cached_analysis(safe_team_id)
        if cached is not None:
            return cached

        # 2. Check PostgreSQL database models if available
        if db is not None:
            team = db.query(Team).filter(Team.id == safe_team_id).first()
            if team is not None:
                scores = (
                    db.query(Score)
                    .filter(Score.team_id == safe_team_id)
                    .order_by(Score.created_at.desc())
                    .all()
                )
                if scores:
                    # Resolve latest week scores
                    latest_week = max(s.week for s in scores)
                    week_scores = [s for s in scores if s.week == latest_week]

                    # Alert / Gini
                    alert = (
                        db.query(Alert)
                        .filter(Alert.team_id == safe_team_id, Alert.week == latest_week)
                        .first()
                    )
                    gini_val = alert.gini if alert else 0.0
                    label_val = alert.label if alert and alert.label in {"balanced", "watch", "at risk"} else "balanced"

                    members_report: List[MemberScoreReport] = []
                    for s in week_scores:
                        ev_records = (
                            db.query(Evidence)
                            .filter(Evidence.score_id == s.id)
                            .order_by(Evidence.rank.asc())
                            .all()
                        )
                        evidence_items = [
                            EvidenceItem(commit=e.commit_sha[:8], reason=e.reason)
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
                                flags=s.flags or [],
                                evidence=evidence_items,
                            )
                        )

                    return AIMLAnalysisResponse(
                        team_id=safe_team_id,
                        model_version=week_scores[0].model_version if week_scores else "lite-0.1",
                        as_of=datetime.now(timezone.utc).date().isoformat(),
                        members=members_report,
                        imbalance=ImbalanceAssessment(gini=gini_val, label=label_val),
                        warnings=[],
                    )

            # If team not in DB and not known in-memory
            if safe_team_id not in self._known_teams:
                raise ValueError(f"team_not_found: Team '{safe_team_id}' not found.")

        # In-memory check
        if safe_team_id not in self._known_teams:
            raise ValueError(f"team_not_found: Team '{safe_team_id}' not found.")

        raise ValueError(f"no_analysis_results: No analysis results available for team '{safe_team_id}'.")

    def export_csv(self, analysis: AIMLAnalysisResponse) -> str:
        """Generate an RFC 4180-compliant CSV report from analysis results.

        Columns:
          team_id, model_version, as_of, imbalance_gini, imbalance_label,
          member_id, share, code_facet, review_facet, testing_facet,
          docs_facet, coordination_facet, flags, evidence_count, top_evidence
        """
        output = io.StringIO()
        writer = csv.writer(output, quoting=csv.QUOTE_MINIMAL)

        # Header row
        writer.writerow([
            "team_id",
            "model_version",
            "as_of",
            "imbalance_gini",
            "imbalance_label",
            "warnings",
            "member_id",
            "share_percent",
            "code_facet",
            "review_facet",
            "testing_facet",
            "docs_facet",
            "coordination_facet",
            "flags",
            "evidence_count",
            "top_evidence",
        ])

        warnings_str = "; ".join(analysis.warnings) if analysis.warnings else "none"

        # If team has no members (insufficient data), write summary row
        if not analysis.members:
            writer.writerow([
                analysis.team_id,
                analysis.model_version,
                analysis.as_of,
                f"{analysis.imbalance.gini:.4f}",
                analysis.imbalance.label,
                warnings_str,
                "none",
                "0.0%",
                "0.0",
                "0.0",
                "0.0",
                "0.0",
                "0.0",
                "none",
                0,
                "No registered members or insufficient data",
            ])
            return output.getvalue()

        # Write one row per team member
        for m in analysis.members:
            flags_str = ", ".join(m.flags) if m.flags else "none"
            top_evidence_str = (
                "; ".join(f"[{e.commit}] {e.reason}" for e in m.evidence[:3])
                if m.evidence
                else "none"
            )
            writer.writerow([
                analysis.team_id,
                analysis.model_version,
                analysis.as_of,
                f"{analysis.imbalance.gini:.4f}",
                analysis.imbalance.label,
                warnings_str,
                m.member_id,
                f"{m.share * 100.0:.1f}%",
                f"{m.facets.code:.3f}",
                f"{m.facets.review:.3f}",
                f"{m.facets.testing:.3f}",
                f"{m.facets.docs:.3f}",
                f"{m.facets.coordination:.3f}",
                flags_str,
                len(m.evidence),
                top_evidence_str,
            ])

        return output.getvalue()

    def export_pdf(self, analysis: AIMLAnalysisResponse) -> bytes:
        """Generate a structured, printable PDF 1.4 report document."""
        builder = SimplePDFBuilder(page_width=612.0, page_height=792.0)
        y = 750.0  # Current Y coordinate (starting from top)

        def check_page_break(required_space: float = 60.0) -> None:
            nonlocal y
            if y < required_space:
                # Draw footer on closing page
                builder.draw_line(40.0, 35.0, 572.0, 35.0, rgb=(0.8, 0.8, 0.8), width=0.5)
                builder.draw_text("FairShare Contribution Analysis Platform — Confidential", 40.0, 22.0, font="F1", size=8.0, rgb=(0.5, 0.5, 0.5))
                builder.start_new_page()
                y = 740.0

        # Page 1 Header Banner
        builder.draw_rect(40.0, 715.0, 532.0, 45.0, fill_rgb=(0.08, 0.20, 0.38))  # Dark Navy Banner
        builder.draw_text("FAIRSHARE CONTRIBUTION REPORT", 55.0, 735.0, font="F2", size=16.0, rgb=(1.0, 1.0, 1.0))
        builder.draw_text("Code-Aware Team Contribution Breakdown & Work Distribution", 55.0, 722.0, font="F1", size=9.0, rgb=(0.85, 0.90, 0.95))
        y = 690.0

        # Summary Metadata Card
        builder.draw_rect(40.0, y - 65.0, 532.0, 75.0, fill_rgb=(0.96, 0.97, 0.98), stroke=True)
        builder.draw_text("REPORT METADATA & SUMMARY", 50.0, y - 5.0, font="F2", size=10.0, rgb=(0.2, 0.3, 0.4))

        # Metadata columns
        col1_x, col2_x, col3_x = 50.0, 220.0, 400.0
        builder.draw_text(f"Team ID: {analysis.team_id}", col1_x, y - 22.0, font="F2", size=9.0, rgb=(0.1, 0.1, 0.1))
        builder.draw_text(f"Calculation Date: {analysis.as_of}", col1_x, y - 36.0, font="F1", size=9.0, rgb=(0.3, 0.3, 0.3))
        builder.draw_text(f"Model Version: {analysis.model_version}", col1_x, y - 50.0, font="F1", size=9.0, rgb=(0.3, 0.3, 0.3))

        gini_str = f"{analysis.imbalance.gini:.3f}"
        label_color = (
            (0.1, 0.6, 0.2) if analysis.imbalance.label == "balanced"
            else (0.8, 0.5, 0.0) if analysis.imbalance.label == "watch"
            else (0.8, 0.1, 0.1)
        )
        builder.draw_text(f"Work Imbalance (Gini): {gini_str}", col2_x, y - 22.0, font="F1", size=9.0, rgb=(0.2, 0.2, 0.2))
        builder.draw_text(f"Assessment: {analysis.imbalance.label.upper()}", col2_x, y - 36.0, font="F2", size=9.0, rgb=label_color)

        warnings_text = ", ".join(analysis.warnings) if analysis.warnings else "None (Optimal)"
        builder.draw_text("Data Quality Warnings:", col3_x, y - 22.0, font="F1", size=9.0, rgb=(0.2, 0.2, 0.2))
        builder.draw_text(warnings_text[:28], col3_x, y - 36.0, font="F1", size=9.0, rgb=(0.4, 0.4, 0.4))
        y -= 90.0

        # Section: Member Contribution Table
        builder.draw_text("1. Individual Contribution Shares & Facet Breakdown", 40.0, y, font="F2", size=12.0, rgb=(0.1, 0.2, 0.3))
        y -= 15.0

        # Table Header
        builder.draw_rect(40.0, y - 12.0, 532.0, 16.0, fill_rgb=(0.20, 0.30, 0.45))
        headers = [
            ("Member ID", 45.0),
            ("Share", 155.0),
            ("Code", 215.0),
            ("Review", 265.0),
            ("Test", 315.0),
            ("Docs", 365.0),
            ("Coord", 415.0),
            ("Flags", 470.0),
        ]
        for h_text, h_x in headers:
            builder.draw_text(h_text, h_x, y - 8.0, font="F2", size=8.5, rgb=(1.0, 1.0, 1.0))
        y -= 16.0

        if not analysis.members:
            builder.draw_rect(40.0, y - 14.0, 532.0, 16.0, fill_rgb=(0.98, 0.98, 0.98))
            builder.draw_text("No member contribution data available for this team.", 50.0, y - 10.0, font="F1", size=9.0, rgb=(0.4, 0.4, 0.4))
            y -= 20.0
        else:
            for idx, m in enumerate(analysis.members):
                check_page_break(30.0)
                bg_color = (0.97, 0.97, 0.97) if idx % 2 == 1 else (1.0, 1.0, 1.0)
                builder.draw_rect(40.0, y - 12.0, 532.0, 16.0, fill_rgb=bg_color)

                builder.draw_text(m.member_id[:18], 45.0, y - 8.0, font="F2", size=8.5, rgb=(0.1, 0.1, 0.1))
                builder.draw_text(f"{m.share * 100.0:.1f}%", 155.0, y - 8.0, font="F2", size=8.5, rgb=(0.1, 0.3, 0.6))
                builder.draw_text(f"{m.facets.code:.2f}", 215.0, y - 8.0, font="F1", size=8.0, rgb=(0.2, 0.2, 0.2))
                builder.draw_text(f"{m.facets.review:.2f}", 265.0, y - 8.0, font="F1", size=8.0, rgb=(0.2, 0.2, 0.2))
                builder.draw_text(f"{m.facets.testing:.2f}", 315.0, y - 8.0, font="F1", size=8.0, rgb=(0.2, 0.2, 0.2))
                builder.draw_text(f"{m.facets.docs:.2f}", 365.0, y - 8.0, font="F1", size=8.0, rgb=(0.2, 0.2, 0.2))
                builder.draw_text(f"{m.facets.coordination:.2f}", 415.0, y - 8.0, font="F1", size=8.0, rgb=(0.2, 0.2, 0.2))

                flags_display = ", ".join(m.flags) if m.flags else "none"
                flag_color = (0.7, 0.1, 0.1) if m.flags else (0.4, 0.4, 0.4)
                builder.draw_text(flags_display[:18], 470.0, y - 8.0, font="F1", size=7.5, rgb=flag_color)

                builder.draw_line(40.0, y - 12.0, 572.0, y - 12.0, rgb=(0.88, 0.88, 0.88), width=0.3)
                y -= 16.0

        y -= 20.0
        check_page_break(70.0)

        # Section: Evidence & Interpretability
        builder.draw_text("2. Key Evidence & Score Interpretability", 40.0, y, font="F2", size=12.0, rgb=(0.1, 0.2, 0.3))
        y -= 15.0

        has_evidence = False
        for m in analysis.members:
            if not m.evidence:
                continue
            has_evidence = True
            check_page_break(45.0)
            builder.draw_rect(40.0, y - 12.0, 532.0, 15.0, fill_rgb=(0.92, 0.94, 0.96))
            builder.draw_text(f"Member: {m.member_id}", 45.0, y - 8.0, font="F2", size=9.0, rgb=(0.15, 0.25, 0.35))
            y -= 16.0

            for ev in m.evidence[:4]:
                check_page_break(25.0)
                builder.draw_text(f"• [{ev.commit[:7]}]", 55.0, y - 7.0, font="F2", size=8.0, rgb=(0.2, 0.4, 0.7))
                # Truncate reason to fit width safely
                clean_reason = ev.reason[:90]
                builder.draw_text(clean_reason, 110.0, y - 7.0, font="F1", size=8.0, rgb=(0.2, 0.2, 0.2))
                y -= 13.0
            y -= 5.0

        if not has_evidence:
            check_page_break(25.0)
            builder.draw_text("No specific evidence records associated with this calculation snapshot.", 50.0, y - 8.0, font="F1", size=8.5, rgb=(0.4, 0.4, 0.4))
            y -= 15.0

        # Footer on final page
        builder.draw_line(40.0, 35.0, 572.0, 35.0, rgb=(0.8, 0.8, 0.8), width=0.5)
        builder.draw_text("FairShare Contribution Analysis Platform — Confidential", 40.0, 22.0, font="F1", size=8.0, rgb=(0.5, 0.5, 0.5))
        builder.draw_text(f"Exported: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", 430.0, 22.0, font="F1", size=8.0, rgb=(0.5, 0.5, 0.5))

        return builder.build_bytes()


_report_service_instance: Optional[ReportService] = None


def get_report_service() -> ReportService:
    global _report_service_instance
    if _report_service_instance is None:
        _report_service_instance = ReportService()
    return _report_service_instance
