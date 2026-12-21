from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PillowImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

from ..analysis.component_presence import blocks_jewellery_labels
from ..analysis.rejection_evidence import source_bbox
from ..analysis.vision import translate_roi_to_crop
from ..domain.weights import captured_weight_decimals, format_captured_weight, format_grams
from ..domain.workflow import is_group_photo
from .report_service import GroupPhotoSummary, ReportService, format_report_timestamp


def _date(value: str | None) -> str:
    return format_report_timestamp(value, missing="Pending")


def _elapsed(start: str | None, end: str | None) -> str:
    if not start or not end:
        return "Pending"
    difference = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    duration = abs(difference)
    seconds = duration.days * 86400 + duration.seconds
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}.{duration.microseconds // 1000:03d}"
    if days:
        formatted = f"{days}d {formatted}"
    if difference.days < 0:
        formatted += " (end occurred first)"
    return formatted


def _pdf_image(source: PillowImage.Image, width: float, height: float) -> Image:
    source = source.convert("RGB")
    source.thumbnail((round(width * 2.5), round(height * 2.5)), PillowImage.Resampling.LANCZOS)
    buffer = io.BytesIO()
    source.save(buffer, "JPEG", quality=87)
    buffer.seek(0)
    image = Image(buffer)
    image._restrictSize(width, height)
    image.hAlign = "CENTER"
    return image


def _file_image(path: str | None, width: float, height: float, *, region: dict[str, int] | None = None) -> Image | None:
    if not path or not Path(path).is_file():
        return None
    with PillowImage.open(path) as source:
        photo = ImageOps.exif_transpose(source)
        bounds = translate_roi_to_crop(region, None, photo.width, photo.height)
        if bounds:
            x, y = bounds["x"], bounds["y"]
            photo = photo.crop((x, y, x + bounds["w"], y + bounds["h"]))
        return _pdf_image(photo, width, height)


def generate_session_report(reports: ReportService, session: dict, records: list, generated_at: str, *,
                            video_base_url: str | None = None, video_references: dict | None = None,
                            video_urls: dict | None = None) -> io.BytesIO:
    accepted = {"single": [], "group": [], "pledge": [], "release": []}
    latest_tare_attempts = {}
    attempts = []
    first_image = first_accepted = None
    for row, state in records:
        kind = row["loan_kind"]
        if kind in ("single", "group"):
            first_image = first_image or state["captured_at"]
            valid = state["status"] == "complete" and not blocks_jewellery_labels(state)
        else:
            valid = bool(row["loan_packet"])
            if not row["loan_removed_at"]:
                latest_tare_attempts[kind] = state
        if valid and not row["loan_removed_at"]:
            accepted["group" if is_group_photo(kind, state) else kind].append(state)
            if kind in ("single", "group"):
                first_accepted = first_accepted or state["captured_at"]
        else:
            attempts.append((row, state))

    individual = accepted["single"]
    group_photos = accepted["group"]
    tare_captures = []
    tare_times = {}
    for mode in ("pledge", "release"):
        if accepted[mode]:
            state = accepted[mode][-1]
            packet = state["loan_packet"]
            awaiting_confirmation = False
        else:
            state = latest_tare_attempts.get(mode) or {}
            packet = state.get("los_verified_packet")
            if state.get("status") != "complete" or not packet:
                continue
            awaiting_confirmation = True
        tare_captures.append((mode, state, packet, awaiting_confirmation))
        tare_times[mode] = state["captured_at"]
    pledge_at, release_at = tare_times.get("pledge"), tare_times.get("release")
    started = session["initiated_at"]
    styles = getSampleStyleSheet()
    styles["Title"].fontSize = 17
    styles["Heading2"].textColor = colors.HexColor("#755017")
    styles["BodyText"].spaceBefore = 0
    styles["BodyText"].spaceAfter = 0
    styles["BodyText"].leading = 13
    styles.add(ParagraphStyle(
        "CaptureTimestamp", parent=styles["BodyText"], fontName="Helvetica-Bold",
        fontSize=13, leading=17, textColor=colors.HexColor("#14233B"), spaceAfter=3,
    ))
    styles.add(ParagraphStyle("TareCaption", parent=styles["BodyText"], alignment=TA_CENTER))
    styles.add(ParagraphStyle("TareTimestamp", parent=styles["CaptureTimestamp"], alignment=TA_CENTER))

    def paragraph(value, style="BodyText"):
        return Paragraph(escape(str(value)), styles[style])

    def simple_table(rows, widths):
        table = Table(rows, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
        ]))
        return table

    def pair(label, value):
        return [paragraph(label), paragraph(value)]

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, title="Session Jewellery Report",
        topMargin=11 * mm, bottomMargin=13 * mm, leftMargin=13 * mm, rightMargin=13 * mm,
    )
    logos = [
        reports.company_report_logo(38 * mm, 12 * mm) or "",
        _file_image(str(reports.client_logo), 38 * mm, 12 * mm) or "",
    ]
    story = [simple_table([logos], [89 * mm, 89 * mm]), paragraph("Session Jewellery Report", "Title")]

    weighed = [state for state in individual if state.get("weight_g") is not None]
    gross = sum(state["weight_g"] for state in weighed)
    gross_decimals = max((captured_weight_decimals(state) for state in weighed), default=2)
    different_first_image = first_image != first_accepted
    summary = [
        pair("Loan ID", session["los_loan_id"]) if session.get("los_loan_id") else pair("Session ID", session["session_id"]),
        *([pair("Declared jewel count", session["declared_piece_count"])] if session.get("declared_piece_count") is not None else []),
        pair("Individual jewels captured", len(individual)),
        pair("Individual weight total", format_grams(gross, gross_decimals) if individual else "Pending"),
        pair("Group photos", len(group_photos)),
        pair("Session started", _date(started)),
        pair("Jewellery completed", _date(session["jewellery_completed_at"])),
    ]
    chronology = [
        pair("First jewellery image" if not different_first_image else "First jewellery image recorded", _date(first_image)),
        *([pair("First accepted jewellery image", _date(first_accepted))] if different_first_image else []),
        pair("Pledge tare captured", _date(pledge_at)),
        pair("Release tare captured", _date(release_at)),
        pair("PDF generated", _date(generated_at)),
        pair("Initiated to first jewellery image", _elapsed(started, first_image)),
        pair("Initiated to pledge tare", _elapsed(started, pledge_at)),
        pair("First jewellery image to pledge tare", _elapsed(first_image, pledge_at)),
        *([pair("First accepted image to pledge tare", _elapsed(first_accepted, pledge_at))] if different_first_image else []),
        pair("Pledge tare to release tare", _elapsed(pledge_at, release_at)),
    ]
    def metadata_table(rows):
        table = simple_table(rows, [79 * mm, 99 * mm])
        table.setStyle(TableStyle([("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#F5F3EE"), colors.white])]))
        return table

    story.append(metadata_table(summary))

    def grid(title, cells, columns):
        if cells:
            width = 178 * mm / columns
            rows = [cells[i:i + columns] for i in range(0, len(cells), columns)]
            rows[-1] += [""] * (columns - len(rows[-1]))
            story.append(KeepTogether([paragraph(title, "Heading2"), simple_table(rows[:1], [width] * columns)]))
            if len(rows) > 1:
                story.append(simple_table(rows[1:], [width] * columns))

    if individual:
        rows = [[paragraph(label) for label in ("S/N", "Jewel type", "Weight", "Capture date and time", "Image")]]
        for index, state in enumerate(individual, 1):
            classification = state.get("classification") or {}
            item = next(iter(classification.get("items") or []), {})
            region = source_bbox(state, item.get("bbox")) or (state.get("rois") or {}).get("testbed_source")
            image = _file_image((state.get("paths") or {}).get("original"), 60 * mm, 46 * mm, region=region)
            label = classification.get("confirmed_label") or item.get("confirmed_label") or "Unknown type"
            rows.append([
                paragraph(f"J{index}"),
                paragraph(label),
                paragraph(format_captured_weight(state)),
                paragraph(_date(state["captured_at"])),
                image or paragraph("Image unavailable"),
            ])
        inventory = Table(rows, colWidths=[14 * mm, 30 * mm, 20 * mm, 49 * mm, 65 * mm],
                          repeatRows=1, hAlign="LEFT")
        inventory.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDE7DC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F3EE")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([paragraph("Individual jewel register", "Heading2"), inventory])

    for index, state in enumerate(group_photos, 1):
        group = GroupPhotoSummary.from_capture(state, session.get("declared_piece_count"), individual)
        try:
            image = _pdf_image(reports._result_image(state, group=group), 175 * mm, 140 * mm)
        except OSError:
            image = _file_image((state.get("paths") or {}).get("evidence"), 175 * mm, 140 * mm)
        count = f"{group.count} {'jewel' if group.count == 1 else 'jewels'}" if group.count is not None else "Jewel count unavailable"
        cell = [
            paragraph(_date(state["captured_at"]), "CaptureTimestamp"),
            paragraph(f"Group photo {index} | {count} | Combined weight: {format_captured_weight(state)}"),
            image or paragraph("Image unavailable"),
        ]
        if index == 1:
            cell.insert(0, paragraph("Group photos", "Heading2"))
        story.append(KeepTogether(cell))

    if tare_captures:
        column_width = 178 * mm / len(tare_captures)
        image_width = column_width - 5 * mm
        image_height = (120 if len(tare_captures) == 1 else 105) * mm
        captions, images = [], []
        for mode, state, packet, awaiting_confirmation in tare_captures:
            paths = state.get("paths") or {}
            evidence = None
            for key in ("evidence", "original"):
                try:
                    evidence = _file_image(paths.get(key), image_width, image_height)
                except OSError:
                    continue
                if evidence is not None:
                    break
            captions.append([
                paragraph(f"{mode.title()} tare | {packet} | {format_captured_weight(state)}", "TareCaption"),
                paragraph(_date(state["captured_at"]), "TareTimestamp"),
                *([paragraph("Awaiting upload confirmation", "TareCaption")] if awaiting_confirmation else []),
            ])
            images.append(evidence or paragraph("Image unavailable", "TareCaption"))
        tare_table = simple_table([captions, images], [column_width] * len(tare_captures))
        tare_table.setStyle(TableStyle([("ALIGN", (0, 1), (-1, 1), "CENTER")]))
        story.append(KeepTogether([paragraph("Packet tare evidence", "Heading2"), tare_table]))

    # Associate session evidence with each individual jewel, group and packet tare.
    sections = [(f"Jewel {index}", state) for index, state in enumerate(individual, 1)]
    sections.extend((f"Group photo {index}", state) for index, state in enumerate(group_photos, 1))
    sections.extend((f"{mode.title()} tare", state) for mode, state, _, _ in tare_captures)
    for label, state in sections:
        paths = state.get("paths") or {}
        if not (state.get("pre_placement_check") or state.get("live_detections") or paths.get("video")):
            continue
        video_url = (video_urls or {}).get(state["id"])
        reference = (video_references or {}).get(state["id"])
        if paths.get("video") and video_base_url:
            video_url = f"{video_base_url}api/captures/{state['id']}/video"
        elif paths.get("video") and not video_url and reference is None:
            reference = "Video recording retained at the capture station."
        evidence = reports.session_evidence(state, styles["Heading2"], styles["BodyText"],
                                            video_url=video_url, video_reference=reference)
        story.append(paragraph(f"{label} | Session evidence", "Heading2"))
        story.extend(evidence)

    supporting = []
    for index, state in enumerate(individual, 1):
        for item in (state.get("result") or {}).get("items") or []:
            for result_type in ("dimensions", "beads", "stones"):
                image = _file_image((item.get(result_type) or {}).get("image"), 83 * mm, 56 * mm)
                if image:
                    supporting.append([paragraph(f"J{index} | {result_type.title()}"), image])
    grid("Supporting result images", supporting, 2)

    story.append(KeepTogether([paragraph("Session timing", "Heading2"), metadata_table(chronology)]))

    displayed_tare_ids = {state["id"] for _, state, _, _ in tare_captures}
    attempts = [(row, state) for row, state in attempts if state["id"] not in displayed_tare_ids]
    if attempts:
        story.append(paragraph("Other capture attempts", "Heading2"))
        history = []
        for row, state in attempts:
            label = {"single": "Jewellery", "group": "Group photo", "pledge": "Pledge tare", "release": "Release tare"}[row["loan_kind"]]
            description = state.get("loan_verification") or state.get("rejection_reason") or state["status"].replace("_", " ").capitalize()
            if row["loan_removed_at"]:
                description = f"Removed {_date(row['loan_removed_at'])}"
            history.append(pair(f"{label} | {_date(state['captured_at'])}", description))
        story.append(simple_table(history, [79 * mm, 99 * mm]))

    def page_number(canvas, _):
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(196 * mm, 7 * mm, str(canvas.getPageNumber()))

    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    buffer.seek(0)
    return buffer
