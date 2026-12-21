from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape, quoteattr

import cv2
import numpy as np
from PIL import Image as PillowImage, ImageDraw, ImageFont, ImageOps

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..packet_scanner.config import FED_BANK_PACKET_MODEL
from ..analysis.vision import group_photo_outlines
from ..core.config import PROJECT_ROOT
from ..domain.weights import format_captured_weight, stone_estimation_enabled, weight_rows, weight_summary
from ..domain.bangle_sizes import size_for_dimensions
from ..domain.ring_sizes import ring_size_rows
from ..domain.workflow import capture_piece_count, group_photo_piece_count, label_key


def format_report_timestamp(value: str | None, *, missing: str = "Unavailable") -> str:
    if not value:
        return missing

    timestamp = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        moment = datetime.fromisoformat(timestamp)
    except ValueError:
        return value

    date = f"{moment.day} {moment:%b %Y}"
    time = moment.strftime("%I:%M:%S %p").lstrip("0")
    return f"{date} · {time}"


@dataclass(frozen=True)
class GroupPhotoSummary:
    count: int | None
    labels: tuple[str, ...]
    reference: dict[str, Any] | None

    @classmethod
    def from_capture(cls, state: dict[str, Any], declared_count: int | None,
                     individuals: list[dict[str, Any]]) -> GroupPhotoSummary:
        count = group_photo_piece_count(state, declared_count)
        labels = tuple(
            (jewel.get("classification") or {}).get("confirmed_label") or "Unknown type"
            for jewel in individuals
        ) if count == len(individuals) else ()
        reference = next((jewel for jewel in reversed(individuals)
                          if (jewel.get("rois") or {}).get("processing")
                          and (jewel.get("paths") or {}).get("testbed_mask")), None)
        return cls(count, labels, reference)

    def outlines(self, state: dict[str, Any], photo: PillowImage.Image) -> list[tuple[int, int, int, int]]:
        if not self.count:
            return []
        items = (state.get("classification") or {}).get("items") or []
        if len(items) == self.count and all(item.get("bbox") for item in items):
            roi = (state.get("rois") or {}).get("processing") or {}
            boxes = []
            for item in items:
                bbox = item["bbox"]
                left, top = bbox["x"] + roi.get("x", 0), bbox["y"] + roi.get("y", 0)
                boxes.append((left, top, left + bbox["w"] - 1, top + bbox["h"] - 1))
            return boxes
        if self.reference is None:
            return []
        mask_path = Path(self.reference["paths"]["testbed_mask"])
        valid_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.is_file() else None
        if valid_mask is None:
            return []
        rois = self.reference["rois"]
        return group_photo_outlines(cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR),
                                    rois["processing"], valid_mask, rois.get("working_apriltag"), self.count)


class ReportService:
    def __init__(self) -> None:
        self.company_logo = PROJECT_ROOT / "assets" / "branding" / "embsys_logo.png"
        self.client_logo = PROJECT_ROOT / "assets" / "branding" / "logo.jpg"

    @staticmethod
    def _result_font(size: int, bold: bool = False):
        candidates = (
            Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        )
        for candidate in candidates:
            if candidate.is_file():
                return ImageFont.truetype(str(candidate), size=size)
        return ImageFont.load_default()

    @staticmethod
    def _fit_text(draw: ImageDraw.ImageDraw, text: str, max_width: int, preferred_size: int, bold: bool = False):
        size = preferred_size
        while size > 18:
            font = ReportService._result_font(size, bold)
            if draw.textbbox((0, 0), text, font=font)[2] <= max_width:
                return font
            size -= 2
        return ReportService._result_font(size, bold)

    def generate_tare_result_image(self, state: dict[str, Any]) -> PillowImage.Image:
        """Place packet verification beside the untouched tare photograph."""
        original_path = Path(state["paths"]["original"])
        with PillowImage.open(original_path) as source:
            capture = ImageOps.exif_transpose(source).convert("RGB")
        if state.get("photo_only"):
            return capture

        image_width, image_height = capture.size
        panel_width = max(480, min(780, round(image_width * 0.54)))
        output = PillowImage.new("RGB", (image_width + panel_width, image_height), "#F3F6F9")
        output.paste(capture, (0, 0))
        draw = ImageDraw.Draw(output)
        scale = min(panel_width / 580, image_height / 1920)

        def px(value: float) -> int:
            return max(1, round(value * scale))

        packet = (state.get("result") or {}).get("packet") or {}
        for detection in packet.get("detections") or []:
            points = detection.get("points") or []
            if len(points) == 4:
                polygon = [tuple(point) for point in points]
                draw.line(polygon + polygon[:1], fill="#51C8A6", width=px(5))

        left = image_width
        x = left + px(42)
        right = image_width + panel_width - px(42)
        width = right - x
        navy, gold, muted, ink = "#14233B", "#C79A43", "#617087", "#182235"
        draw.rectangle((left, 0, image_width + panel_width, px(240)), fill=navy)
        draw.rectangle((left, px(232), image_width + panel_width, px(240)), fill=gold)
        mode = str(state.get("tare_mode") or "").upper()
        draw.text((x, px(48)), f"{mode} TARE CAPTURE", fill="#C9D4E3", font=self._result_font(px(26), True))
        draw.text((x, px(102)), "Packet Summary", fill="white", font=self._fit_text(draw, "Packet Summary", width, px(50), True))

        def card(top: int, height: int, label: str, value: str, color: str = ink, note: str = "") -> int:
            draw.rounded_rectangle((x, top, right, top + height), radius=px(18), fill="white", outline="#DCE3EA", width=px(2))
            draw.rectangle((x, top + px(12), x + px(8), top + height - px(12)), fill=gold)
            draw.text((x + px(27), top + px(24)), label, fill=muted, font=self._result_font(px(23), True))
            draw.text((x + px(27), top + px(72)), value, fill=color,
                      font=self._fit_text(draw, value, width - px(55), px(48), True))
            if note:
                draw.text((x + px(27), top + px(140)), note, fill="#167D5A",
                          font=self._result_font(px(23)))
            return top + height + px(22)

        top = px(290)
        number = str(packet.get("packet_number") or packet.get("barcode") or "Unavailable")
        code_label = "QR code" if packet.get("model") == FED_BANK_PACKET_MODEL else "Barcode"
        note = {
            "MATCH": f"{code_label} and printed ID match",
            "BARCODE_ONLY": f"{code_label} only",
            "OCR_ONLY": "Printed ID only",
        }.get(packet.get("status"), "")
        top = card(top, px(190) if note else px(164), "PACKET NO.", number, note=note)
        weight_text = format_captured_weight(state)
        top = card(top, px(164), "TARE WEIGHT", weight_text)
        try:
            captured = datetime.fromisoformat(str(state.get("captured_at")))
            date_text, time_text = captured.strftime("%d-%m-%Y"), captured.strftime("%I:%M:%S %p")
        except ValueError:
            date_text, time_text = "Unavailable", "Unavailable"
        top = card(top, px(164), "CAPTURE DATE", date_text)
        card(top, px(164), "CAPTURE TIME", time_text)
        return output

    def generate_result_image(self, state: dict[str, Any], *,
                              group: GroupPhotoSummary | None = None) -> io.BytesIO:
        """Compose the untouched capture and its summary into one PNG image."""
        buffer = io.BytesIO()
        self._result_image(state, group=group).save(buffer, format="PNG", optimize=True, compress_level=9)
        buffer.seek(0)
        return buffer

    def _result_image(self, state: dict[str, Any], *,
                      group: GroupPhotoSummary | None = None) -> PillowImage.Image:
        original_path = Path(str((state.get("paths") or {}).get("original") or ""))
        if not original_path.is_file():
            raise FileNotFoundError("The original captured image is unavailable")

        with PillowImage.open(original_path) as source:
            capture = ImageOps.exif_transpose(source).convert("RGB")

        image_width, image_height = capture.size
        panel_width = max(480, min(780, round(image_width * 0.54)))
        navy = "#14233B"
        navy_soft = "#203653"
        gold = "#C79A43"
        ink = "#182235"
        muted = "#617087"
        paper = "#F3F6F9"
        card = "#FFFFFF"
        line_color = "#DCE3EA"
        output = PillowImage.new("RGB", (image_width + panel_width, image_height), paper)
        output.paste(capture, (0, 0))
        draw = ImageDraw.Draw(output)
        scale = min(panel_width / 580, image_height / 1920)

        def px(value: float) -> int:
            return max(1, round(value * scale))

        panel_left = image_width
        panel_right = image_width + panel_width
        header_height = px(250)
        draw.rectangle((panel_left, 0, panel_right, header_height), fill=navy)
        draw.rectangle((panel_left, header_height - px(8), panel_right, header_height), fill=gold)

        result = state.get("result") or {}
        classification = state.get("classification") or {}
        items = result.get("items") or []
        detected_count = int(result.get("count") or classification.get("count") or len(items) or 1)
        count = capture_piece_count(state) or detected_count
        labels = [str(item.get("label") or "-") for item in items]
        if not labels:
            labels = list(classification.get("confirmed_labels") or classification.get("labels") or [])
        if not labels:
            labels = [str(classification.get("confirmed_label") or classification.get("predicted_label") or "-")]

        if group is not None:
            count = group.count if group.count is not None else "—"
            labels = list(group.labels)

        # Recreate the confirmed per-jewel boxes on the untouched capture. The
        # detector coordinates are relative to the processing ROI, so translate
        # each one back into the full camera frame before drawing it.
        processing_roi = (state.get("rois") or {}).get("processing") or {}
        offset_x = int(processing_roi.get("x", 0))
        offset_y = int(processing_roi.get("y", 0))
        box_scale = max(0.7, min(image_width, image_height) / 900)
        box_width = max(2, round(2 * box_scale))
        box_color = "#62BFAE"
        tag_color = "#14233B"
        tag_accent = "#C79A43"
        tag_padding_x = max(14, round(18 * box_scale))
        tag_padding_y = max(8, round(10 * box_scale))
        if group is not None:
            for bounds in group.outlines(state, capture):
                draw.rectangle(bounds, outline="#13877B", width=max(2, round(2 * box_scale)))
        for position, item in enumerate((classification.get("items") or []) if group is None else [], start=1):
            bbox = item.get("bbox") or {}
            x1 = max(0, int(bbox.get("x", 0)) + offset_x)
            y1 = max(0, int(bbox.get("y", 0)) + offset_y)
            x2 = min(image_width - 1, x1 + int(bbox.get("w", 0)))
            y2 = min(image_height - 1, y1 + int(bbox.get("h", 0)))
            if x2 <= x1 or y2 <= y1:
                continue
            draw.rectangle((x1, y1, x2, y2), outline=box_color, width=box_width)
            item_index = int(item.get("index") or position)
            tag_text = f"J{item_index}"
            if item.get("recognized_object"):
                tag_text += " " + str(item.get("confirmed_label") or item.get("predicted_label"))
                for contour in item["recognized_object"].get("mask_contours", []):
                    points = [tuple(point) for point in contour]
                    if len(points) > 1:
                        draw.line(points + points[:1], fill=box_color, width=box_width)
            tag_font = self._fit_text(
                draw,
                tag_text,
                max(60, min(x2 - x1, image_width - x1) - (tag_padding_x * 2)),
                max(22, round(27 * box_scale)),
                bold=True,
            )
            text_box = draw.textbbox((0, 0), tag_text, font=tag_font)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
            tag_height = text_height + (tag_padding_y * 2)
            tag_width = min(image_width - x1, text_width + (tag_padding_x * 2) + box_width)
            tag_top = max(0, y1 - tag_height)
            if tag_top == y1:
                tag_top = y1
            draw.rectangle((x1, tag_top, x1 + tag_width, tag_top + tag_height), fill=tag_color)
            draw.rectangle((x1, tag_top, x1 + box_width + 3, tag_top + tag_height), fill=tag_accent)
            draw.text(
                (x1 + tag_padding_x + box_width, tag_top + tag_padding_y - text_box[1]),
                tag_text,
                fill="white",
                font=tag_font,
            )

        captured_at = str(state.get("captured_at") or "")
        try:
            captured = datetime.fromisoformat(captured_at)
            date_text = captured.strftime("%d-%m-%Y")
            time_text = captured.strftime("%I:%M:%S %p")
        except ValueError:
            date_text, time_text = captured_at or "-", "-"
        weight_text = format_captured_weight(state)

        padding = max(px(44), round(panel_width * 0.07))
        x = panel_left + padding
        available_width = panel_width - (padding * 2)
        eyebrow_font = self._result_font(px(25), bold=True)
        section_font = self._result_font(px(24), bold=True)
        label_font = self._result_font(px(22), bold=True)

        draw.text((x, px(54)), "JEWELLERY CAPTURE", fill="#C9D4E3", font=eyebrow_font)
        title = "Group Capture Summary" if group is not None else "Capture Summary"
        title_font = self._fit_text(draw, title, available_width, px(48), bold=True)
        draw.text((x, px(100)), title, fill="white", font=title_font)

        content_top = header_height + px(46)
        gap = px(22)
        stat_height = px(235)
        count_width = round(available_width * 0.34)
        weight_left = x + count_width + gap
        weight_width = available_width - count_width - gap

        draw.rounded_rectangle(
            (x, content_top, x + count_width, content_top + stat_height),
            radius=px(20), fill=navy_soft,
        )
        count_label_font = self._fit_text(draw, "JEWEL COUNT", count_width - px(34), px(22), bold=True)
        draw.text((x + px(17), content_top + px(29)), "JEWEL COUNT", fill="#C9D4E3", font=count_label_font)
        count_font = self._fit_text(draw, str(count), count_width - px(48), px(86), bold=True)
        draw.text((x + px(24), content_top + px(89)), str(count), fill="white", font=count_font)

        draw.rounded_rectangle(
            (weight_left, content_top, weight_left + weight_width, content_top + stat_height),
            radius=px(20), fill=card, outline=line_color, width=px(2),
        )
        draw.rectangle(
            (weight_left, content_top, weight_left + px(9), content_top + stat_height),
            fill=gold,
        )
        weight_label = "COMBINED WEIGHT" if group is not None else "CAPTURED WEIGHT"
        weight_label_font = self._fit_text(draw, weight_label, weight_width - px(60), px(22), bold=True)
        draw.text((weight_left + px(30), content_top + px(29)), weight_label, fill=muted, font=weight_label_font)
        fitted_weight = self._fit_text(draw, weight_text, weight_width - px(60), px(66), bold=True)
        draw.text((weight_left + px(30), content_top + px(91)), weight_text, fill=ink, font=fitted_weight)

        meta_top = content_top + stat_height + gap
        meta_height = px(205)
        draw.rounded_rectangle(
            (x, meta_top, x + available_width, meta_top + meta_height),
            radius=px(20), fill=card, outline=line_color, width=px(2),
        )
        meta_mid = x + available_width // 2
        draw.line((meta_mid, meta_top + px(26), meta_mid, meta_top + meta_height - px(26)), fill=line_color, width=px(2))
        draw.text((x + px(28), meta_top + px(28)), "CAPTURE DATE", fill=muted, font=label_font)
        date_font = self._fit_text(draw, date_text, available_width // 2 - px(56), px(32), bold=True)
        draw.text((x + px(28), meta_top + px(91)), date_text, fill=ink, font=date_font)
        draw.text((meta_mid + px(28), meta_top + px(28)), "CAPTURE TIME", fill=muted, font=label_font)
        time_font = self._fit_text(draw, time_text, available_width // 2 - px(56), px(32), bold=True)
        draw.text((meta_mid + px(28), meta_top + px(91)), time_text, fill=ink, font=time_font)

        weights_top = meta_top + meta_height + px(24)
        stone_analysis_applies = any(
            (item.get("route") or {}).get("stones") or item.get("stones")
            for item in (items or [result])
        )
        rows = weight_rows(weight_summary(state)) if group is None and count == detected_count == 1 and stone_analysis_applies and stone_estimation_enabled(state) else []
        row_height = px(62)
        column_offsets = [0, int(available_width * 0.40), int(available_width * 0.66), available_width]
        for row_index, row in enumerate(rows):
            top = weights_top + row_index * row_height
            for column, value in enumerate(row):
                left, right = x + column_offsets[column], x + column_offsets[column + 1]
                draw.rectangle((left, top, right, top + row_height),
                               fill=navy if row_index == 0 else card, outline=line_color)
                font = self._fit_text(draw, value, right - left - px(16), px(22), bold=row_index == 0)
                draw.text((left + px(8), top + px(16)), value,
                          fill="white" if row_index == 0 else ink, font=font)
        types_top = weights_top + len(rows) * row_height + px(30)
        if labels:
            section_title = "SESSION JEWELS" if group is not None else "JEWELLERY DETAILS"
            draw.text((x, types_top), section_title, fill=navy, font=section_font)
            draw.rectangle((x, types_top + px(45), x + px(72), types_top + px(51)), fill=gold)
        item_top = types_top + px(82)
        item_gap = px(14)
        # Fit all jewellery rows into the photograph height where possible.
        # Keep a readable minimum row height and extend the canvas for larger
        # captures, instead of dropping jewels when they reach the footer.
        footer_height = px(325) if self.client_logo.is_file() else padding
        available_height = image_height - item_top - footer_height
        item_height = max(px(76), min(px(104),
            (available_height - (len(labels) - 1) * item_gap) // max(1, len(labels))))
        details_bottom = item_top + len(labels) * item_height + max(0, len(labels) - 1) * item_gap
        output_height = max(image_height, details_bottom + footer_height)
        if output_height > image_height:
            expanded = PillowImage.new("RGB", (image_width + panel_width, output_height), paper)
            expanded.paste(output, (0, 0))
            output = expanded
            draw = ImageDraw.Draw(output)
        for index, label in enumerate(labels, start=1):
            top = item_top + (index - 1) * (item_height + item_gap)
            draw.rounded_rectangle(
                (x, top, x + available_width, top + item_height),
                radius=px(16), fill=card, outline=line_color, width=px(2),
            )
            badge_size = px(58)
            badge_x = x + px(22)
            badge_y = top + (item_height - badge_size) // 2
            draw.rounded_rectangle(
                (badge_x, badge_y, badge_x + badge_size, badge_y + badge_size),
                radius=px(14), fill=navy,
            )
            jewel_reference = f"J{index}"
            number_font = self._fit_text(draw, jewel_reference, badge_size - px(10), px(25), bold=True)
            number_box = draw.textbbox((0, 0), jewel_reference, font=number_font)
            draw.text(
                (badge_x + (badge_size - (number_box[2] - number_box[0])) // 2, badge_y + px(10)),
                jewel_reference, fill="white", font=number_font,
            )
            type_font = self._fit_text(draw, label, available_width - px(125), px(34), bold=True)
            beads_item = (items[index - 1].get("beads") or {}) if group is None and index <= len(items) else {}
            gold_review = group is None and label_key(label) in {"coin", "bar"}
            text_y = top + (item_height - type_font.size) // 2 - px(4) - (px(16) if beads_item or gold_review else 0)
            draw.text((badge_x + badge_size + px(22), text_y), label, fill=ink, font=type_font)
            if gold_review:
                note = "Verify gold content / purity"
                draw.text((badge_x + badge_size + px(22), top + item_height - px(35)), note,
                          fill="#9A6816", font=self._fit_text(draw, note, available_width - px(125), px(21)))
            if beads_item:
                bead_count = beads_item.get("count", len(beads_item.get("detections") or []))
                draw.text((badge_x + badge_size + px(22), top + item_height - px(39)), f"Bead count: {bead_count}",
                          fill=muted, font=self._result_font(px(22)))

        if self.client_logo.is_file():
            with PillowImage.open(self.client_logo) as logo_source:
                logo = ImageOps.exif_transpose(logo_source).convert("RGB")
                logo.thumbnail((available_width, px(150)), PillowImage.Resampling.LANCZOS)
                logo_x = image_width + (panel_width - logo.width) // 2
                logo_y = output_height - px(67) - logo.height
                divider_y = output_height - px(250)
                draw.line((x, divider_y, x + available_width, divider_y), fill=line_color, width=px(2))
                output.paste(logo, (logo_x, logo_y))

        return output

    @staticmethod
    def _image(path: str | Path | None, width: float = 165 * mm, height: float = 105 * mm):
        if not path or not Path(path).is_file():
            return None
        image = Image(str(path))
        image._restrictSize(width, height)
        image.hAlign = "CENTER"
        return image

    def company_report_logo(self, width: float, height: float) -> Image | None:
        if not self.company_logo.is_file():
            return None

        with PillowImage.open(self.company_logo) as source:
            logo = ImageOps.exif_transpose(source).convert("RGBA")
        white_background = PillowImage.new("RGB", logo.size, "white")
        white_background.paste(logo, mask=logo.getchannel("A"))

        buffer = io.BytesIO()
        white_background.save(buffer, format="PNG")
        buffer.seek(0)
        image = Image(buffer)
        image._restrictSize(width, height)
        image.hAlign = "CENTER"
        return image

    def generate_tare_pdf(self, state: dict[str, Any], *, video_url=None) -> io.BytesIO:
        buffer = io.BytesIO()
        styles = getSampleStyleSheet()
        packet = (state.get("result") or {}).get("packet") or {}
        mode = (state.get("tare_mode") or "Packet").title()
        details = [
            ("Captured", format_report_timestamp(state.get("captured_at"))),
            ("Packet number", packet.get("packet_number") or "Unavailable"),
            ("Verification", state.get("loan_verification") or packet.get("message") or "Unavailable"),
            ("Tare weight", format_captured_weight(state)),
        ]
        rows = [[Paragraph(escape(label), styles["BodyText"]), Paragraph(escape(value), styles["BodyText"])]
                for label, value in details]
        story = [Paragraph(f"{escape(mode)} Tare Report", styles["Title"]), Table(rows, colWidths=[40 * mm, 110 * mm])]
        evidence = self._image((state.get("paths") or {}).get("evidence"), 158 * mm, 125 * mm)
        if evidence:
            story.extend([Spacer(1, 5 * mm), evidence])
        story.extend(self.session_evidence(state, styles["Heading2"], styles["BodyText"], video_url=video_url))
        SimpleDocTemplate(buffer, pagesize=A4, title=f"{mode} Tare Report").build(story)
        buffer.seek(0)
        return buffer

    def session_evidence(self, state, heading, body, *, video_url=None, video_reference=None):
        story = []
        is_tare = state.get("capture_type") == "tare"
        placement = state.get("pre_placement_check") or state.get("placement_check")
        detections = state.get("live_detections")
        if placement and "weight_g" in placement:
            clear = placement.get("testbed_clear")
            if is_tare:
                image_note = "The session-start image was saved before the packet capture."
            elif clear is True:
                image_note = "At session start, the pre-placement image showed an empty testbed."
            elif clear is False:
                objects = placement.get("detected_objects") or []
                if objects:
                    image_note = f"At session start, the pre-placement image indicated material on the testbed ({escape(', '.join(objects))})."
                else:
                    image_note = "The session-start image was flagged for possible material on the testbed. Object type unverified."
            else:
                image_note = "The testbed condition at session start could not be verified from a pre-placement image."
            grams = placement["weight_g"]
            if grams is None:
                scale_note = "A fresh scale reading was unavailable at session start."
            elif placement.get("zero_at_start"):
                scale_note = "The scale read 0.000 g at session start."
            else:
                scale_note = f"The scale read {grams:.3f} g at session start."
            if placement.get("tare_verified"):
                scale_note += " The scale reported a stable net (tared) weight at capture."
            elif grams is not None and grams != 0 and placement.get("zero_reading_before_capture"):
                scale_note += " The scale subsequently read 0.000 g before capture. The scale protocol does not identify the ZERO/TARE key."
            elif grams is not None and grams != 0:
                scale_note += " No zero or tare was verified before capture."
            story.extend([Paragraph("Pre-placement check", heading), Paragraph(f"<b>{image_note}</b>", body),
                          Paragraph(scale_note, body)])
        elif detections:
            story.extend([Paragraph("Pre-placement check", heading),
                          Paragraph("The testbed condition at session start could not be verified from a pre-placement image.", body)])

        if detections:
            hands = int(detections.get("hands") or 0)
            seconds = float(detections.get("hand_testbed_seconds") or 0)
            foreign = int(detections.get("foreign_objects") or 0)
            verified = detections.get("foreign_confirmation_seconds") and detections.get("foreign_check_available")
            hand_note = ("Hand tracking was unavailable." if detections.get("hand_tracking") != "ready"
                         else f"Hand entries: {hands}.")
            object_note = (f"Foreign objects confirmed: {foreign}."
                           if verified else "Video verification was unavailable.")
            story.extend([Paragraph("Session verification", heading),
                          Paragraph(hand_note if is_tare else f"{hand_note} {object_note}", body)])
            if not is_tare and verified and foreign:
                story.append(Paragraph("A foreign object remained visible after the hand left. Review the capture video.", body))
            if hands >= 2:
                story.append(Paragraph("Hands entered the testbed area multiple times.", body))
            elif seconds >= 3:
                story.append(Paragraph(f"A hand remained over the testbed for {seconds:.1f} seconds.", body))
            if not video_url and not video_reference:
                story.append(Paragraph("No video was recorded for this capture.", body))
        if video_url:
            story.append(Paragraph(
                f'<link href={quoteattr(video_url)} color="#1459A5"><u>Watch the capture video</u></link>',
                body,
            ))

        if video_reference:
            story.append(Paragraph(escape(video_reference), body))
        before = self._image((state.get("paths") or {}).get("before_placement"), 115 * mm, 80 * mm)
        if before:
            story.append(before)
        return story

    def generate(self, state: dict[str, Any], *, group: GroupPhotoSummary | None = None,
                 video_url: str | None = None) -> io.BytesIO:
        if state.get("capture_type") == "tare":
            return self.generate_tare_pdf(state, video_url=video_url)
        buffer = io.BytesIO()
        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=16 * mm,
            leftMargin=16 * mm,
            topMargin=14 * mm,
            bottomMargin=14 * mm,
            title="Jewellery Capture Report",
            pageCompression=1,
        )
        styles = getSampleStyleSheet()
        title = ParagraphStyle(
            "TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#172033"),
            fontSize=18,
            spaceAfter=8,
        )
        heading = ParagraphStyle(
            "Section",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#9A6816"),
            fontSize=12,
            spaceBefore=7,
            spaceAfter=5,
        )
        body = styles["BodyText"]
        body.leading = 16
        story: list[Any] = []
        logo_cells = [
            self.company_report_logo(42 * mm, 16 * mm) or "",
            self._image(self.client_logo, 42 * mm, 16 * mm) or "",
        ]
        logo_table = Table([logo_cells], colWidths=[84 * mm, 84 * mm])
        logo_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (0, 0), "LEFT"),
            ("ALIGN", (1, 0), (1, 0), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.extend([logo_table, Spacer(1, 4 * mm), Paragraph("Jewellery Capture Report", title)])

        classification = state.get("classification") or {}
        label = classification.get("confirmed_label") or classification.get("predicted_label") or "-"
        details = [
            ["Captured on", format_report_timestamp(state.get("captured_at"))],
            ["Jewel count", str(group.count or "Unavailable") if group is not None else str(capture_piece_count(state) or 1)],
            ["Jewel types", str(label)],
            ["Combined weight" if group is not None else "Weight",
             format_captured_weight(state)],
        ]
        if group is not None or state.get("photo_only"):
            details = [row for row in details if row[0] != "Jewel types"]
        table = Table(details, colWidths=[45 * mm, 120 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F6EBD5")),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#6F4B12")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C7A7")),
            ("PADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([Paragraph("Capture details", heading), table])
        for item in classification.get("items") or []:
            if item.get("gold_warning"):
                story.append(Paragraph(escape(f"J{item['index']}: {item['gold_warning']}"), body))

        result = state.get("result") or {}
        if state.get("piece_count", 1) == 1 and stone_estimation_enabled(state) and int(result.get("count") or len(result.get("items") or [])) == 1 and any(
            (item.get("route") or {}).get("stones") or item.get("stones")
            for item in (result.get("items") or [result])
        ):
            weights = weight_summary(state)
            weights_table = Table(weight_rows(weights), colWidths=[60 * mm, 45 * mm, 60 * mm])
            weights_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F6EBD5")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C7A7")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]))
            story.extend([Paragraph("Jewellery weights (grams)", heading), weights_table,
                          Paragraph(weights["note"], body)])

        result_capture = Image(self.generate_result_image(state, group=group))
        result_capture._restrictSize(177 * mm, 140 * mm)
        result_capture.hAlign = "CENTER"
        if result_capture:
            story.extend([
                Spacer(1, 5 * mm),
                Paragraph("Captured image and details", heading),
                result_capture,
            ])

        result = state.get("result") or {}
        result_items = result.get("items") or []
        if result_items:
            summary_rows = [["Jewel", "Type", "Analysis status"]]
            for item in result_items:
                status = str(item.get("status") or "complete").title()
                if item.get("errors"):
                    status += f" ({len(item['errors'])} warning(s))"
                summary_rows.append([
                    str(item.get("index") or "-"),
                    str(item.get("label") or "-"),
                    status,
                ])
            summary = Table(summary_rows, colWidths=[25 * mm, 78 * mm, 62 * mm])
            summary.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F6EBD5")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C7A7")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([Paragraph("Detected jewels", heading), summary])

            for item in result_items:
                story.append(Paragraph(
                    f"Jewel {int(item.get('index') or 0)}: {item.get('label') or '-'}",
                    heading,
                ))
                dimensions_item = item.get("dimensions") or {}
                if dimensions_item:
                    rows = []
                    for label_text, key in (
                        ("Outer diameter", "outer_diameter_mm"),
                        ("Inner diameter", "inner_diameter_mm"),
                        ("Thickness", "thickness_mm"),
                    ):
                        value = dimensions_item.get(key)
                        rows.append([label_text, f"{float(value):.2f} mm" if value is not None else "Unavailable"])
                    if label_key(str(item.get("label") or "")) == "bangle":
                        size = size_for_dimensions(dimensions_item)
                        rows.append(["Standard bangle size", size["display"]])
                        if size["fit"]:
                            rows.append(["Common fit", size["fit"]])
                            rows.append(["Size basis", f"Nearest listed inner diameter ({size['reference_diameter_mm']:g} mm)"])
                    if label_key(str(item.get("label") or "")) in {"finger ring", "ring"}:
                        rows.extend([[Paragraph(escape(cell), body) for cell in row]
                                     for row in ring_size_rows(dimensions_item)])
                    story.append(Table(rows, colWidths=[60 * mm, 105 * mm]))
                beads_item = item.get("beads") or {}
                if beads_item:
                    bead_count = beads_item.get("count", len(beads_item.get("detections") or []))
                    story.append(Paragraph(f"Bead count: {bead_count}", body))
                    story.append(
                        Paragraph(
                            "Beads detected"
                            if beads_item.get("beads_detected")
                            else "Beads not detected",
                            body,
                        )
                    )
                    if beads_item.get("summary"):
                        story.append(Paragraph(str(beads_item["summary"]), body))
                stones_item = item.get("stones") or {}
                if stones_item.get("thread"):
                    story.append(Paragraph(stones_item["thread"]["status"], body))
                if stones_item:
                    if stones_item.get("summary"):
                        story.append(Paragraph(escape(stones_item["summary"]), body))
                        if stone_estimation_enabled(state):
                            story.append(Paragraph(escape(stones_item.get("color_note", "")), body))
                    else:
                        story.append(Paragraph(str(stones_item.get("risk_status") or "No stones"), body))
                    if stone_estimation_enabled(state) and len(result_items) == 1 and stones_item.get("estimated_weight_g") is not None:
                        weights = weight_summary(state)
                        story.append(Paragraph(
                            f"Estimated stone weight: {weights['stone_g']:.2f} g; "
                            f"range: {weights['stone_min_g']:.2f} - {weights['stone_max_g']:.2f} g",
                            body,
                        ))
                for warning in item.get("errors") or []:
                    story.append(Paragraph(
                        f"Warning ({warning.get('stage', 'analysis')}): {warning.get('message', '')}",
                        body,
                    ))
                for analysis_name, item_path in (
                    ("Dimension analysis", dimensions_item.get("image")),
                    ("Bead analysis", beads_item.get("image")),
                    ("Stone analysis", stones_item.get("image")),
                ):
                    image = self._image(item_path, 177 * mm, 215 * mm)
                    if image:
                        story.extend([
                            PageBreak(),
                            Paragraph(
                                f"Jewel {int(item.get('index') or 0)} — {analysis_name}",
                                heading,
                            ),
                            Spacer(1, 3 * mm),
                            image,
                        ])

        dimensions = (result.get("dimensions") or {}) if not result_items else {}
        if dimensions:
            rows = []
            for label_text, key in (
                ("Outer diameter", "outer_diameter_mm"),
                ("Inner diameter", "inner_diameter_mm"),
                ("Thickness", "thickness_mm"),
            ):
                value = dimensions.get(key)
                rows.append([label_text, f"{float(value):.2f} mm" if value is not None else "Unavailable"])
            if label_key(str((state.get("classification") or {}).get("confirmed_label") or "")) == "bangle":
                size = size_for_dimensions(dimensions)
                rows.append(["Standard bangle size", size["display"]])
                if size["fit"]:
                    rows.append(["Common fit", size["fit"]])
                    rows.append(["Size basis", f"Nearest listed inner diameter ({size['reference_diameter_mm']:g} mm)"])
            if label_key(str((state.get("classification") or {}).get("confirmed_label") or "")) in {"finger ring", "ring"}:
                rows.extend([[Paragraph(escape(cell), body) for cell in row]
                             for row in ring_size_rows(dimensions)])
            story.extend([Paragraph("Size details", heading), Table(rows, colWidths=[60 * mm, 105 * mm])])

        beads = (result.get("beads") or {}) if not result_items else {}
        if beads:
            story.append(Paragraph(f"Bead count: {beads.get('count', len(beads.get('detections') or []))}", body))
            story.extend([
                Paragraph("Bead analysis", heading),
                Paragraph(
                    "Beads detected"
                    if beads.get("beads_detected")
                    else "Beads not detected",
                    body,
                ),
            ])
            if beads.get("summary"):
                story.append(Paragraph(str(beads["summary"]), body))

        stones = (result.get("stones") or {}) if not result_items else {}
        if stones:
            stone_lines = [escape(stones["summary"])] if stones.get("summary") else [str(stones.get("risk_status") or "No stones")]
            if stones.get("summary") and stone_estimation_enabled(state):
                stone_lines.append(escape(stones.get("color_note", "")))
            story.extend([Paragraph("Stone details", heading), Paragraph("<br/>".join(stone_lines), body)])

        result_images = [
            ("Dimension analysis", dimensions.get("image")),
            ("Bead analysis", beads.get("image")),
            ("Stone analysis", stones.get("image")),
        ]
        for analysis_name, path in result_images:
            image = self._image(path, 177 * mm, 215 * mm)
            if image:
                story.extend([
                    PageBreak(),
                    Paragraph(analysis_name, heading),
                    Spacer(1, 3 * mm),
                    image,
                ])

        story.extend(self.session_evidence(state, heading, body, video_url=video_url))
        document.build(story)
        buffer.seek(0)
        return buffer
