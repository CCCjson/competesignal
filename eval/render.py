"""Rendered benchmark: known quotes drawn as images, with the truth of what was drawn."""

import hashlib
import io
import json
import logging
import random
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
from PIL import Image as PillowImage
from PIL import ImageDraw, ImageFont

from competesignal.config import Config
from competesignal.ingest import DataError, image_media_type
from competesignal.llm import Image
from competesignal.llm.store import canonical_json, write_atomic
from competesignal.normalise import standardise_name
from competesignal.resolve import CURRENCY_COUNTRY, parse_date
from competesignal.schema import DocumentObject, OfferRow

log = logging.getLogger(__name__)

# Quotes are dealt to variants in this order, smallest market first, so the Chinese form
# always gets a Hong Kong quote and every market appears in at least three variants.
VARIANTS = ("chinese_form", "handwriting", "email", "printed")
COMPARISON = "comparison"
CLEAN = "none"
ROTATION_NOISE = "rotation_noise"
JPEG = "jpeg_q20"
DEGRADED_SUBSET = 8
ROTATION_DEGREES = 5
NOISE_SIGMA = 12
JPEG_QUALITY = 20

CHINESE_INDUSTRY = {
    "Construction": "承辦住宅及商業樓宇建築工程",
    "Financial Services": "提供財務顧問及理財服務",
    "Food & Beverage Service": "經營連鎖餐廳業務",
    "Food Manufacturing": "生產及包裝食品供零售商銷售",
    "Healthcare Services": "經營診所及醫療服務",
    "IT & Software Services": "提供軟件開發及資訊科技服務",
    "Logistics & Transport": "經營物流及貨物運輸業務",
    "Retail Trade": "經營連鎖零售商店",
}
# Invented. Two Chinese forms print no English insurer name, as some supplied images do.
CHINESE_INSURERS = ("金獅保險有限公司", "藍鯨保險有限公司")
# Raise this when the drawing changes, so that stored images are not mistaken for current ones.
DRAWING_VERSION = 2
BROKERS = ("ABC Brokers", "Keystone Risk Partners", "Trident Broking")

# Column name and left edge, measured on the supplied comparison sheets.
COLUMNS = (
    ("Quote Ref", 0),
    ("Insured", 110),
    ("Insurer", 330),
    ("Country", 520),
    ("Industry", 600),
    ("Product", 940),
    ("Currency", 1100),
    ("Annual Premium", 1190),
    ("Limit", 1320),
    ("Deductible", 1440),
    ("Broker", 1550),
    ("Effective Date", 1720),
    ("Remarks", 1840),
)
STRIP_WIDTH = 1980
PAGE_WIDTH = 1000


@dataclass(frozen=True)
class RenderedImage:
    """One benchmark image.

    source_ids are the documents behind it. On a comparison sheet they follow row order.
    """

    id: str
    source_ids: tuple[str, ...]
    variant: str
    degradation: str
    content: Image
    truth: DocumentObject


def render_benchmark(config: Config, truth: Mapping[str, DocumentObject]) -> list[RenderedImage]:
    """Return the benchmark, drawing it only if it is not stored yet.

    Fonts differ between machines. Cached model answers depend on the exact image bytes,
    so a stored benchmark is always used as it is.
    """
    quotes = {
        doc_id: document.rows[0]
        for doc_id, document in sorted(truth.items())
        if document.visible_refs == ["row_1"]
    }
    folder = config.paths.outputs / "eval" / "rendered"
    fingerprint = hashlib.sha256(
        canonical_json(
            [
                DRAWING_VERSION,
                config.seed,
                {doc_id: row.model_dump() for doc_id, row in quotes.items()},
            ]
        ).encode()
    ).hexdigest()
    if (folder / "truth.json").exists():
        return _load(folder, fingerprint)
    clean = _draw_quotes(config, quotes) + _draw_comparisons(config, quotes)
    images = clean + _degrade(clean, config.seed)
    _store(folder, fingerprint, images)
    return images


def _load(folder: Path, fingerprint: str) -> list[RenderedImage]:
    stored = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    if stored["source_fingerprint"] != fingerprint:
        raise DataError(
            f"The images in {folder} were drawn from other source values or another seed. "
            "Delete the folder to redraw them. Cached answers for the old images are then unused."
        )
    images = []
    for entry in stored["images"]:
        data = (folder / entry["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise DataError(f"Rendered image {entry['file']} is not the one that was stored")
        images.append(
            RenderedImage(
                entry["id"],
                tuple(entry["source_ids"]),
                entry["variant"],
                entry["degradation"],
                Image(data, image_media_type(data)),
                DocumentObject.model_validate(entry["truth"]),
            )
        )
    return images


def _store(folder: Path, fingerprint: str, images: list[RenderedImage]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for image in images:
        suffix = ".jpg" if image.content.media_type == "image/jpeg" else ".png"
        (folder / f"{image.id}{suffix}").write_bytes(image.content.data)
        entries.append(
            {
                "id": image.id,
                "file": f"{image.id}{suffix}",
                "sha256": hashlib.sha256(image.content.data).hexdigest(),
                "source_ids": image.source_ids,
                "variant": image.variant,
                "degradation": image.degradation,
                "truth": image.truth.model_dump(),
            }
        )
    # Written last: its presence means that every image is in place.
    write_atomic(
        folder / "truth.json",
        json.dumps(
            {"source_fingerprint": fingerprint, "images": entries}, ensure_ascii=False, indent=1
        )
        + "\n",
    )


def layout_of(row: OfferRow) -> str:
    """Choose the supplied layout that prints this quote's date and country as it has them."""
    if row.country_printed is None:
        return "malay"
    if "/" in row.date_raw:
        return "terse"
    return "prose" if "-" in row.date_raw else "labelled"


def _market(row: OfferRow) -> str:
    return CURRENCY_COUNTRY[row.currency]


def assign_variants(quotes: Mapping[str, OfferRow], seed: int) -> dict[str, str]:
    """Deal one variant to each quote, keeping every layout visible.

    The Chinese form replaces a quote's own layout. Of 50 seeded deals, take the first
    one that hides the fewest layouts.
    """
    by_market = defaultdict(list)
    for doc_id, row in quotes.items():
        by_market[_market(row)].append(doc_id)
    markets = sorted(by_market, key=lambda market: (len(by_market[market]), market != "HK", market))
    rng = random.Random(f"{seed}|variants")

    def deal() -> dict[str, str]:
        order = [
            doc_id
            for market in markets
            for doc_id in rng.sample(by_market[market], len(by_market[market]))
        ]
        return {doc_id: VARIANTS[i % len(VARIANTS)] for i, doc_id in enumerate(order)}

    def layouts_shown(deal: dict[str, str]) -> int:
        return len({layout_of(quotes[d]) for d, variant in deal.items() if variant != VARIANTS[0]})

    return max([deal() for _ in range(50)], key=layouts_shown)


def _money(row: OfferRow, name: str, space: str = " ") -> str:
    return f"{row.currency}{space}{getattr(row, name):,.0f}"


def _industry(row: OfferRow) -> str:
    code = f" ({row.industry_code_printed})" if row.industry_code_printed else ""
    return f"{row.raw_industry_text}{code}"


def quote_lines(
    row: OfferRow, layout: str, chinese_insurer: str | None = None
) -> tuple[list[str], OfferRow]:
    """Return the lines of a single quote and the truth of exactly those lines."""
    drawn = {"insurer_name_en": row.insurer_name_raw, "broker_name": None}
    if layout == "chinese":
        phrase = CHINESE_INDUSTRY[row.industry_label]
        lines = [
            f"保險公司：{chinese_insurer or row.insurer_name_raw}",
            f"受保人：{row.insured_name_raw}",
            f"產品：{row.product_line}",
            f"業務性質：{phrase}",
            *([f"地區：{row.country_printed}"] if row.country_printed else []),
            f"年保費：{_money(row, 'premium')}",
            f"保障限額：{_money(row, 'limit')}",
            f"自負額：{_money(row, 'deductible')}",
            f"生效日期：{row.date_raw}",
        ]
        if chinese_insurer:
            drawn |= {"insurer_name_raw": chinese_insurer, "insurer_name_en": None}
        drawn |= {
            "raw_industry_text": phrase,
            "industry_code_printed": None,
            "date_type": "effective",
        }
    elif layout == "malay":
        label = (
            "Industri / Industry"
            if row.industry_code_printed
            else "Perihal Perniagaan / Nature of Business"
        )
        lines = [
            f"{row.insurer_name_raw} - Sebut Harga Insurans Perniagaan (Commercial Quotation)",
            f"Nama Syarikat Diinsuranskan / Insured Company Name: {row.insured_name_raw}",
            f"Produk / Product: {row.product_line}",
            f"{label}: {_industry(row)}",
            f"Premium Tahunan / Annual Premium: {_money(row, 'premium')}",
            f"Had Perlindungan / Coverage Limit: {_money(row, 'limit')}",
            f"Potongan / Deductible: {_money(row, 'deductible')}",
            f"Tarikh Kuat Kuasa / Effective Date: {row.date_raw}",
        ]
        drawn |= {"date_type": "effective"}
    elif layout == "terse":
        insurer = row.insurer_name_raw.upper()
        lines = [
            insurer,
            f"insured: {row.insured_name_raw}",
            f"product : {row.product_line}",
            f"business: {_industry(row)}  ctry: {row.country_printed}",
            f"premium(annual) ~ {_money(row, 'premium')}  limit {_money(row, 'limit', '')}",
            f"ded. {_money(row, 'deductible')} | eff {row.date_raw}",
        ]
        drawn |= {
            "insurer_name_raw": insurer,
            "insurer_name_en": insurer,
            "date_type": "effective",
        }
    elif layout == "prose":
        lines = [
            "QUOTE SUMMARY",
            f"Underwriter: {row.insurer_name_raw}",
            f"Insured: {row.insured_name_raw}",
            f"Product: {row.product_line} cover for a client based in {row.country_printed} "
            f"({_industry(row)}).",
            f"We are pleased to confirm a premium of {_money(row, 'premium', '')} per annum, "
            f"subject to a limit of {_money(row, 'limit', '')} and an excess of "
            f"{_money(row, 'deductible', '')}. This quote is effective from {row.date_raw}.",
        ]
        drawn |= {"date_type": "effective"}
    else:
        lines = [
            f"{row.insurer_name_raw} - Commercial Insurance Quotation",
            f"Insured: {row.insured_name_raw}",
            f"Line of Business: {row.product_line}",
            f"Nature of Business: {_industry(row)}",
            f"Territory: {row.country_printed}",
            f"Annual Premium: {_money(row, 'premium')}",
            f"Limit of Liability: {_money(row, 'limit')}",
            f"Deductible: {_money(row, 'deductible')}",
            f"Quotation Valid From: {row.date_raw}",
        ]
        drawn |= {"date_type": "valid_from"}
    return lines, row.model_copy(update=drawn)


def _document(rows: list[OfferRow], doc_type: str) -> DocumentObject:
    return DocumentObject(
        doc_type=doc_type,
        total_base_premium=None,
        tax_amount_printed=None,
        previous_policy_number=None,
        visible_refs=[row.source_ref for row in rows],
        rows=rows,
    )


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont | None:
    try:
        return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)
    except OSError:
        return None


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    lines = [""]
    for word in text.split(" "):
        candidate = f"{lines[-1]} {word}" if lines[-1] else word
        if lines[-1] and font.getlength(candidate) > width:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def _png(image: PillowImage.Image) -> Image:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return Image(buffer.getvalue(), "image/png")


def _draw_page(lines: list[str], font: ImageFont.FreeTypeFont, header: list[str]) -> Image:
    margin, step = 45, round(font.size * 1.5)
    wrapped = [part for line in lines for part in _wrap(line, font, PAGE_WIDTH - 2 * margin)]
    top = len(header) * step + margin if header else 0
    page = PillowImage.new("RGB", (PAGE_WIDTH, top + 2 * margin + len(wrapped) * step), "white")
    draw = ImageDraw.Draw(page)
    if header:
        draw.rectangle((0, 0, PAGE_WIDTH, top), fill="#f3f3f3")
        draw.line((0, top, PAGE_WIDTH, top), fill="#c0c0c0", width=2)
        for i, line in enumerate(header):
            draw.text((margin, margin // 2 + i * step), line, font=font, fill="#404040")
    for i, line in enumerate(wrapped):
        draw.text((margin, top + margin + i * step), line, font=font, fill="black")
    return _png(page)


def _draw_quotes(config: Config, quotes: Mapping[str, OfferRow]) -> list[RenderedImage]:
    paths = config.evaluation.fonts
    fonts = {
        "printed": _font(paths.printed, 21),
        "email": _font(paths.printed, 21),
        "handwriting": _font(paths.handwriting, 30),
        "chinese_form": _font(paths.chinese, 25),
    }
    for variant, font in fonts.items():
        if font is None:
            log.warning("Font for the %s variant is missing. The variant is skipped.", variant)
    images = []
    chinese_insurers = iter(CHINESE_INSURERS)
    for doc_id, variant in sorted(assign_variants(quotes, config.seed).items()):
        if (font := fonts[variant]) is None:
            continue
        row = quotes[doc_id]
        if variant == "chinese_form":
            lines, drawn = quote_lines(row, "chinese", next(chinese_insurers, None))
        else:
            lines, drawn = quote_lines(row, layout_of(row))
        header = []
        if variant == "email":
            # Another day than the quote's, so a reader that takes the email date is caught.
            sent = parse_date(row.date_raw) - timedelta(days=3)
            header = [
                "From: quotes@insurer.example",
                "To: intake@ourcompany.example",
                "Subject: Competitor quote for your review",
                f"Date: {sent:%a, %d %b %Y}",
            ]
        images.append(
            RenderedImage(
                f"{variant}_{doc_id}",
                (doc_id,),
                variant,
                CLEAN,
                _draw_page(lines, font, header),
                _document([drawn], "quotation"),
            )
        )
    return images


def _comparison_sources(quotes: Mapping[str, OfferRow], rng: random.Random) -> list[list[str]]:
    """Pick 3 to 5 quotes per market, with a repeated insurer wherever the market has one."""
    tables = []
    for market in sorted({_market(row) for row in quotes.values()}):
        pool = [doc_id for doc_id, row in quotes.items() if _market(row) == market]
        if len(pool) < 3:
            continue
        by_insurer = defaultdict(list)
        for doc_id in pool:
            by_insurer[standardise_name(quotes[doc_id].insurer_name_raw)].append(doc_id)
        repeated = [doc_ids for _, doc_ids in sorted(by_insurer.items()) if len(doc_ids) > 1]
        same = rng.choice(repeated) if repeated else []
        others = [doc_id for doc_id in pool if doc_id not in same]
        chosen = rng.sample(same, min(2, len(same)))
        chosen += rng.sample(others, min(5 - len(chosen), len(others)))
        tables.append(rng.sample(chosen, len(chosen)))
    return tables


def _draw_comparisons(config: Config, quotes: Mapping[str, OfferRow]) -> list[RenderedImage]:
    font = _font(config.evaluation.fonts.printed, 15)
    if font is None:
        log.warning("Font for the comparison variant is missing. The variant is skipped.")
        return []
    rng = random.Random(f"{config.seed}|comparison")
    tables = _comparison_sources(quotes, rng)
    references = iter(rng.sample(range(10_000, 100_000), sum(map(len, tables))))
    images = []
    for number, doc_ids in enumerate(tables, start=1):
        rows = [
            quotes[doc_id].model_copy(
                update={
                    "source_ref": f"RQ-{next(references)}",
                    "insurer_name_en": quotes[doc_id].insurer_name_raw,
                    "country_printed": _market(quotes[doc_id]),
                    "broker_name": rng.choice(BROKERS),
                    "date_raw": parse_date(quotes[doc_id].date_raw).isoformat(),
                    "date_type": "effective",
                }
            )
            for doc_id in doc_ids
        ]
        images.append(
            RenderedImage(
                f"{COMPARISON}_{number}",
                tuple(doc_ids),
                COMPARISON,
                CLEAN,
                _draw_strip(rows, font),
                _document(rows, "broker_comparison"),
            )
        )
    return images


def _draw_strip(rows: list[OfferRow], font: ImageFont.FreeTypeFont) -> Image:
    edges = [left for _, left in COLUMNS] + [STRIP_WIDTH]
    body = []
    for row in rows:
        cells = (
            row.source_ref,
            row.insured_name_raw,
            row.insurer_name_raw,
            row.country_printed,
            _industry(row),
            row.product_line,
            row.currency,
            f"{row.premium:,.0f}",
            f"{row.limit:,.0f}",
            f"{row.deductible:,.0f}",
            row.broker_name,
            row.date_raw,
            "",
        )
        body.append(
            [
                _wrap(cell, font, right - left - 10)
                for cell, left, right in zip(cells, edges[:-1], edges[1:], strict=True)
            ]
        )
    header_height, step = 28, 17
    heights = [max(map(len, cells)) * step + 9 for cells in body]
    strip = PillowImage.new("RGB", (STRIP_WIDTH, header_height + sum(heights)), "white")
    draw = ImageDraw.Draw(strip)
    draw.rectangle((0, 0, STRIP_WIDTH, header_height), fill="#e5e5e5")
    for title, left in COLUMNS:
        draw.text((left + 6, 6), title, font=font, fill="black")
        draw.line((left, 0, left, strip.height), fill="#d0d0d0")
    top = header_height
    for cells, height in zip(body, heights, strict=True):
        for lines, left in zip(cells, edges[:-1], strict=True):
            for i, line in enumerate(lines):
                draw.text((left + 6, top + 4 + i * step), line, font=font, fill="black")
        top += height
    return _png(strip)


def _degrade(clean: list[RenderedImage], seed: int) -> list[RenderedImage]:
    """Degrade a seeded subset spread over the variants, each image in both ways."""
    rng = random.Random(f"{seed}|degraded")
    by_variant = defaultdict(list)
    for image in clean:
        by_variant[image.variant].append(image)
    queues = [rng.sample(images, len(images)) for images in by_variant.values()]
    rng.shuffle(queues)
    subset = []
    while len(subset) < min(DEGRADED_SUBSET, len(clean)):
        subset += [queue.pop() for queue in queues if queue]
    degraded = []
    for image in subset[:DEGRADED_SUBSET]:
        noise_seed = random.Random(f"{seed}|{image.id}").getrandbits(32)
        with PillowImage.open(io.BytesIO(image.content.data)) as source:
            contents = {
                ROTATION_NOISE: _rotate_with_noise(source, noise_seed),
                JPEG: _compress(source),
            }
        degraded += [
            RenderedImage(
                f"{image.id}_{name}", image.source_ids, image.variant, name, content, image.truth
            )
            for name, content in contents.items()
        ]
    return degraded


def _rotate_with_noise(image: PillowImage.Image, seed: int) -> Image:
    rotated = image.rotate(
        ROTATION_DEGREES, PillowImage.Resampling.BICUBIC, expand=True, fillcolor="white"
    )
    pixels = np.asarray(rotated, dtype=float)
    noise = np.random.default_rng(seed).normal(0, NOISE_SIGMA, pixels.shape[:2] + (1,))
    return _png(PillowImage.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8)))


def _compress(image: PillowImage.Image) -> Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=JPEG_QUALITY)
    return Image(buffer.getvalue(), "image/jpeg")
