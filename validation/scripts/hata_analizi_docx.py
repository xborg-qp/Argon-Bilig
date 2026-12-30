"""Hata analizi docx dosyasını analiz sonuçlarıyla doldurur.

- 13 satırlık tablonun ilk 12 satırını `hata_analizi_sonuclari.json` ile doldurur.
- 13. satırı (saglikli_05.jpeg mevcut değil) '—' olarak işaretler ve not ekler.
- Kısa yorumu ve iki örnek görseli belgeye gömer.
"""

import html
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "validation" / "results" / "Argon_Bilig_Hata_Analizi.docx"
BACKUP = ROOT / "archive" / "ai_docs" / "Argon_Bilig_Hata_Analizi_original.docx"
RESULTS = ROOT / "validation" / "results" / "hata_analizi_sonuclari.json"
IMAGES = [
    (ROOT / "validation" / "results" / "Hata_Analizi_Ornek_1.png",
     "Örnek 1 — saglikli_01.jpeg: gölge/kenar lezyon işareti, füzyon P → H"),
    (ROOT / "validation" / "results" / "Hata_Analizi_Ornek_2.png",
     "Örnek 2 — saglikli_10.jpeg: füzyondan önce de yanlış (P), füzyon sonrası H"),
]

CODE = {"healthy": "S", "peacock": "H", "mite": "P"}
RUN = (
    '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" />'
    '<w:color w:val="16334B" /><w:sz w:val="19" /></w:rPr>'
    '<w:t>{text}</w:t></w:r>'
)
RUN_BOLD = (
    '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" />'
    '<w:b /><w:color w:val="006C66" /><w:sz w:val="28" /></w:rPr>'
    '<w:t>{text}</w:t></w:r>'
)
RUN_BODY = (
    '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" />'
    '<w:color w:val="16334B" /><w:sz w:val="21" /></w:rPr>'
    '<w:t>{text}</w:t></w:r>'
)
RUN_CAPTION = (
    '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" />'
    '<w:color w:val="006C66" /><w:sz w:val="19" /></w:rPr>'
    '<w:t>{text}</w:t></w:r>'
)


def para(body: str, run=RUN_BODY, before=0, after=100) -> str:
    return (
        f'<w:p><w:pPr><w:spacing w:before="{before}" w:after="{after}" '
        'w:line="262" w:lineRule="auto" /></w:pPr>'
        + run.format(text=html.escape(body))
        + '</w:p>'
    )


def image_para(rid: str, width_emu: int, height_emu: int, docpr_id: int) -> str:
    return (
        '<w:p><w:pPr><w:jc w:val="center" /><w:spacing w:before="80" w:after="40" /></w:pPr>'
        '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{width_emu}" cy="{height_emu}" />'
        '<wp:effectExtent l="0" t="0" r="0" b="0" />'
        f'<wp:docPr id="{docpr_id}" name="HataOrnegi{docpr_id}" />'
        '<wp:cNvGraphicFramePr />'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:nvPicPr><pic:cNvPr id="0" name="ornek.png" /><pic:cNvPicPr /></pic:nvPicPr>'
        '<pic:blipFill><a:blip r:embed="' + rid + '" /><a:stretch><a:fillRect /></a:stretch></pic:blipFill>'
        '<pic:spPr><a:xfrm><a:off x="0" y="0" />'
        f'<a:ext cx="{width_emu}" cy="{height_emu}" /></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst /></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
    )


def fill_table(xml: str, rows: list[dict]) -> str:
    m = re.search(r'<w:tbl>.*?</w:tbl>', xml, re.S)
    assert m, "Tablo bulunamadı"
    tbl = m.group()
    trs = re.findall(r'<w:tr\b.*?</w:tr>', tbl, re.S)
    assert len(trs) == 14, f"Beklenen 14 satır, bulunan {len(trs)}"

    for row_idx in range(1, 14):
        tcs = re.findall(r'<w:tc>.*?</w:tc>', trs[row_idx], re.S)
        assert len(tcs) == 6
        if row_idx <= len(rows):
            r = rows[row_idx - 1]
            values = [
                str(r["primary_index"]),
                CODE.get(r["primary_pre_type"], "?"),
                CODE.get(r["primary_post_type"], "?"),
                f'{r["primary_lesion_area"]} px / {r["primary_lesion_conf"]:.1f}'.replace(".", ","),
                f'{r["pre_primary_index"]} / {CODE.get(r["pre_primary_type"], "?")}',
            ]
        else:
            values = ["—"] * 5

        new_tcs = []
        for col_idx, tc in enumerate(tcs):
            if col_idx == 0:
                new_tcs.append(tc)
                continue
            value = html.escape(values[col_idx - 1])
            # Boş hücredeki </w:pPr> sonrasına biçimli koşuyu ekle
            assert "</w:pPr></w:p>" in tc, f"Beklenmeyen hücre yapısı: satır {row_idx}, sütun {col_idx}"
            new_tcs.append(tc.replace("</w:pPr></w:p>", f"</w:pPr>{RUN.format(text=value)}</w:p>", 1))
        new_tr = trs[row_idx]
        for old, new in zip(tcs, new_tcs):
            new_tr = new_tr.replace(old, new, 1)
        tbl = tbl.replace(trs[row_idx], new_tr, 1)

    return xml[:m.start()] + tbl + xml[m.end():]


def main():
    if not BACKUP.exists():
        shutil.copy2(SRC, BACKUP)
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    correct = sum(r["current_type"] == "healthy" for r in rows)
    pre_correct = sum(r["pre_primary_type"] == "healthy" for r in rows)
    flips = sum(r["primary_pre_type"] == "mite" and r["primary_post_type"] == "peacock" for r in rows)
    same_leaf = sum(r["primary_index"] == r["pre_primary_index"] for r in rows)
    assert correct == 0 and pre_correct == 0 and flips == len(rows)

    with zipfile.ZipFile(SRC) as zin:
        parts = {name: zin.read(name) for name in zin.namelist()}

    xml = parts["word/document.xml"].decode("utf-8")
    xml = fill_table(xml, rows)

    tbl_end = xml.find("</w:tbl>") + len("</w:tbl>")
    note = para(
        "Not: validation/images/ klasöründe 13. sağlıklı fotoğraf (saglikli_05.jpeg) bulunmadığından "
        "yalnızca mevcut 12 dosya çalıştırıldı; 13. satır boş bırakıldı. Bu nedenle tekrar çalıştırma "
        "sonucu 0/13 değil, doğrulanan 12 dosya için 0/12 olarak kaydedildi (tamamı Halkalı Leke).",
        run=RUN_CAPTION, before=60, after=140,
    )
    xml = xml[:tbl_end] + note + xml[tbl_end:]

    comment = [
        para("Kısa yorum", run=RUN_BOLD, before=220, after=80),
        para(
            "Mevcut sistem, doğrulanan 12 sağlıklı saha fotoğrafının hiçbirini doğru sınıflandıramadı "
            "(0/12; tamamı “Halkalı Leke”). Aynı fotoğraflarda füzyon uygulanmadan ana yaprak seçimi "
            "tekrarlandığında da 0/12 doğru sonuç elde edildi; sınıflandırıcı 12 ana yaprağın tamamına "
            "yüksek güvenle (%96,2–100,0) “Pas Akarı” dedi. Mevcut sistemin seçtiği 12 ana yaprağın "
            f"{flips} tanesinde füzyon, “Pas Akarı” kararını “Halkalı Leke” olarak değiştirdi. "
            f"Füzyon öncesi puanlarla yapılan yeniden ana yaprak seçimi {same_leaf}/12 fotoğrafta "
            "aynı yaprak numarasını verdi; dolayısıyla hata ana yaprak seçiminden değil, sınıf kararından kaynaklanıyor."
        ),
        para(
            "İki örnekte gölge ve yaprak kenarı bölgelerinin lezyon olarak işaretlendiği görüldü "
            "(sarı ok). Bu yanlış lezyon maskesi füzyon koşulunu sağlayarak “Pas Akarı → Halkalı Leke” "
            "değişimini tetikliyor. Sınıflandırıcının füzyondan önce de sağlıklı yaprakları pas akarı "
            "olarak görmesinin nedeni bu incelemede kesinleştirilemedi; izole yaprak kırpımlarında belirgin "
            "bir eksilme veya yabancı dal saptanmadı. Eşikler değiştirilmedi, yeni veri toplanmadı ve model "
            "yeniden eğitilmedi; inceleme düzeltilmiş HTML (deneme/index.html) görselleştirme ve deliksiz "
            "yaprak maskesiyle tekrarlandı. Lezyon alanı sütunu bu nedenle önceki ölçüme göre daha büyük "
            "çıkmaktadır; karar sütunları değişmemiştir (0/12)."
        ),
    ]

    width_emu = 5943600  # 6,5 inç (sayfa kullanılabilir genişliği)
    for idx, (path, caption) in enumerate(IMAGES, 1):
        import cv2
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        height_emu = int(width_emu * h / w)
        comment.append(image_para(f"rId{11 + idx}", width_emu, height_emu, idx))
        comment.append(para(caption, run=RUN_CAPTION, before=0, after=140))

    sect = xml.find("<w:sectPr")
    assert sect > 0
    xml = xml[:sect] + "".join(comment) + xml[sect:]
    parts["word/document.xml"] = xml.encode("utf-8")

    # İçerik tipi ve ilişkiler
    ct = parts["[Content_Types].xml"].decode("utf-8")
    if 'Extension="png"' not in ct:
        ct = ct.replace(
            '<Default Extension="jpeg" ContentType="image/jpeg" />',
            '<Default Extension="jpeg" ContentType="image/jpeg" />'
            '<Default Extension="png" ContentType="image/png" />',
            1,
        )
    parts["[Content_Types].xml"] = ct.encode("utf-8")

    rels = parts["word/_rels/document.xml.rels"].decode("utf-8")
    for idx, (path, _) in enumerate(IMAGES, 1):
        rid = f"rId{11 + idx}"
        assert f'Id="{rid}"' not in rels
        rels = rels.replace(
            "</Relationships>",
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            f'relationships/image" Target="media/{path.name}" /></Relationships>',
            1,
        )
        parts[f"word/media/{path.name}"] = path.read_bytes()
    parts["word/_rels/document.xml.rels"] = rels.encode("utf-8")

    tmp = SRC.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in parts.items():
            zout.writestr(name, data)
    tmp.replace(SRC)
    print(f"Güncellendi: {SRC} ({len(rows)} satır + 13. satır boş + 2 görsel)")


if __name__ == "__main__":
    main()
