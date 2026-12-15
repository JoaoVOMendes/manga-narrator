import json
from core.panel_detector import export_mokuro_document, parse_mokuro_document
from core.subtitle_aligner import export_ass_subtitles, mokuro_to_narration_groups, panel_groups_to_mokuro


def _sample_mokuro_payload():
    return {
        "version": "0.2.0",
        "title": "Iruma-kun",
        "volume": "vol-01",
        "pages": [
            {
                "img_path": "001.png",
                "img_width": 800,
                "img_height": 1200,
                "blocks": [
                    {"box": [60, 100, 220, 260], "vertical": True, "font_size": 24, "lines": ["Esquerda", "segunda"]},
                    {"box": [540, 80, 720, 240], "vertical": True, "font_size": 24, "lines": ["Direita", "primeiro!"]},
                    {"box": [300, 400, 420, 480], "vertical": False, "font_size": 18, "lines": []},
                ],
            }
        ],
    }


def test_mokuro_parse_orders_rtl_and_preserves_boxes(tmp_path):
    src = tmp_path / "sample.mokuro"
    src.write_text(json.dumps(_sample_mokuro_payload()), encoding="utf-8")

    parsed = parse_mokuro_document(src, sort_rtl=True)
    assert parsed["title"] == "Iruma-kun"
    blocks = parsed["pages"][0]["blocks"]
    assert len(blocks) == 3
    assert blocks[0]["text"] == "Direita primeiro!"
    assert blocks[0]["xyxy"] == [540, 80, 720, 240]
    assert blocks[0]["box"] == [80, 540, 240, 720]
    assert blocks[1]["text"] == "Esquerda segunda"


def test_mokuro_export_and_narration_decoupling_roundtrip(tmp_path):
    groups = mokuro_to_narration_groups(_sample_mokuro_payload(), default_character="Iruma")
    assert len(groups) == 2
    assert groups[0]["text"] == "Direita primeiro!"
    assert groups[0]["bbox"] == [540, 80, 720, 240]
    assert groups[0]["_dlg_timings"][0]["character"] == "Iruma"

    ass_path = tmp_path / "out.ass"
    export_ass_subtitles(groups, str(ass_path))
    ass_text = ass_path.read_text(encoding="utf-8-sig")
    assert "Dialogue: 0," in ass_text and "Direita" in ass_text and "Esquerda" in ass_text

    out_mokuro = tmp_path / "roundtrip.mokuro"
    exported = panel_groups_to_mokuro(groups, out_mokuro, title="Iruma-kun", volume="vol-01")
    reloaded = parse_mokuro_document(out_mokuro, sort_rtl=False)
    assert exported["pages"][0]["blocks"][0]["box"] == [540, 80, 720, 240]
    assert reloaded["pages"][0]["blocks"][1]["lines"] == ["Esquerda", "segunda"]

    yxyx_doc = export_mokuro_document(
        [{"img_path": "002.png", "img_width": 600, "img_height": 900, "blocks": [{"box": [10, 20, 50, 80], "text": "Olá"}]}],
        coord_format="yxyx",
    )
    assert yxyx_doc["pages"][0]["blocks"][0]["box"] == [20, 10, 80, 50]
