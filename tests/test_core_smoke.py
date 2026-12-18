from core.audio_fx import _parse_body_freq
from core.subtitle_aligner import (
    _expand_token_for_alignment,
    _int_to_pt_words,
    spoken_word_weight,
)
from core.voice_engine import normalize_manga_text_for_tts, resolve_edge_voice


def test_int_to_pt_words_basic_and_compound():
    assert _int_to_pt_words(0) == ["zero"]
    assert _int_to_pt_words(42) == ["quarenta", "e", "dois"]
    assert _int_to_pt_words(100) == ["cem"]
    assert _int_to_pt_words(105) == ["cento", "e", "cinco"]
    assert _int_to_pt_words(2026) == ["dois", "mil", "e", "vinte", "e", "seis"]


def test_expand_token_for_alignment_handles_numbers_and_percent():
    assert _expand_token_for_alignment("100%") == ["cem", "por", "cento"]
    assert _expand_token_for_alignment("neo-tokyo!") == ["neo", "tokyo"]
    assert spoken_word_weight("Iruma") == 5.0
    assert spoken_word_weight("a") == 1.5


def test_parse_body_freq_defaults_and_clamping():
    assert _parse_body_freq(None, is_female=False) == 125.0
    assert _parse_body_freq(None, is_female=True) == 185.0
    assert _parse_body_freq("50", is_female=False) == 90.0
    assert _parse_body_freq("400", is_female=True) == 240.0
    assert _parse_body_freq("160", is_female=False) == 160.0


def test_resolve_edge_voice_profiles_and_fallbacks():
    assert resolve_edge_voice({"base": "pt-BR-ThalitaNeural"}, {}) == "pt-BR-ThalitaNeural"
    assert resolve_edge_voice({}, {"edge_voice": "pt-BR-BrendaNeural"}) == "pt-BR-BrendaNeural"
    assert resolve_edge_voice(None, None, voice_id="garota_alegre") == "pt-BR-FranciscaNeural"
    assert resolve_edge_voice(None, {"genero": "feminino"}) == "pt-BR-FranciscaNeural"
    assert resolve_edge_voice(None, {"genero": "masculino"}) == "pt-BR-AntonioNeural"
    assert resolve_edge_voice() == "pt-BR-AntonioNeural"


def test_normalize_manga_text_punctuation_and_onomatopoeia():
    assert normalize_manga_text_for_tts("  ") == ""
    assert normalize_manga_text_for_tts("HEY…  Iruma —  doki-doki!!!!") == "Ei... Irúma, Tum tum!!"
    assert normalize_manga_text_for_tts("Nani?!?? Boom... tch !") == "O quê?! Bum... Tsc!"
    assert normalize_manga_text_for_tts("Gasp!! Kyaaah...") == "Arf!! Ai..."
