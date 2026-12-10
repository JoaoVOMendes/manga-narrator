import os


def _parse_body_freq(eq_freq, is_female: bool) -> float:
    default_hz = 185.0 if is_female else 125.0
    if eq_freq is None:
        return default_hz
    try:
        hz = float(str(eq_freq).strip())
        return max(90.0, min(240.0, hz))
    except Exception:
        return default_hz


def _build_board(
    emotion: str,
    is_narrator: bool,
    is_female: bool = False,
    eq_freq=None,
):
    from pedalboard import (
        Compressor,
        Distortion,
        Gain,
        HighpassFilter,
        HighShelfFilter,
        Limiter,
        LowShelfFilter,
        PeakFilter,
        Pedalboard,
        Reverb,
    )

    emo = (emotion or "neutro").strip().lower()
    body_hz = _parse_body_freq(eq_freq, is_female)

    if is_narrator or emo in ("narrador", "solene"):
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=75.0),
                LowShelfFilter(cutoff_frequency_hz=125.0, gain_db=1.8),
                PeakFilter(cutoff_frequency_hz=420.0, gain_db=-1.5, q=1.1),
                PeakFilter(cutoff_frequency_hz=2600.0, gain_db=1.2, q=0.9),
                HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=-1.2),
                Compressor(threshold_db=-18.0, ratio=3.0, attack_ms=8.0, release_ms=130.0),
                Reverb(room_size=0.14, damping=0.65, wet_level=0.06, dry_level=0.94),
                Gain(gain_db=2.0),
                Limiter(threshold_db=-2.0),
            ]
        )

    if emo == "sussurro":
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=105.0),
                PeakFilter(cutoff_frequency_hz=body_hz, gain_db=1.5, q=0.9),
                PeakFilter(cutoff_frequency_hz=420.0, gain_db=-1.8, q=1.1),
                PeakFilter(cutoff_frequency_hz=4200.0, gain_db=1.8, q=1.0),
                HighShelfFilter(cutoff_frequency_hz=7500.0, gain_db=-2.2),
                Compressor(threshold_db=-22.0, ratio=3.2, attack_ms=5.0, release_ms=130.0),
                Gain(gain_db=4.0),
                Limiter(threshold_db=-2.0),
            ]
        )

    if emo == "grito":
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=95.0),
                PeakFilter(cutoff_frequency_hz=450.0, gain_db=-1.8, q=1.1),
                PeakFilter(cutoff_frequency_hz=2600.0, gain_db=1.8, q=1.1),
                HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=-1.8),
                Compressor(threshold_db=-15.0, ratio=4.2, attack_ms=4.0, release_ms=90.0),
                Distortion(drive_db=1.5),
                Reverb(room_size=0.16, damping=0.6, wet_level=0.05, dry_level=0.95),
                Gain(gain_db=2.0),
                Limiter(threshold_db=-2.0),
            ]
        )

    if emo == "panico":
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=110.0),
                PeakFilter(cutoff_frequency_hz=380.0, gain_db=-2.0, q=1.2),
                PeakFilter(cutoff_frequency_hz=3100.0, gain_db=2.0, q=1.2),
                HighShelfFilter(cutoff_frequency_hz=7000.0, gain_db=-1.5),
                Compressor(threshold_db=-16.0, ratio=4.5, attack_ms=3.0, release_ms=70.0),
                Distortion(drive_db=1.0),
                Gain(gain_db=2.0),
                Limiter(threshold_db=-2.0),
            ]
        )

    if emo == "pensamento":
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=100.0),
                PeakFilter(cutoff_frequency_hz=360.0, gain_db=-2.2, q=1.1),
                PeakFilter(cutoff_frequency_hz=2500.0, gain_db=1.0, q=0.9),
                HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=-2.0),
                Compressor(threshold_db=-20.0, ratio=2.6, attack_ms=10.0, release_ms=130.0),
                Reverb(room_size=0.34, damping=0.72, wet_level=0.16, dry_level=0.86),
                Gain(gain_db=1.5),
                Limiter(threshold_db=-2.0),
            ]
        )

    if emo == "comico":
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=85.0),
                PeakFilter(cutoff_frequency_hz=body_hz, gain_db=1.0, q=1.0),
                PeakFilter(cutoff_frequency_hz=450.0, gain_db=-1.4, q=1.1),
                PeakFilter(cutoff_frequency_hz=3000.0, gain_db=1.6, q=1.0),
                HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=-1.0),
                Compressor(threshold_db=-17.0, ratio=3.4, attack_ms=5.0, release_ms=95.0),
                Gain(gain_db=2.0),
                Limiter(threshold_db=-2.0),
            ]
        )

    return Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=80.0),
            PeakFilter(cutoff_frequency_hz=body_hz, gain_db=1.2, q=1.0),
            PeakFilter(cutoff_frequency_hz=430.0, gain_db=-1.4, q=1.1),
            PeakFilter(cutoff_frequency_hz=2900.0, gain_db=1.2, q=1.0),
            HighShelfFilter(cutoff_frequency_hz=7000.0, gain_db=-1.5),
            Compressor(threshold_db=-18.0, ratio=3.0, attack_ms=5.0, release_ms=110.0),
            Gain(gain_db=3.5),
            Limiter(threshold_db=-2.0),
        ]
    )


def apply_emotion_fx(
    in_path: str,
    out_wav: str,
    emotion: str = "neutro",
    is_narrator: bool = False,
    is_female: bool = False,
    eq_freq=None,
) -> bool:
    """
    Applies studio-grade Pedalboard vocal FX tailored to the scene emotion and role.
    Handles all tonal shaping, dynamics, and spatial FX in a single 32-bit float pass
    so downstream mastering only performs silence trimming and EBU R128 loudness normalization.
    """
    try:
        if not in_path or not os.path.exists(in_path):
            return False

        from pedalboard.io import AudioFile

        os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
        with AudioFile(in_path) as f:
            audio = f.read(f.frames)
            sr = f.samplerate

        board = _build_board(emotion, is_narrator, is_female=is_female, eq_freq=eq_freq)
        processed = board(audio, sr)

        with AudioFile(out_wav, "w", sr, processed.shape[0]) as f:
            f.write(processed)

        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 512
    except Exception:
        return False
