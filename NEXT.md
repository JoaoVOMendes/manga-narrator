# Próxima Ação do Projeto

## Status Atual (Capítulo Completo Renderizado — 100% P&B + Balões Intactos)
- **Capítulo Completo `cap_001` (41 páginas, sem legendas):** renderizado [video_perfeito_sincronizado_1080p.mp4](file:///e:/IdeaForge/projects/manga-narrator/mangas/mairimashita-iruma-kun/cap_001/04_output/video_perfeito_sincronizado_1080p.mp4) em `65m 35s` (`1920x1080 @ 24fps`, `1100.79s` / `18m 21s`, `452.37 MB`, `-14.05 LUFS`, `TP: -1.44 dBTP`, `120` sequências de painéis + `18` painéis silenciosos, `0` processos `koharu.exe` residuais), mantendo 100% preto e branco (`colorize_hero_panels=False`) e texto original dos balões (`use_cleaned_pages=False`).
- **Validação E2E Anterior (com legendas `.ass`):** [video_validacao_fases1a5_1080p.mp4](file:///e:/IdeaForge/projects/manga-narrator/mangas/mairimashita-iruma-kun/cap_001/04_output/video_validacao_fases1a5_1080p.mp4) (`1920x1080 @ 24fps`, `82.38s`, `39.30 MB`, `-13.99 LUFS`, `TP: -1.51 dBTP`, `.ass` com `19` linhas `\kf`).
- **Pipeline Integrado:** Koharu `RF-DETR Seg 2XL` (detecção padrão; limpeza `LaMa` e colorização apenas opt-in), `MangaJaNai 2x 1600p` DirectML (`tile_size=320`, `50ms` yield anti-travamento), paralaxe 2.5D (`Depth Anything V2` FP16 DirectML), `MAGIv2` (`01e_speaker_map.json`), `Pedalboard` FX, `stable-ts` `.ass` e FFmpeg `-14 LUFS`.

## Próxima Ação
Ingerir e renderizar o próximo capítulo (`cap_002+`) ou gerar corte vertical (`9:16`) com `use_cleaned_pages=False` e `colorize_hero_panels=False`.
