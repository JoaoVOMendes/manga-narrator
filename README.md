# 📖 MANGA-NARRATOR — ÍNDICE DO PROJETO

Estrutura limpa e pronta para produção contínua.

---

## 📂 Visão Geral dos Diretórios

```text
E:\IdeaForge\projects\manga-narrator\
│
├── core\                        <-- Motores centrais do pipeline
│   ├── orchestrator.py          <-- Executa a produção de um capítulo completo
│   ├── voice_engine.py          <-- Síntese vocal híbrida (ElevenLabs + Local)
│   ├── video_composer.py        <-- Renderizador de vídeo proporcional nítido
│   └── panel_detector.py        <-- Detector autônomo de painéis/quadrinhos
│
├── mangas\                      <-- Onde ficam TODAS as obras (Mangás, Marvel, DC)
│   │
│   └── mairimashita-iruma-kun\  <-- Obra modelo concluída
│       ├── obra_characters.json <-- Bíblia de vozes e personagens fixados
│       │
│       └── cap_001\
│           ├── 01_raw_pages\    <-- Páginas originais em PNG
│           ├── 02_script_analysis.json <-- Roteiro mapeado cena a cena
│           ├── 03_audio_tracks\ <-- 31 faixas de voz individuais
│           └── 04_output\       <-- VÍDEO FINAL APROVADO:
│                                    "video_perfeito_sincronizado_1080p.mp4"
│
├── assets\                      <-- Trilhas sonoras (BGM) e efeitos sonoros (SFX)
│
├── .venv\                       <-- Ambiente Python com todas as dependências
│
├── COMO_USAR.md                 <-- Guia passo a passo para novos capítulos
├── PADRAO_DE_PRODUCAO.md        <-- Manual de regras técnicas de áudio e vídeo
└── CONFIG_VOZES.md              <-- Tabela de referência das vozes aprovadas
```

---

## 🚀 Como Produzir um Próximo Capítulo

1. Crie a pasta do capítulo: `mangas\<nome-da-obra>\cap_XXX\`
2. Coloque as páginas em: `01_raw_pages\`
3. Execute o orquestrador para gerar áudios e renderizar o vídeo final em `04_output\`.
