# BRIEFING DE PROJETO: MANGA-NARRATOR
*Gerado automaticamente pelo IdeaForge para desenvolvimento no Antigravity*

---

## 🎯 1. Visão Geral
Sistema de narração e produção de vídeos de mangá (ex: Iruma-kun HD) com detecção de painéis, OCR de balões, síntese de voz e servidor de controle.

- **Estágio:** Avançado (Em Produção)
- **Viabilidade Calculada:** 9.5/10
- **Diretório de Trabalho no disco E:** `E:\IdeaForge\projects\manga-narrator`
- **URL da Interface:** http://localhost:5000

---

## 📋 2. Progresso Atual
### O que já foi feito:
- [X] Extração e download de capítulos de mangás em alta definição
- [X] Detecção de painéis e balões de diálogo com Gemini Vision
- [X] Pipeline de síntese de voz (Kokoro / Edge-TTS) integrado
- [X] Painel Control Center para monitoramento e renderização

### O que está funcionando:
- ⚡ Servidor local UI em Python (server_ui.py)
- ⚡ Pipeline de renderização com FFmpeg e sincronização de páginas

---

## 🛠️ 3. Tecnologias Selecionadas
- **Python 3.12 / 3.14 + UV** [🟢 ESTÁVEL]: Ambiente virtual configurado em E:\IdeaForge\projects\manga-narrator\.venv
- **Gemini Vision API** [🟢 ESTÁVEL]: Análise de quadros e OCR em run_gemini_vision.py
- **Kokoro TTS / Edge-TTS** [🟢 ESTÁVEL]: Modelos em assets/kokoro e síntese neural
- **FFmpeg** [🟢 ESTÁVEL]: Composição de vídeo e áudio em core/video_composer.py
- **MAGI (Manga Attention & Graphical Inference)** [🟡 EM ANÁLISE / AVALIAR TROCA]: SOTA em ordem de leitura e associação direta de falas a personagens.
- **Comic-Text-Detector** [🟡 EM ANÁLISE / AVALIAR TROCA]: Segmentação cirúrgica de balões verticais e horizontais.
- **Manga-Image-Translator & LaMa Inpainting** [🟡 EM ANÁLISE / AVALIAR TROCA]: Limpeza do texto original para animação de quadros.
- **AI Shorts & Motion Video Generator Pipeline** [🟡 EM ANÁLISE / AVALIAR TROCA]: Renderização 2.5D com pan-and-scan em quadros de mangá.
- **Applio (Modern RVC Voice Conversion)** [🟡 EM ANÁLISE / AVALIAR TROCA]: Clonagem neural de vozes para dublagem com baixa latência.

---

## ⚡ 4. Requisitos e Pontos Definidos
- Automatizar leitura de mangás
- Vozes contextuais por personagem
- Renderização em alta resolução no disco E:

---
> **Instrução para o Agente Antigravity:** Abra o projeto em `E:\IdeaForge\projects\manga-narrator`. Dê prioridade imediata aos comentários e instruções do usuário descritos na seção 5 acima.
