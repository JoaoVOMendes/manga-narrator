# 🎬 PADRÃO OFICIAL DE PRODUÇÃO (MANGA-NARRATOR)

Este documento registra a fórmula aprovada e consolidada do projeto. Todo novo capítulo processado seguirá rigorosamente estas regras.

---

## 1. 📐 Padrão Visual (Câmera & Enquadramento)
* **Unidade Fundamental:** O **Quadrinho Atômico** (painel delimitado da cena).
* **Proporção da Imagem:** **100% Nativa e Intacta**.
  * É expressamente proibido esticar, distorcer ou aplicar zoom de transição elástica entre proporções diferentes.
  * O quadrinho é centralizado com escalonamento Lanczos de alta fidelidade sobre fundo preto matte (*Pillarbox / Letterbox* cinematográfico).
  * Moldura elegante com traço branco de 2px destacando a arte.
* **Estabilidade de Câmera:** A câmera permanece firme no quadrinho ativo enquanto todas as falas daquela cena acontecem, avançando para o próximo quadrinho exatamente no final da frase.

---

## 2. 🎙️ Padrão de Áudio & Sincronização
* **Sincronia Estrita:** O tempo de tela de cada quadrinho é derivado diretamente da duração exata em milissegundos dos arquivos de áudio atribuídos a ele.
* **Mixagem de Áudio:**
  * **Canais:** Estéreo Real (2 canais L/R).
  * **Taxa de Amostragem:** 44.100 Hz.
  * **Codec:** AAC a 320 kbps.
  * **Ganho:** +5.1 dB (volume=1.8) para clareza em celulares e fones de ouvido.

---

## 3. 👥 Elenco de Vozes Fixadas (Mairimashita! Iruma-kun)
* **Suzuki Iruma (Protagonista):**
  * **Motor:** ElevenLabs
  * **Voice ID:** `bIHbv24MWmeRgasZH58o` (Will - Jovem Expressivo)
  * **Parâmetros:** `stability: 0.35`, `similarity: 0.85`, `style: 0.40`
* **Demônio Sullivan:**
  * **Motor:** ElevenLabs
  * **Voice ID:** `IKne3meq5aSn9XLyUdCD` (Charlie - Deep & Confident)
  * **Parâmetros:** `stability: 0.40`, `similarity: 0.80`, `style: 0.30`
* **Pai do Iruma:**
  * **Motor:** ElevenLabs
  * **Voice ID:** `CwhRBWXzGAHq8TQ4Fs17` (Roger - Casual / Despreocupado)
* **Mãe do Iruma:**
  * **Motor:** ElevenLabs
  * **Voice ID:** `EXAVITQu4vr4xnSDxMaL` (Sarah - Madura / Confiante)
* **Narrador & Figurantes:**
  * **Motor:** Local Neural (Edge-TTS `pt-BR-AntonioNeural`)
  * **Objetivo:** Economia de ~75% dos créditos da ElevenLabs.

---

## 4. 📁 Estrutura de Pastas Padronizada
```text
E:\IdeaForge\projects\manga-narrator\mangas\<nome-do-manga>\
├── obra_characters.json             <-- Formulário Mestre de Vozes
└── cap_XXX\
    ├── 01_raw_pages\                <-- Páginas originais em PNG
    ├── 02_script_analysis.json      <-- Roteiro (Quadros + Diálogos mapeados)
    ├── 03_audio_tracks\             <-- Faixas de voz individuais
    └── 04_output\                   <-- Vídeo final gerado pronto para publicação
```
