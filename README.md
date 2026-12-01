# AntiText

**AntiText** é um aplicativo desktop nativo para Windows (escrito em **Rust**) que identifica textos em imagens com alta precisão e aponta erros de ortografia e acentuação em **Português (pt-BR)** — funcionando **100% offline**, gratuito e sem limites de uso.

## Download e Instalação (Windows 64-bit)

Acesse a página de [**Releases**](https://github.com/anticristhian/AntiText/releases) e escolha uma das opções:

1. **Instalador padrão para Windows (recomendado):** baixe `AntiText-Setup-1.0.0.exe`, execute e siga o assistente em português.
   - Cria atalho no Menu Iniciar e (opcionalmente) na Área de Trabalho.
   - Adiciona a opção **"Revisar ortografia com AntiText"** ao menu de contexto (botão direito) de imagens no Explorador de Arquivos do Windows.
   - Inclui desinstalador padrão em *Configurações > Aplicativos*.
2. **Versão Portátil (sem instalação):** baixe `AntiText-1.0.0-Windows-x64-Portable.zip`, extraia em qualquer pasta e abra `AntiText.exe`.

> **Requisito do sistema:** Windows 10 ou Windows 11 (64-bit). Caso o Windows não possua o pacote *Microsoft Visual C++ Redistributable (x64)* instalado, baixe-o gratuitamente no site oficial da Microsoft para execução do ONNX Runtime.

## Recursos

- **Reconhecimento de texto de alta precisão (`PP-OCRv6` + `latin_PP-OCRv5`):** lê cartazes, banners, artes gráficas, prints, PNGs transparentes (texto claro ou escuro) e textos verticais.
- **Corretor ortográfico estrito em Português (`pt-BR`):** baseado no dicionário oficial LibreOffice **VERO**, com sugestões instantâneas de acentuação e ortografia.
- **Zero falsos positivos por ruído:** recheca palavras suspeitas em recorte ampliado (2ª passada) e ignora automaticamente URLs, e-mails, `@perfis`, `#hashtags`, preços (`R$`), medidas (`500ml`, `100x200mm`), siglas técnicas e códigos.
- **Interface amigável:**
  - Arraste e solte imagens direto na janela, abra pelo botão (`Ctrl+O`) ou cole um print (`Ctrl+V`).
  - Zoom e movimentação suaves no visualizador, com caixas vermelhas numeradas clicáveis.
  - Sugestões clicáveis para copiar, **Ignorar**, **+ Dicionário** (*Meu Dicionário* salvo em `%APPDATA%\AntiText\user_dictionary.txt`), aba **Texto Extraído** e botão **Salvar Marcada** para exportar a imagem com os apontamentos.

## Privacidade

Todo o processamento (OCR e verificação ortográfica) ocorre **localmente no seu computador**. Nenhuma imagem, texto ou palavra do seu dicionário é enviada para servidores externos.

## Compilar a partir do código-fonte

Requisitos: Rust (`x86_64-pc-windows-gnu` + MinGW-w64) e, opcionalmente, Inno Setup 6 para gerar o instalador.

```powershell
# Compilar executável release (e instalador se Inno Setup estiver instalado)
.\build_rust.bat

# Executar testes automatizados
cargo test --release --test pipeline_tests
```

## Licença e Créditos

Distribuído sob a licença [MIT](LICENSE).

- Dicionário Português (Brasil): **VERO — Verificador Ortográfico Livre** (LibreOffice Dictionaries).
- Modelos de OCR: **PaddleOCR / RapidOCR** (`PP-OCRv6_det_small`, `ch_ppocr_mobile_v2.0_cls_mobile`, `latin_PP-OCRv5_rec_mobile`) executados via **ONNX Runtime** (`ort`).
- Interface gráfica: **`eframe` / `egui`** e **`spellbook`**.
