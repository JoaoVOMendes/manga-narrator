Set WshShell = CreateObject("WScript.Shell")
' Define o diretório de trabalho para E:\IdeaForge\projects\manga-narrator
WshShell.CurrentDirectory = "E:\IdeaForge\projects\manga-narrator"

' Executa o python sem janela (0 = janela oculta)
WshShell.Run """E:\IdeaForge\projects\manga-narrator\.venv\Scripts\python.exe"" ""E:\IdeaForge\projects\manga-narrator\server_ui.py""", 0, False

' Aguarda 2 segundos para o servidor subir
WScript.Sleep 2000

' Abre o navegador
WshShell.Run "http://localhost:8000"
