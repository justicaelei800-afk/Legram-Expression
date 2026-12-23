# Legram Expression

Aplicação web experimental de animação facial com processamento local no navegador.

## Funcionalidades implementadas
- Carregamento local de fotografia.
- Detecção do rosto da fotografia com MediaPipe Face Landmarker.
- Câmara frontal e microfone através de getUserMedia.
- Rastreamento contínuo de pontos faciais.
- Calibração por alinhamento dos olhos.
- Deformação temporária da malha facial da fotografia com triangulação Delaunay e Canvas 2D.
- Medidor de actividade vocal e reforço simples da abertura da boca através da Web Audio API.
- Controlos para iniciar, calibrar e parar.

## Publicação
O workflow de GitHub Actions publica automaticamente o site no GitHub Pages após alterações na branch main, desde que GitHub Pages esteja configurado para usar GitHub Actions nas definições do repositório.

## Privacidade
A fotografia original permanece no dispositivo. A fotografia e o áudio não são enviados para um servidor. O modelo MediaPipe e as bibliotecas públicas são descarregados para o navegador; o processamento é local.

## Limitações honestas
Esta é uma implementação experimental de deformação facial por malha 2D. O mapeamento é aproximado e depende da semelhança de pose, orientação, iluminação e proporções entre a fotografia e a pessoa diante da câmara. A actividade do microfone é medida, mas não existe sincronização fonema-a-fonema; a boca acompanha principalmente os movimentos captados pela câmara. O sistema não cria uma cabeça 3D real nem garante animação fotorrealista em todas as fotografias.

O desempenho depende do telemóvel, navegador, GPU e memória disponíveis. Recomenda-se uma fotografia frontal, nítida, com o rosto inteiro e boa iluminação.
