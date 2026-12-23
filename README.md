# Legram Expression

Aplicação web experimental para acompanhar rosto e voz em tempo real, com processamento no navegador.

## Tecnologias
- MediaPipe Face Landmarker para landmarks, blendshapes e matriz facial.
- getUserMedia para câmara frontal e microfone.
- Web Audio API para medir actividade vocal.
- Canvas 2D para pré-visualização local.
- HTML, CSS e JavaScript sem servidor de inferência.

## Executar
Publica estes ficheiros num alojamento HTTPS estático (por exemplo GitHub Pages). Abre a página no Chrome Android, escolhe uma fotografia e autoriza câmara e microfone.

## Privacidade
A aplicação não envia a fotografia nem o áudio para um backend. O modelo do MediaPipe é descarregado do CDN para o navegador; a análise ocorre no dispositivo.

## Limitação importante desta versão
Esta é a primeira base funcional de câmara/microfone e detecção facial. O medidor de voz indica actividade vocal e o MediaPipe detecta o rosto, mas **a fotografia ainda não é deformada para copiar a boca, olhos, sobrancelhas ou cabeça**. A animação realista exige construir e calibrar uma malha facial 2D/3D e transferir os pontos/blendshapes para essa malha. O indicador de voz não é sincronização fonema a fonema.

O processamento depende do desempenho e da compatibilidade do Android/navegador.