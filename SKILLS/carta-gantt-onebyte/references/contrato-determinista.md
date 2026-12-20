# Contrato de diseño aprobado (FP-301, 04-11-2026)

Diseño aceptado por el integrante para la carta Gantt del Formulario T-14. Implementación de referencia: `PROYECTO/INFORME/INFORME-3/FP-301/modelo/cronograma/gantt_red.py` (dibujo) y `holgura_hitos.py` (holgura hacia hitos). Pruebas: `modelo/cronograma/tests/test_gantt_red.py` y `test_holgura_hitos.py`. Salida: `figuras/cronograma/PCVTE-Gantt-T14-red/`.

## Reglas que el generador debe cumplir

| Tema | Regla |
| --- | --- |
| Fuente | Todo valor sale del modelo; el dibujante no reprograma ni nivela. La salida es idéntica byte a byte entre ejecuciones. |
| Soporte | Página carta horizontal dibujada a tamaño final (1 unidad = 1 pt); todo texto ≥ 9 pt (Art. 40.4). |
| Páginas | Una página por grupo de la EDT, en orden EDT; 106 paquetes, cada uno una sola vez. |
| Escala | Uniforme dentro de cada página. Páginas de implementación: M1–M22. Páginas con operación o trámites fuera de M1–M56 (SP-08 y gobierno): escala amplia compartida, declarada. Un paquete que excede la escala de su página se corta con chevron y fecha final escrita. |
| Filas | Solo el código EDT; el nombre vive en el diccionario (Tabla T-14.1). Encabezados «Paquete (ID)», «Dur. (días háb.)» y «Holgura (días háb.)», sin separadores verticales (se probaron y se descartaron en revisión); anchos de columna medidos con la fuente. |
| Barras | Una barra por paquete (no por actividad). Rojo: ruta del hito (cadena de menor holgura hacia el hito que gobierna el paquete). Línea fina: holgura en días hábiles hasta ese plazo. |
| Holgura | Calculada contra los hitos contractuales (H1–H12, OPS) y, si ninguno está aguas abajo, contra el fin de M56; nunca solo contra M56. Columna «Holgura» = «n → hito». |
| Hitos | En una franja sobre la barra, con zona libre de 2 pt que ninguna barra, línea ni otro hito invade; etiqueta a la derecha. |
| Ventanas T-14 | Marcha blanca E1/E2 como franjas de altura completa; inicio de Producción E1, Operación y fin del contrato como líneas punteadas. |
| Flechas | Nacen y llegan en la fecha real de la actividad que une los paquetes. Si llegan al inicio del paquete, entran de lado al borde; si llegan dentro, bajan (o suben) al borde de la barra en una muesca blanca. Un corte de versión o hito interno se dibuja como rombo abierto; si coincide con un hito contractual, la flecha va a ese hito. |
| Trazado | Ortogonal con esquinas redondeadas. Dos flechas nunca comparten trazo: solo coinciden la salida de un mismo origen y la llegada a un mismo punto (una sola punta). Las verticales se separan al menos media columna mensual; las horizontales usan canales paralelos (el hueco bajo cada barra primero). Sin camino libre: se relaja la separación sin permitir trazos superpuestos; si aún cruza barras, se dibuja detrás de ellas y se informa. |
| Otras páginas | Etiqueta con borde, elevada 1/5 de columna mensual sobre la barra, con puntero a una fecha dibujada (borde en la fecha de la actividad con muesca, corte o hito); solo para la predecesora que fija el inicio y las sucesoras críticas. Se ubica después de las flechas y nunca tapa una línea; si no cabe, el código va en la columna «Paquete», sobre el ID («← EDT-x» / «→ EDT-x»), y en la barra queda solo el puntero. |
| Leyenda | Gráfica (muestras de barra, línea, hito, corte, etiqueta, franja), en recuadro blanco con borde negro fino. |

## Lecciones (no repetir)

- Dividir las barras en actividades para que toda punta toque un borde duplicó las flechas (22 → 39), alargó los trazados y fue rechazado: «Está horrible». En este modelo solo 10 de 284 pares van de fin de paquete a inicio de paquete; anclar en la fecha real con muesca es la representación fiel y legible.
- Cumplir reglas medibles no garantiza calidad visual. Compara cada iteración contra la versión aprobada antes de entregarla.
- Antes de propagar a todas las páginas, revisa casos del modelo que el piloto no tenía: paquetes fuera de la escala, orígenes en hitos internos, destinos al borde izquierdo del gráfico.
