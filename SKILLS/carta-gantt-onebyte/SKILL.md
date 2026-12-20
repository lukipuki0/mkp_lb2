---
name: carta-gantt-onebyte
description: "Trigger: Carta Gantt, Gantt, cronograma, dependencias, predecesoras, hitos y ruta crítica. Diseña vistas legibles y trazables al modelo sin alterar la planificación para acomodar el dibujo."
metadata:
  version: "1.0"
---

## Activation Contract

Activa al crear, corregir o revisar una Carta Gantt. Lee [método](references/metodo.md), [aceptación](references/aceptacion.md) y, para el T-14 de este proyecto, el [contrato de diseño aprobado](references/contrato-determinista.md). No uses esta skill para sustituir la EDT, estimar esfuerzo faltante ni aprobar capacidad.

## Hard Rules

- Conserva IDs, fechas, calendarios, enlaces y holguras de la fuente identificada. No inventes fechas, avance ni ruta crítica.
- Separa EDT (alcance), red (lógica) y Gantt (tiempo). Mantén síntesis, detalle y registro completo enlazados desde una fuente única.
- No conviertas cada dependencia en una flecha superpuesta. No pierdas relaciones al simplificar: muestra predecesoras y referencias verificables; conserva la red completa.
- Usa escala temporal uniforme por vista. Declara cualquier excepción; nunca comprimas años silenciosamente ni simules duración con marcas de borde.
- Calcula tipografía efectiva y legibilidad al tamaño final. Evita cabeceras enormes, nombres sobre barras y leyendas que desplacen el cronograma.
- No declares aprobación visual por XML, pruebas o ausencia de colisiones. No inventes revisión humana.

## Decision Gates

| Situación | Acción |
| --- | --- |
| Sin fuente o lógica contradictoria | Identifica el faltante; no dibujes una planificación ficticia. |
| Demasiadas barras o flechas | Divide por rama/ventana; conserva IDs, contexto y trazabilidad. |
| Se pide EDT completa | Produce jerarquía integral aparte; un resumen no la sustituye. |
| El usuario rechaza el diseño | Reabre aceptación; reproduce el problema y cambia el enfoque. |

## Execution Steps

1. Identifica fuente, jerarquía, calendario y soporte final; registra límites del modelo.
2. Define síntesis y detalle antes de renderizar; reutiliza el generador existente si sirve. Para el T-14, aplica el contrato aprobado y no lo cambies sin una nueva aceptación del usuario.
3. Verifica una muestra real densa, otra de cola y sus dependencias antes de propagar el diseño.
4. Comprueba datos, escala, etiquetas, enlaces y lectura con el protocolo de aceptación.
5. Inspecciona todas las páginas finales y su montaje; registra fallos y revisión pendiente.

## Output Contract

Entrega fuente editable/reproducible, síntesis, detalle, relaciones completas, correspondencia de IDs, evidencia visual y límites. Informa comandos y resultados reales; separa verificación técnica de aceptación humana.

## References

- [Método de representación](references/metodo.md)
- [Protocolo de aceptación](references/aceptacion.md)
- [Contrato de diseño aprobado del T-14](references/contrato-determinista.md)
