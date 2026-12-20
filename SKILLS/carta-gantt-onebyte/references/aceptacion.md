# Aceptación de una Carta Gantt

## Antes de propagar el diseño

1. Renderiza una página real de máxima densidad (nombres largos, barras próximas, varios enlaces e hitos) y otra del horizonte final. No uses una muestra artificial fácil.
2. Inspecciónalas al ancho final de inserción y a 100 % en el PDF, no solo ampliadas en un SVG. Preguntá: ¿se identifica una tarea, su inicio/fin, su hito y su predecesora sin seguir líneas ambiguas?
3. Corrige la composición antes de producir todas las páginas. El prototipo técnico permite continuar el trabajo autorizado, pero no es aprobación humana. Si el usuario exige aprobarlo antes de propagar, esperá su respuesta.

## Comprobación de datos

- Cada fila y barra se corresponde con su ID, inicio, fin y tipo de trabajo en la fuente; cada hito aparece una sola vez por vista pertinente en su fecha exacta.
- No hay paquetes perdidos ni repetidos sin indicar continuación. Cuenta conjuntos, no solo filas. Distingue barras resumen de paquetes y actividades.
- Compara el conjunto completo de dependencias con las relaciones dibujadas/referenciadas: ninguna relación omitida, inventada ni con extremos intercambiados. Preserva tipo y desfase.
- Verifica calendarios, fines de mes, días no laborables y ventana contractual según el modelo. No asumas semanas de cinco días.
- Si modificás un generador con pruebas deterministas, observá RED para cada regla nueva y GREEN después. Conservá las pruebas pertinentes de comportamiento anterior. La inspección visual sigue siendo necesaria.

## Comprobación visual y del montaje

- Títulos, códigos y nombres completos sin solaparse ni invadir el eje. Cabecera compacta, filas alineadas, espacio útil ocupado por el cronograma y no por decoración.
- Marcas de tiempo distinguibles hasta el último período, sin amontonarse en la cola. Comprueba visibilidad de barras cortas sin falsificar su longitud.
- Hitos con fila/carril y fecha inequívocos; sin leyendas que obliguen a adivinar a qué barra pertenecen.
- Flechas trazables entre extremos identificados, sin pasar sobre texto/barras ajenas. Si se cruzan o saturan, sustituye su representación por referencias completas o una vista lógica aparte, no por rutas cada vez más enrevesadas.
- Fuente efectiva conforme al soporte final, leyenda legible, contraste y símbolos que sobrevivan a impresión en gris.
- Todas las páginas renderizadas inspeccionadas, no solo la primera. Si hay páginas visualmente idénticas, documenta qué región cambia y verifica esa región en todas.
- PDF montado sin recortes, escalado inesperado ni imágenes obsoletas; pies consecutivos, índice y referencias correctas. No dejes páginas de la versión anterior en la publicación.

## Registro de evidencia

Informa por separado: fuente/revisión, comandos y salidas, contraste de conjuntos/fechas, páginas vistas y escala, defectos encontrados/corregidos, límites técnicos y aceptación humana real. XML válido, suite verde y compilación limpia NO equivalen a un diagrama comprensible. No cierres un defecto visual rechazado por el usuario usando únicamente los mismos tests que ya pasaban.

Para actualizar un diseño existente, conserva una referencia anterior reproducible. No cambies fechas, dependencias, HH ni alcance para obtener un dibujo más bonito. Si la fuente está pendiente de conciliación, identifica el render como provisional y no publiques conformidad del plan.
