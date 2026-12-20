# Método de representación de Carta Gantt

## Fuente y significado

- Identifica revisión y rutas del modelo. Reutiliza sus lectores, calendarios y cálculos; no implementes un segundo planificador dentro del dibujante.
- Distingue duración calendario, trabajo efectivo, HH, capacidad y cantidad de personas. No conviertas puntos o HH a días con una equivalencia arbitraria.
- Conserva tipos de enlace (FS/SS/FF/SF), adelantos y retardos cuando existan. Si el modelo solo admite FS, declara esa limitación. La contención padre/hijo de la EDT no es una precedencia.
- Obtén ruta crítica/holguras del cálculo vigente y explica su alcance. Una barra larga o un hito contractual no es automáticamente crítico. Si se dibujan paquetes resumidos, distingue su criticidad agregada de la red de actividades.
- No deduzcas avance, retrasos ni tareas terminadas a partir de la fecha actual. Una planificación no es un informe de ejecución.

## Tres vistas, no una lámina saturada

1. **Síntesis:** ramas o subproyectos, etapas y principales hitos, con el horizonte completo. Identifica que las barras son resúmenes y remite al detalle; no suma sus HH otra vez.
2. **Detalle:** una fila por paquete/actividad identificado; columnas estables de código y nombre, inicio/fin y predecesoras según el espacio disponible. Agrupa por jerarquía, no por conveniencia estética. Mantén el orden y las cabeceras al continuar una rama.
3. **Lógica:** conserva todas las relaciones en una red editable y/o un registro completo con origen, destino y referencias de vista. Usa flechas locales solo cuando se distingan inequívocamente sus extremos. No borres enlaces interrumpidos por la paginación: indica el destino.

El formato de entrega del proyecto determina si se necesita una red gráfica adicional. Un registro no demuestra por sí solo que una exigencia de red gráfica esté satisfecha. No dibujes una precedencia entre paquetes cuando solo está respaldada entre actividades sin documentar la agregación.

## Composición y escala

- Prioriza superficie útil para filas y eje. Usa título breve, cabecera compacta y leyenda fuera de la retícula; no repitas un inventario de hitos de media página en cada hoja.
- Alinea cada barra con su propia fila. Mantén nombres completos en columna, con ajuste de línea medido; no los pongas sobre otras barras ni cortes palabras para hacerlos caber.
- Usa marcas de hito en su fecha exacta y una fila/carril identificable. Coloca etiqueta cerca de la marca o referencia corta a una leyenda; nunca un rombo flotante de pertenencia ambigua.
- Prefiere escala uniforme, meses para detalle contractual y trimestres/años para síntesis. Si un único horizonte vuelve invisibles intervalos breves, crea una vista por ventana con contexto y límites explícitos. No alteres fechas para ensanchar barras.
- Si hay una ruptura de escala justificada, marca sus límites y explica la proporción en la propia figura. No presentes su longitud como comparable con otros tramos.
- No recortes obligaciones fuera del horizonte. Muéstralas en vista que las incluya, o identifícalas explícitamente como fuera de ventana con fecha y referencia al detalle completo.
- Usa color más símbolo/estilo para criticidad; no dependas solo del rojo. Conserva la paleta OneByte y Source Sans 3. No traslades reglas de íconos de arquitectura al cronograma.
- Respeta orientación y tipografía exigidas por el documento vigente. Calcula puntos efectivos: tamaño de texto SVG × ancho de inserción PDF en puntos / ancho del viewBox. Si no alcanza, rediseña; no reduzcas la letra silenciosamente.

## EDT integral separada

Una vista global completa contiene la raíz, todos los niveles intermedios y cada paquete con código y nombre. Derívala de la relación de contención vigente; no inventes padres por numeración si existe un mapeo explícito por subproyectos. Comprueba conjuntos, unicidad, padres, conectividad y profundidad. Conserva ramas transversales y el diccionario.

Usa un lienzo vectorial ampliable y editable si no cabe en una hoja. En el informe conserva vistas imprimibles y un vínculo claro al mapa integral; no anuncies que una miniatura ilegible satisface el detalle completo. No añadas flechas de precedencia a la EDT.

## Uso en este repositorio

Lee CONTRIBUTING.md y las skills de contexto/redacción si modificas entregables. Para FP-301 consulta modelo/cronograma y modelo/subproyectos bajo la carpeta de la macrotarea. Usa la planificación realmente recalculada: un render nuevo no corrige por sí mismo compromisos de alcance pendientes. Mantén separados defectos del modelo y defectos de presentación.
