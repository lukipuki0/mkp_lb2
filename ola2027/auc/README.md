# AUC de OLA: opciones para el artículo

Abrí `preview.pdf` para comparar cinco alternativas. Las figuras individuales se exportan en PDF vectorial y PNG a 400 ppp. No se insertan en el manuscrito. Reproducir desde la raíz con `python -B ola2027/auc/figures.py` (Python, NumPy y Matplotlib).

## Datos y lectura

Elaboración propia con las 1.395 trazas de `out/ola_27298/`, sin sigmoide: primera instancia de cada archivo `mknapcb1` a `mknapcb9`, 31 semillas comunes por política. Las etiquetas indican restricciones × objetos. Los porcentajes son brechas respecto al beneficio de referencia, no probabilidades. Menor es mejor. La AUC normalizada es la media de las 1.000 brechas posteriores a cada generación, sin el estado inicial. Las curvas agregadas dan igual peso a cada una de las nueve instancias.

El script verifica las claves de las trazas, el presupuesto y las brechas finales y AUC individuales contra `../results/run_metrics.csv`. Contrasta las 72 diferencias de medias con `../results/comparisons.csv` y usa los valores p ajustados de ese archivo. Wilcoxon bilateral exacto por instancia y alternativa; corrección de Holm separada para cada familia de 36 comparaciones por métrica.

Las bandas son intervalos puntuales aproximados del 95 % para la media (1,96 errores estándar), condicionados a estas instancias. Al promediar las nueve se combinan las varianzas de las medias por instancia suponiendo independencia entre instancias. Las barras horizontales son intervalos percentiles del 95 % de la diferencia media, con 10.000 remuestreos de pares de semillas dentro de cada instancia y semilla de remuestreo 27298. No están ajustados por multiplicidad; el relleno del marcador se decide por Wilcoxon con Holm, no por el intervalo. Ambos procedimientos responden a preguntas estadísticas distintas.

## Opciones y pies sugeridos

1. **01-overview.** Combina la trayectoria media y las diferencias pareadas. En el panel derecho, un valor positivo favorece al adaptativo. El eje temporal logarítmico hace visible el inicio; el área visual en ese eje no representa el AUC. *Mean best-so-far gap across nine MKP instances (a) and paired differences in normalized gap AUC by instance (b). Positive differences favour the adaptive controller. Each policy used the same 31 seeds per instance.*
2. **02-area.** Separa las superficies para evitar que se oculten. Mismos ejes lineales, sin interpolar datos faltantes. *Shaded areas show the mean gap over 1,000 generations. Dividing each area by the number of generations gives the normalized gap AUC.*
3. **03-boxplots.** Presenta las cinco políticas sin promediar instancias. Los ejes verticales son locales: comparar políticas dentro de cada panel. *Normalized gap AUC across 31 seeds per policy. Boxes show the median and interquartile range; whiskers extend to the most extreme observations within 1.5 interquartile ranges of the box. Circles denote observations beyond the whiskers.*
4. **04-holm.** Compara la evidencia estadística de las dos métricas. El sombreado aumenta con −log10(p) hasta p = 0,001. No indica magnitud ni dirección. *Holm-adjusted p values for paired comparisons of the adaptive controller with each alternative. Asterisks indicate significance at the 5% level.*
5. **05-curves.** Muestra las trayectorias sin elegir una semilla representativa. *Mean gap across 31 seeds by MKP instance. Shading indicates pointwise 95% confidence intervals. Rows correspond to 5, 10 and 30 constraints and columns to 100, 250 and 500 items.*

Las vistas 1, 2 y 5 muestran los perfiles fijos y el adaptativo. Las ablaciones se incluyen en 3 y 4. Ninguna diferencia frente a un perfil fijo identifica por sí sola el efecto del alineamiento temporal.
